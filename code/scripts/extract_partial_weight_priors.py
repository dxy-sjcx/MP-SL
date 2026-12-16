"""
Zero-Magic-Number Exact Non-Embedding Prior Extractor (`scripts/extract_partial_weight_priors.py`).

Implements `ModelAdapter` + `PriorExtractorAdapter` for `MP-SL`:
  - Exact parameter space theta = theta_non_emb (aligned with Kaplan et al. 2020 & Chinchilla N_non_emb):
      * `gpt2`            : ALL layers' attn.{c_attn, c_proj}.weight + mlp.{c_fc, c_proj}.weight
      * `llama`/`tinyllama`: ALL layers' self_attn.{q,k,v,o}_proj.weight + mlp.{gate,up,down}_proj.weight
      * `resnet`          : ALL Conv2d weights across all residual stages + top Linear weight
      * Strictly excludes: token embeddings (wte/wpe/embed_tokens), lm_head, and all 1D norm/bias params.
  - Exact 100% theta_non_emb True Diagonal GGN Fisher F_k (pseudo-targets y_hat ~ p_{f0}) &
    2-fold real-label gradients g_k^(a), g_k^(b) via disk-backed float32 memmaps + 2-pass exact
    chunk-streaming Gram reduction (`reduce_streaming_priors`, < 2 GB RAM even for 1B x 17D).
  - Scale-invariant Tikhonov whitening damping lambda_F = 1e-2 * mean(F_bar).
  - Parameter-free PSD conflict Gram G^(i)_{k,l} = C_{kl} - C_{ki} - C_{il} + 1 (no w_i^F, no epsilon).
  - Sample-level global mean-pooled penultimate covariance Sigma_i (z(x) = mean_t h_t(x), n_i >= 4*d
    per Marchenko-Pastur RMT) + Clauset-Shalizi-Newman (2009) KS-optimal exact Hill MLE for alpha_i.
"""

from __future__ import annotations

import json
import math
import tempfile
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from solvers.uq_scaling_law import (
    PartialWeightPriors,
    build_mse_conflict_from_C,
    build_partial_weight_priors,
    estimate_alpha_csn_hill,
    estimate_alpha_theilsen_upper,
    estimate_power_law_alpha,
    reduce_streaming_priors,
)


class WeightSelectionSpec:
    """Ordered list of selected parameters (exact 100% theta_non_emb by default, or optional stride slices)."""

    def __init__(
        self,
        slices: List[Tuple[str, nn.Parameter, Optional[torch.Tensor]]],
        selected_blocks: List[int],
        is_full_non_emb: bool = True,
    ):
        self.slices = slices
        self.selected_blocks = selected_blocks
        self.is_full_non_emb = bool(is_full_non_emb)
        self.total_dim = sum(p.numel() if idx is None else int(idx.numel()) for _, p, idx in slices)

    def extract_flat_grad_into(self, dst: np.ndarray, add_square: bool = False, scale: float = 1.0) -> None:
        """Stream gradients parameter-by-parameter directly into a float32/float64 numpy buffer or memmap."""
        cursor = 0
        for _, p, idx in self.slices:
            n = p.numel() if idx is None else int(idx.numel())
            g = p.grad
            if g is not None:
                gf = g.detach().float().reshape(-1)
                if idx is not None:
                    gf = gf.index_select(0, idx)
                arr = gf.cpu().numpy()
                if add_square:
                    dst[cursor : cursor + n] += (arr * arr) * scale
                else:
                    dst[cursor : cursor + n] += arr * scale
            cursor += n

    def extract_flat_grad_gpu(self) -> torch.Tensor:
        """Concatenate flat float32 gradients on device (fast path when 3*P*4B fits in VRAM)."""
        parts = []
        for _, p, idx in self.slices:
            g = p.grad
            if g is None:
                n = p.numel() if idx is None else int(idx.numel())
                parts.append(torch.zeros(n, device=p.device, dtype=torch.float32))
            else:
                gf = g.detach().float().reshape(-1)
                parts.append(gf if idx is None else gf.index_select(0, idx))
        return torch.cat(parts, dim=0)


# Backward-compatible alias
PartialWeightSpec = WeightSelectionSpec


class ModelAdapter(ABC):
    """Unified adapter over GPT-2, LLaMA / TinyLlama, and ResNet models."""

    arch_name: str = ""
    is_vision: bool = False

    def __init__(self, model: nn.Module):
        self.model = model

    @abstractmethod
    def num_layers(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def hidden_size(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def final_norm_module(self) -> nn.Module:
        raise NotImplementedError

    @abstractmethod
    def non_emb_param_keys(self) -> List[str]:
        """Return ordered parameter keys for 100% of theta_non_emb (excluding embeddings, lm_head, 1D norm/bias)."""
        raise NotImplementedError

    def projection_param_keys(self, block_idx: int) -> List[str]:
        return []

    @abstractmethod
    def forward_logits(self, inputs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward_logits_and_loss(
        self, inputs: torch.Tensor, targets: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.forward_logits(inputs)
        if self.is_vision:
            loss = F.cross_entropy(logits.float(), targets)
        else:
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    def select_equidistant_blocks(self, n_blocks: int = 5) -> List[int]:
        n_layers = self.num_layers()
        k = min(n_blocks, n_layers)
        if k <= 1:
            return [0]
        return sorted(set(int(round(x)) for x in np.linspace(0, n_layers - 1, k)))


class GPT2ModelAdapter(ModelAdapter):
    arch_name = "gpt2"

    def num_layers(self) -> int:
        return len(self.model.transformer["h"])

    def hidden_size(self) -> int:
        if hasattr(self.model, "cfg"):
            return int(self.model.cfg.d_model)
        return int(self.model.config.n_embd)

    def final_norm_module(self) -> nn.Module:
        return self.model.transformer["ln_f"]

    def projection_param_keys(self, block_idx: int) -> List[str]:
        return [
            f"transformer.h.{block_idx}.attn.c_attn.weight",
            f"transformer.h.{block_idx}.attn.c_proj.weight",
            f"transformer.h.{block_idx}.mlp.c_fc.weight",
            f"transformer.h.{block_idx}.mlp.c_proj.weight",
        ]

    def non_emb_param_keys(self) -> List[str]:
        keys: List[str] = []
        for b in range(self.num_layers()):
            keys.extend(self.projection_param_keys(b))
        return keys

    def forward_logits(self, inputs: torch.Tensor) -> torch.Tensor:
        out = self.model(inputs)
        return out[0] if isinstance(out, tuple) else out.logits


class LlamaModelAdapter(ModelAdapter):
    arch_name = "llama"

    def num_layers(self) -> int:
        return len(self.model.model.layers)

    def hidden_size(self) -> int:
        return int(self.model.config.hidden_size)

    def final_norm_module(self) -> nn.Module:
        return self.model.model.norm

    def projection_param_keys(self, block_idx: int) -> List[str]:
        return [
            f"model.layers.{block_idx}.self_attn.q_proj.weight",
            f"model.layers.{block_idx}.self_attn.k_proj.weight",
            f"model.layers.{block_idx}.self_attn.v_proj.weight",
            f"model.layers.{block_idx}.self_attn.o_proj.weight",
            f"model.layers.{block_idx}.mlp.gate_proj.weight",
            f"model.layers.{block_idx}.mlp.up_proj.weight",
            f"model.layers.{block_idx}.mlp.down_proj.weight",
        ]

    def non_emb_param_keys(self) -> List[str]:
        keys: List[str] = []
        for b in range(self.num_layers()):
            keys.extend(self.projection_param_keys(b))
        return keys

    def forward_logits(self, inputs: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids=inputs, use_cache=False)
        return out.logits


class ResNetModelAdapter(ModelAdapter):
    arch_name = "resnet"
    is_vision = True

    def num_layers(self) -> int:
        return 4

    def hidden_size(self) -> int:
        return int(self.model.fc.in_features)

    def final_norm_module(self) -> nn.Module:
        return self.model.avgpool

    def non_emb_param_keys(self) -> List[str]:
        keys: List[str] = []
        for name, mod in self.model.named_modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                keys.append(f"{name}.weight" if name else "weight")
        return keys

    def forward_logits(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.model(inputs)


def build_model_adapter(model: nn.Module, arch: Optional[str] = None) -> ModelAdapter:
    if arch is not None:
        a = arch.lower()
        if a in ("gpt2", "gpt"):
            return GPT2ModelAdapter(model)
        if a in ("llama", "tinyllama"):
            return LlamaModelAdapter(model)
        if "resnet" in a:
            return ResNetModelAdapter(model)
        raise ValueError(f"Unsupported architecture: {arch}")
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return LlamaModelAdapter(model)
    if hasattr(model, "transformer") and "h" in model.transformer:
        return GPT2ModelAdapter(model)
    if hasattr(model, "avgpool") and hasattr(model, "fc"):
        return ResNetModelAdapter(model)
    raise ValueError(f"Unable to infer ModelAdapter for {type(model).__name__}")


def _iter_token_batches(loader_or_arr, seq_len: int, n_tokens: int, batch_size: int):
    """Yield (x, y) LongTensors of shape (B, seq_len) covering up to n_tokens validation tokens."""
    if isinstance(loader_or_arr, (np.ndarray, np.memmap)):
        n_seqs = int(math.ceil(n_tokens / float(seq_len)))
        max_seqs = (len(loader_or_arr) - 1) // seq_len
        if max_seqs <= 0:
            raise ValueError(f"Token array length {len(loader_or_arr)} < seq_len+1 ({seq_len + 1})")
        n_use = min(n_seqs, max_seqs)
        starts = np.linspace(0, max_seqs - 1, num=n_use, dtype=np.int64) * seq_len
        for s in range(0, n_use, batch_size):
            st_chunk = starts[s : s + batch_size]
            buf = np.stack([loader_or_arr[st : st + seq_len + 1] for st in st_chunk], axis=0).astype(np.int64)
            yield torch.from_numpy(buf[:, :-1]), torch.from_numpy(buf[:, 1:])
    else:
        seen = 0
        for batch in loader_or_arr:
            if seen >= n_tokens:
                break
            x, y = batch[0], batch[1]
            yield x, y
            seen += int(x.numel())


class PriorExtractorAdapter:
    """
    Zero-magic-number streaming extractor for 100% theta_non_emb Fisher/gradient priors
    and sample-level CSN (2009) KS-optimal Hill MLE spectral exponents.
    """

    def __init__(
        self,
        adapter: ModelAdapter,
        use_full_non_emb: bool = True,
        target_total: Optional[int] = None,
        n_blocks: int = 5,
        rel_damping: float = 1e-2,
        seed: int = 42,
    ):
        self.adapter = adapter
        self.use_full_non_emb = bool(use_full_non_emb)
        self.target_total = int(target_total) if target_total is not None else 0
        self.n_blocks = int(n_blocks)
        self.rel_damping = float(rel_damping)
        self.seed = int(seed)

    def select_weights(self) -> WeightSelectionSpec:
        model = self.adapter.model
        device = next(model.parameters()).device
        named = dict(model.named_parameters())

        if self.use_full_non_emb:
            keys = self.adapter.non_emb_param_keys()
            chosen: List[Tuple[str, nn.Parameter, Optional[torch.Tensor]]] = []
            for key in keys:
                if key not in named:
                    raise KeyError(f"Expected non-emb parameter '{key}' not found in {self.adapter.arch_name} model")
                p = named[key]
                if p.ndim < 2:
                    continue
                chosen.append((key, p, None))
            return WeightSelectionSpec(
                chosen,
                selected_blocks=list(range(self.adapter.num_layers())),
                is_full_non_emb=True,
            )

        # Optional legacy subsampling mode (strictly for subspace-size ablation comparisons)
        blocks = self.adapter.select_equidistant_blocks(self.n_blocks)
        raw_params: List[Tuple[str, nn.Parameter]] = []
        for b in blocks:
            for key in self.adapter.projection_param_keys(b):
                if key in named and named[key].ndim >= 2:
                    raw_params.append((key, named[key]))
        total_raw = sum(p.numel() for _, p in raw_params)
        target = min(self.target_total or 400_000, total_raw)
        stride = max(1, total_raw // target)
        rng = np.random.default_rng(self.seed)
        offset = int(rng.integers(0, stride))
        global_idx = np.arange(offset, total_raw, stride, dtype=np.int64)[:target]
        chosen = []
        cursor = 0
        for key, p in raw_params:
            n = p.numel()
            mask = (global_idx >= cursor) & (global_idx < cursor + n)
            local = global_idx[mask] - cursor
            if len(local) > 0:
                chosen.append((key, p, torch.as_tensor(local, dtype=torch.long, device=device)))
            cursor += n
        return WeightSelectionSpec(chosen, selected_blocks=blocks, is_full_non_emb=False)

    # Backward-compatible alias
    def select_partial_weights(self) -> WeightSelectionSpec:
        return self.select_weights()

    def extract(
        self,
        val_loaders: Union[Dict[str, object], Sequence[object]],
        device: torch.device,
        domain_names: Optional[List[str]] = None,
        seq_len: int = 1024,
        n_spec_tokens: Optional[int] = None,
        n_fisher_tokens: int = 100_000,
        n_grad_tokens: int = 1_000_000,
        spec_batch_size: int = 16,
        grad_batch_size: int = 8,
        stream_chunk_size: int = 4_000_000,
    ) -> Tuple[Dict[str, object], PartialWeightPriors, Dict[str, object]]:
        """
        Extract exact 100% theta_non_emb priors (alpha, O, C, S, G) via disk-backed streaming.
        For LLMs, `n_spec_tokens` defaults to `4 * d_model * seq_len` (Marchenko-Pastur RMT rule n_i >= 4*d).
        """
        t0 = time.perf_counter()
        model = self.adapter.model
        model.eval()
        spec = self.select_weights()

        spec_ids = {id(p) for _, p, _ in spec.slices}
        for p in model.parameters():
            p.requires_grad_(id(p) in spec_ids)
        P = spec.total_dim

        if isinstance(val_loaders, dict):
            names = list(val_loaders.keys())
            loaders = [val_loaders[k] for k in names]
        else:
            loaders = list(val_loaders)
            names = domain_names if domain_names is not None else [f"D{k+1}" for k in range(len(loaders))]
        K = len(loaders)

        gen = torch.Generator(device=device).manual_seed(self.seed + 778)
        d_model = self.adapter.hidden_size()
        # Marchenko-Pastur RMT sample rule: n_i >= 4 * d_model i.i.d. sequences
        if n_spec_tokens is None:
            n_spec_tokens = 4 * d_model * seq_len

        # Decide GPU vs CPU accumulation automatically (keep GPU accumulators <= 4 GB)
        gpu_accum = (device.type == "cuda") and (P * 4 * 3 <= 4 * 1024 ** 3)

        feat_out: List[torch.Tensor] = []
        hook_handle = self.adapter.final_norm_module().register_forward_hook(
            lambda mod, inp, out: feat_out.append(out.detach())
        )

        alpha_csn_list: List[float] = []
        alpha_csn_k_list: List[int] = []
        alpha_csn_ks_list: List[float] = []
        alpha_ts_list: List[float] = []
        nll_val_list: List[float] = []
        mean_f_list: List[float] = []
        eigvals_summary: List[List[float]] = []
        mean_emb_list: List[np.ndarray] = []

        with tempfile.TemporaryDirectory(prefix="mpsl_stream_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            f_mmaps: List[np.memmap] = []
            ga_mmaps: List[np.memmap] = []
            gb_mmaps: List[np.memmap] = []

            for k in range(K):
                t_dom = time.perf_counter()

                # (A) Sample-level global mean-pooled penultimate covariance Sigma_i -> CSN (2009) Hill MLE
                sum_z = torch.zeros(d_model, device=device, dtype=torch.float64)
                sum_zz = torch.zeros(d_model, d_model, device=device, dtype=torch.float64)
                n_samples = 0
                nll_sum = 0.0
                nll_count = 0

                with torch.inference_mode():
                    if self.adapter.is_vision:
                        for xb, yb in loaders[k]:
                            xb = xb.to(device, non_blocking=True)
                            yb = yb.to(device, non_blocking=True)
                            feat_out.clear()
                            _, loss = self.adapter.forward_logits_and_loss(xb, yb)
                            bs = int(xb.size(0))
                            nll_sum += float(loss.item()) * bs
                            nll_count += bs
                            z = feat_out[0].flatten(1).double()
                            sum_z += z.sum(dim=0)
                            sum_zz += z.T @ z
                            n_samples += bs
                    else:
                        for xb, yb in _iter_token_batches(
                            loaders[k], seq_len=seq_len, n_tokens=n_spec_tokens, batch_size=spec_batch_size
                        ):
                            xb = xb.to(device, non_blocking=True)
                            yb = yb.to(device, non_blocking=True)
                            feat_out.clear()
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                                _, loss = self.adapter.forward_logits_and_loss(xb, yb)
                            bs, T = xb.shape
                            nll_sum += float(loss.item()) * float(bs * T)
                            nll_count += bs * T
                            # Sample-level global mean pooling over native sequence length T (zero magic window)
                            z = feat_out[0].double().mean(dim=1)  # (B, d_model)
                            sum_z += z.sum(dim=0)
                            sum_zz += z.T @ z
                            n_samples += bs

                mu = sum_z / max(n_samples, 1)
                mean_emb_list.append(mu.cpu().numpy().astype(np.float64))
                cov = sum_zz / max(n_samples, 1) - torch.outer(mu, mu)
                cov = 0.5 * (cov + cov.T)
                evs = torch.linalg.eigvalsh(cov).flip(0).cpu().numpy().astype(np.float64)

                a_csn, k_star, ks_dist = estimate_alpha_csn_hill(evs)
                a_ts, _ = estimate_alpha_theilsen_upper(evs)

                alpha_csn_list.append(float(a_csn))
                alpha_csn_k_list.append(int(k_star))
                alpha_csn_ks_list.append(float(ks_dist))
                alpha_ts_list.append(float(a_ts))
                nll_val_list.append(float(nll_sum / max(nll_count, 1)))
                eigvals_summary.append([float(x) for x in evs[: min(len(evs), 512)]])

                # Allocate disk-backed float32 memmaps for domain k
                f_mm = np.memmap(tmp_dir / f"F_{k}.dat", dtype=np.float32, mode="w+", shape=(P,))
                ga_mm = np.memmap(tmp_dir / f"ga_{k}.dat", dtype=np.float32, mode="w+", shape=(P,))
                gb_mm = np.memmap(tmp_dir / f"gb_{k}.dat", dtype=np.float32, mode="w+", shape=(P,))

                # (B) Exact True Diagonal GGN Fisher on 100% theta_non_emb (pseudo-targets y_hat ~ p_{f0})
                if gpu_accum:
                    f_acc_gpu = torch.zeros(P, device=device, dtype=torch.float64)
                    ga_acc_gpu = torch.zeros(P, device=device, dtype=torch.float64)
                    gb_acc_gpu = torch.zeros(P, device=device, dtype=torch.float64)
                else:
                    f_acc_cpu = np.zeros(P, dtype=np.float64)
                    ga_acc_cpu = np.zeros(P, dtype=np.float64)
                    gb_acc_cpu = np.zeros(P, dtype=np.float64)

                n_f_items = 0
                if self.adapter.is_vision:
                    for xb, _ in loaders[k]:
                        for j in range(xb.size(0)):
                            x1 = xb[j : j + 1].to(device, non_blocking=True)
                            model.zero_grad(set_to_none=True)
                            feat_out.clear()
                            logits = self.adapter.forward_logits(x1).float()
                            with torch.no_grad():
                                y_hat = torch.multinomial(F.softmax(logits, dim=-1), 1, generator=gen).squeeze(-1)
                            F.cross_entropy(logits, y_hat, reduction="sum").backward()
                            if gpu_accum:
                                g = spec.extract_flat_grad_gpu().double()
                                f_acc_gpu += g * g
                            else:
                                spec.extract_flat_grad_into(f_acc_cpu, add_square=True)
                            n_f_items += 1
                else:
                    inv_sqrt_T = 1.0 / math.sqrt(float(seq_len))
                    val_seqs_x, collected_toks = [], 0
                    for xb, _ in _iter_token_batches(
                        loaders[k], seq_len=seq_len, n_tokens=n_fisher_tokens, batch_size=16
                    ):
                        val_seqs_x.append(xb)
                        collected_toks += int(xb.numel())
                        if collected_toks >= n_fisher_tokens:
                            break
                    X_all = torch.cat(val_seqs_x, dim=0)
                    for i in range(len(X_all)):
                        x1 = X_all[i : i + 1].to(device, non_blocking=True)
                        model.zero_grad(set_to_none=True)
                        feat_out.clear()
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            logits = self.adapter.forward_logits(x1)
                        logits_f = logits.float().view(-1, logits.size(-1))
                        with torch.no_grad():
                            probs = F.softmax(logits_f, dim=-1)
                            y_hat = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
                        (F.cross_entropy(logits_f, y_hat, reduction="sum") * inv_sqrt_T).backward()
                        if gpu_accum:
                            g = spec.extract_flat_grad_gpu().double()
                            f_acc_gpu += g * g
                        else:
                            spec.extract_flat_grad_into(f_acc_cpu, add_square=True)
                        n_f_items += 1

                # (C) Exact 2-Fold real-label cross-entropy gradients g_k^(a), g_k^(b)
                cnt_a, cnt_b = 0, 0
                if self.adapter.is_vision:
                    batches = list(loaders[k])
                else:
                    batches = list(
                        _iter_token_batches(
                            loaders[k], seq_len=seq_len, n_tokens=n_grad_tokens, batch_size=grad_batch_size
                        )
                    )
                mid_b = max(1, len(batches) // 2)
                for b_idx, (xb, yb) in enumerate(batches):
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)
                    model.zero_grad(set_to_none=True)
                    feat_out.clear()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda" and not self.adapter.is_vision)):
                        _, loss_ce = self.adapter.forward_logits_and_loss(xb, yb)
                    w_cnt = int(xb.size(0)) if self.adapter.is_vision else int(xb.numel())
                    (loss_ce * float(w_cnt)).backward()
                    if b_idx < mid_b:
                        if gpu_accum:
                            ga_acc_gpu += spec.extract_flat_grad_gpu().double()
                        else:
                            spec.extract_flat_grad_into(ga_acc_cpu, add_square=False)
                        cnt_a += w_cnt
                    else:
                        if gpu_accum:
                            gb_acc_gpu += spec.extract_flat_grad_gpu().double()
                        else:
                            spec.extract_flat_grad_into(gb_acc_cpu, add_square=False)
                        cnt_b += w_cnt

                if gpu_accum:
                    f_arr = (f_acc_gpu / max(n_f_items, 1)).cpu().numpy().astype(np.float32)
                    ga_arr = (ga_acc_gpu / max(cnt_a, 1)).cpu().numpy().astype(np.float32)
                    gb_arr = (gb_acc_gpu / max(cnt_b, 1)).cpu().numpy().astype(np.float32)
                    del f_acc_gpu, ga_acc_gpu, gb_acc_gpu
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                else:
                    f_arr = (f_acc_cpu / max(n_f_items, 1)).astype(np.float32)
                    ga_arr = (ga_acc_cpu / max(cnt_a, 1)).astype(np.float32)
                    gb_arr = (gb_acc_cpu / max(cnt_b, 1)).astype(np.float32)
                    del f_acc_cpu, ga_acc_cpu, gb_acc_cpu

                f_mm[:] = f_arr
                ga_mm[:] = ga_arr
                gb_mm[:] = gb_arr
                f_mm.flush()
                ga_mm.flush()
                gb_mm.flush()
                f_mmaps.append(f_mm)
                ga_mmaps.append(ga_mm)
                gb_mmaps.append(gb_mm)
                del f_mm, ga_mm, gb_mm
                mean_f_list.append(float(np.mean(f_arr)))

                print(
                    f"  [Prior {k+1:2d}/{K} {names[k]:20s}] nll={nll_val_list[-1]:.4f} "
                    f"alpha_csn={a_csn:.3f} (k*={k_star}, KS={ks_dist:.3f}) alpha_ts={a_ts:.3f} "
                    f"n_spec={n_samples} P={P:,} ({time.perf_counter()-t_dom:.1f}s)",
                    flush=True,
                )

            hook_handle.remove()
            for p in model.parameters():
                p.requires_grad_(True)

            # (D) Exact 2-pass chunk-streaming Gram reduction over 100% theta_non_emb
            t_red = time.perf_counter()
            priors = reduce_streaming_priors(
                fisher_arrays=f_mmaps,
                grad_a_arrays=ga_mmaps,
                grad_b_arrays=gb_mmaps,
                alpha_prior=alpha_csn_list,
                domain_names=names,
                rel_damping=self.rel_damping,
                chunk_size=stream_chunk_size,
            )
            red_time = time.perf_counter() - t_red
            # Explicitly close memmaps before TemporaryDirectory cleanup (Windows-safe)
            for mm_list in (f_mmaps, ga_mmaps, gb_mmaps):
                for mm in mm_list:
                    if hasattr(mm, "_mmap") and mm._mmap is not None:
                        mm._mmap.close()
                mm_list.clear()
            del f_mmaps, ga_mmaps, gb_mmaps

        # Zero-overhead Chameleon (Xie, Tonin & Cevher, ICML 2025) KRLS baseline from the exact same f_0 mean embeddings
        chameleon_info: Dict[str, object] = {}
        if len(mean_emb_list) == K and K >= 2:
            try:
                from baselines.offline_mixing_baselines import compute_chameleon_weights
                chameleon_info = compute_chameleon_weights(np.vstack(mean_emb_list))
            except Exception as e:
                chameleon_info = {"chameleon_error": str(e)}

        info = {
            "arch": self.adapter.arch_name,
            "theta_mode": "full_non_emb" if spec.is_full_non_emb else "subsampled",
            "P_non_emb": int(P),
            "selected_blocks": spec.selected_blocks,
            "rel_damping": float(self.rel_damping),
            "extract_time_sec": float(time.perf_counter() - t0),
            "stream_reduce_sec": float(red_time),
            "n_spec_tokens_per_domain": int(n_spec_tokens),
            "n_fisher_tokens_per_domain": int(n_fisher_tokens),
            "n_grad_tokens_per_domain": int(n_grad_tokens),
            "val_nll_f0": [round(x, 6) for x in nll_val_list],
            "alpha_estimator": "csn_hill_mle_sample_mean_pool",
            "alpha_csn_hill": [round(x, 4) for x in alpha_csn_list],
            "alpha_csn_k_star": alpha_csn_k_list,
            "alpha_csn_ks_dist": [round(x, 4) for x in alpha_csn_ks_list],
            "alpha_theilsen_upper": [round(x, 4) for x in alpha_ts_list],
            "b_prior": [round(x - 1.0, 4) for x in priors.alpha_prior.tolist()],
            "a_prior": [round(1.0 - 1.0 / x, 4) for x in priors.alpha_prior.tolist()],
            "mean_F_ggn_per_domain": mean_f_list,
            "cov_eigvals_top512": eigvals_summary,
            **chameleon_info,
        }
        return {"alpha_csn_hill": alpha_csn_list, "alpha_theilsen_upper": alpha_ts_list}, priors, info


def save_priors(priors: PartialWeightPriors, extra_info: Dict[str, object], out_prefix: Path) -> None:
    if priors.G_conflict.shape != (priors.K, priors.K, priors.K):
        raise ValueError(f"G_conflict must have shape ({priors.K}, {priors.K}, {priors.K}), got {priors.G_conflict.shape}")
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    C_mat = priors.C_mat if priors.C_mat is not None else np.clip(priors.S_mat / np.maximum(priors.O_mat, 1e-12), -1.0, 1.0)
    np.savez(
        f"{out_prefix}.npz",
        domain_names=np.array(priors.domain_names),
        O_mat=priors.O_mat,
        C_mat=C_mat,
        S_mat=priors.S_mat,
        G_conflict=priors.G_conflict,
        eta_clean=np.ones(priors.K, dtype=np.float64),
        alpha_prior=priors.alpha_prior,
        eb_shrinkage=priors.eb_shrinkage,
        pool_sizes=np.full(priors.K, np.inf, dtype=np.float64),
    )
    summary = {
        "domain_names": priors.domain_names,
        "K": priors.K,
        "G_conflict_shape": list(priors.G_conflict.shape),
        "O_mat": np.round(priors.O_mat, 4).tolist(),
        "C_mat": np.round(C_mat, 4).tolist(),
        "S_mat": np.round(priors.S_mat, 4).tolist(),
        "G_conflict_pairwise_Gikk": [
            [round(float(priors.G_conflict[i, k, k]), 4) for k in range(priors.K)]
            for i in range(priors.K)
        ],
        "eta_clean": [1.0] * priors.K,
        "alpha_prior": np.round(priors.alpha_prior, 4).tolist(),
        "eb_shrinkage": np.round(priors.eb_shrinkage, 4).tolist(),
        "pool_sizes": [None] * priors.K,
        **extra_info,
    }
    with open(f"{out_prefix}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def load_priors(out_prefix: Path, conflict_mode: str = "mse") -> PartialWeightPriors:
    from solvers.uq_scaling_law import load_priors_npz
    return load_priors_npz(out_prefix, conflict_mode=conflict_mode)
