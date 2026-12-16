"""
Unified Zero-Magic-Number GPU Prior Extractor (`scripts/extract_pile_17d_priors.py`).

Supports ALL LLM reference models f_0 in one clean CLI:
  - 17D Pile       : `--arch llama --model_id sail/data-mixture-human-1b --revision seed-1`
  - 7D SlimPajama  : `--arch llama --model_id runs/fast_core_proof/slimpajama_f0_122m/hf_ckpt`
  - 4D Local GPT   : `--arch gpt2  --gpt_ckpt runs/track2b_strict/f0_gpt120m_uniform.pt`

Extracts exact 100% theta_non_emb True Diagonal GGN Fisher F_k + 2-fold EB natural gradients
via disk-backed 2-pass streaming, and sample-level global mean-pooled covariance Sigma_i +
Clauset-Shalizi-Newman (2009) KS-optimal exact Hill MLE for alpha_i.
Optionally compares against a legacy `.npz` prefix (`--legacy_prefix`) to log unbiasedness correlation.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

ROOT = Path(os.environ.get("UQ_EXPLORE_ROOT", Path(__file__).resolve().parents[1]))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.extract_partial_weight_priors import (
    PriorExtractorAdapter,
    build_model_adapter,
    save_priors,
)
from scripts.gpt_model import GPTConfig, GPTModel
from solvers.domain_config import DomainConfig
from solvers.uq_scaling_law import load_priors_npz


def _load_model(args: argparse.Namespace, device: torch.device) -> tuple[torch.nn.Module, int, str]:
    if args.arch == "gpt2":
        if not args.gpt_ckpt:
            raise ValueError("--gpt_ckpt is required when --arch gpt2")
        cfg = GPTConfig.gpt_120m() if args.gpt_size == "120m" else GPTConfig.gpt_500m()
        model = GPTModel(cfg)
        ckpt = torch.load(args.gpt_ckpt, map_location="cpu", weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        state = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in state.items()}
        model.load_state_dict(state, strict=True)
        model = model.to(device=device, dtype=torch.bfloat16)
        n_params = sum(p.numel() for p in model.parameters())
        return model, n_params, str(args.gpt_ckpt)

    if not args.model_id:
        raise ValueError("--model_id is required when --arch llama")
    load_kwargs = {"torch_dtype": torch.bfloat16}
    if args.revision:
        load_kwargs["revision"] = args.revision
    model = AutoModelForCausalLM.from_pretrained(args.model_id, **load_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    return model, n_params, args.model_id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", type=str, default="llama", choices=["llama", "gpt2"])
    parser.add_argument("--model_id", type=str, default="")
    parser.add_argument("--revision", type=str, default="")
    parser.add_argument("--gpt_ckpt", type=str, default="")
    parser.add_argument("--gpt_size", type=str, default="120m", choices=["120m", "500m"])
    parser.add_argument("--domain_config", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="")
    parser.add_argument("--out_prefix", type=str, required=True)
    parser.add_argument("--legacy_prefix", type=str, default="")
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--n_spec_tokens", type=int, default=0, help="0 = auto Marchenko-Pastur 4*d*seq_len")
    parser.add_argument("--n_fisher_tokens", type=int, default=100_000)
    parser.add_argument("--n_grad_tokens", type=int, default=1_000_000)
    parser.add_argument("--spec_batch_size", type=int, default=16)
    parser.add_argument("--grad_batch_size", type=int, default=4)
    parser.add_argument("--rel_damping", type=float, default=1e-2)
    parser.add_argument("--stream_chunk_size", type=int, default=4_000_000)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = DomainConfig.from_json(args.domain_config)
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True

    t_load = time.perf_counter()
    model, n_params, src_label = _load_model(args, device)
    print(f"Loaded {type(model).__name__} ({n_params/1e6:.2f}M params) from {src_label} in {time.perf_counter()-t_load:.1f}s", flush=True)

    data_dir = Path(args.data_dir) if args.data_dir else Path(cfg.data_dir)
    val_loaders = {}
    for d in cfg.domain_names:
        fname = cfg.val_files.get(d, f"val_{d}.bin") if hasattr(cfg, "val_files") and cfg.val_files else f"val_{d}.bin"
        val_loaders[d] = np.memmap(data_dir / fname, dtype=np.uint16, mode="r")

    adapter = build_model_adapter(model, arch=args.arch)
    extractor = PriorExtractorAdapter(
        adapter,
        use_full_non_emb=True,
        rel_damping=args.rel_damping,
        seed=args.seed,
    )
    _, priors, info = extractor.extract(
        val_loaders=val_loaders,
        device=device,
        domain_names=cfg.domain_names,
        seq_len=args.seq_len,
        n_spec_tokens=None if args.n_spec_tokens <= 0 else args.n_spec_tokens,
        n_fisher_tokens=args.n_fisher_tokens,
        n_grad_tokens=args.n_grad_tokens,
        spec_batch_size=args.spec_batch_size,
        grad_batch_size=args.grad_batch_size,
        stream_chunk_size=args.stream_chunk_size,
    )
    info["source_model_id"] = src_label
    info["source_revision"] = args.revision or "main"
    info["n_params"] = int(n_params)
    info["prior_extract_gpu_h"] = float(info["extract_time_sec"]) / 3600.0

    # Optional comparison vs legacy 405k priors (logs exact unbiasedness check!)
    if args.legacy_prefix and Path(f"{args.legacy_prefix}.npz").exists():
        leg = load_priors_npz(args.legacy_prefix, alpha_min=1.05, use_raw_alpha=True, conflict_mode="mse")
        off = ~np.eye(priors.K, dtype=bool)
        corr_O = float(np.corrcoef(priors.O_mat[off], leg.O_mat[off])[0, 1])
        corr_C = float(np.corrcoef(priors.C_mat[off], leg.C_mat[off])[0, 1])
        corr_a = float(np.corrcoef(priors.alpha_prior, leg.alpha_prior)[0, 1])
        info["legacy_405k_parity"] = {
            "pearson_O_offdiag": round(corr_O, 4),
            "pearson_C_offdiag": round(corr_C, 4),
            "pearson_alpha": round(corr_a, 4),
            "legacy_alpha": [round(float(x), 4) for x in leg.alpha_prior.tolist()],
        }
        print(f"  [100% vs 405k Parity] Pearson O={corr_O:.4f}, C={corr_C:.4f}, alpha={corr_a:.4f}", flush=True)

    out_prefix = Path(args.out_prefix)
    save_priors(priors, info, out_prefix)
    print(
        f"[DONE] Saved {out_prefix}.npz/.json | P_non_emb={info['P_non_emb']:,} | "
        f"time={info['extract_time_sec']:.1f}s ({info['prior_extract_gpu_h']:.4f} GPU-h)",
        flush=True,
    )
    print(f"  alpha_csn_hill       = {info['alpha_csn_hill']}", flush=True)
    print(f"  alpha_theilsen_upper = {info['alpha_theilsen_upper']}", flush=True)
    print(f"  eb_shrinkage         = {[round(x, 3) for x in priors.eb_shrinkage.tolist()]}", flush=True)
    if "chameleon_h_pt" in info:
        print(f"  chameleon_h_pt (f0)  = {info['chameleon_h_pt']}", flush=True)


if __name__ == "__main__":
    main()
