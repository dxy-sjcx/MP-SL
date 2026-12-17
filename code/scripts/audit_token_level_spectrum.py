#!/usr/bin/env python3
"""
[G0] 2-Minute GPU Audit: Zero-Window Token-Level vs. Local-Span (64) vs. Sequence-Mean Spectral Slopes.

Computes exact streaming covariance of final_norm activations (the exact lm_head input)
at three pooling granularities across 4D GPT-120M, 7D SlimPajama LLaMA-122M, and 17D Pile 1B:
  1. original    : 1024-token sequence mean (n = 4 * d sequences)
  2. segments64  : 64-token local-span mean (n = 64 * d spans)
  3. token_level : zero-window per-token activations (n = 4096 * d tokens, streamed in float64)

Usage:
  python scripts/audit_token_level_spectrum.py --domains 4 --gpu 0
  python scripts/audit_token_level_spectrum.py --domains 7 --gpu 0
  python scripts/audit_token_level_spectrum.py --domains 17 --gpu 0
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.extract_partial_weight_priors import _iter_token_batches, build_model_adapter
from scripts.extract_pile_17d_priors import _load_model
from solvers.uq_scaling_law import (
    estimate_alpha_csn_hill,
    estimate_alpha_theilsen_upper,
    estimate_power_law_alpha,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "acl_final" / "diagnostics"


def _summarize_cov(first: torch.Tensor, second: torch.Tensor, n: int) -> dict:
    d = int(first.numel())
    mu = first / float(n)
    cov = second / float(n) - torch.outer(mu, mu)
    cov = 0.5 * (cov + cov.T)
    eig = torch.linalg.eigvalsh(cov).flip(0).cpu().numpy()
    alpha, cut, ks = estimate_alpha_csn_hill(eig)
    return dict(
        n=int(n),
        d=d,
        rank_bound=min(int(n) - 1, d),
        alpha_csn=float(alpha),
        k_star=int(cut),
        ks=float(ks),
        alpha_wls_raw=float(estimate_power_law_alpha(eig)[1]),
        alpha_theilsen=float(estimate_alpha_theilsen_upper(eig)[0]),
        eigenvalues_above_zero=int(np.count_nonzero(eig > 1e-30)),
    )


@torch.inference_mode()
def stream_collect_three_granularities(adapter, tokens: np.ndarray, device: torch.device, n_seq: int) -> dict:
    d = int(adapter.hidden_size())
    acc = {
        k: (
            torch.zeros(d, dtype=torch.float64, device=device),
            torch.zeros((d, d), dtype=torch.float64, device=device),
            0,
        )
        for k in ("original", "segments64", "token_level")
    }
    activations = []
    hook = adapter.final_norm_module().register_forward_hook(lambda mod, args, out: activations.append(out))
    try:
        for x, _ in _iter_token_batches(tokens, 1024, n_seq * 1024, 16):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                adapter.forward_logits(x.to(device))
            z = activations.pop().to(dtype=torch.float64)  # (B, 1024, d)
            z_seq = z.mean(dim=1)  # (B, d)
            z_seg = z.reshape(-1, 64, d).mean(dim=1)  # (B*16, d)
            z_tok = z.reshape(-1, d)  # (B*1024, d)
            for key, mat in (("original", z_seq), ("segments64", z_seg), ("token_level", z_tok)):
                f1, f2, cnt = acc[key]
                f1 += mat.sum(dim=0)
                f2 += mat.T @ mat
                acc[key] = (f1, f2, cnt + int(mat.shape[0]))
    finally:
        hook.remove()
    return {key: _summarize_cov(f1, f2, cnt) for key, (f1, f2, cnt) in acc.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", type=int, required=True, choices=[4, 7, 17])
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    k = args.domains
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True

    name = {4: "4d_local", 7: "7d_slimpajama", 17: "17d_pile"}[k]
    cfg = json.loads((ROOT / f"configs/domains_{name}.json").read_text(encoding="utf-8"))
    model_args = argparse.Namespace(
        arch=cfg["model_arch"],
        gpt_size="120m",
        gpt_ckpt=str(ROOT / "runs/track2b_strict/f0_gpt120m_uniform.pt"),
        model_id="sail/data-mixture-human-1b" if k == 17 else str(ROOT / "runs/fast_core_proof/slimpajama_f0_122m/hf_ckpt"),
        revision="seed-1" if k == 17 else "",
    )
    model, _, _ = _load_model(model_args, device)
    adapter = build_model_adapter(model.eval(), arch=cfg["model_arch"])
    n_seq = 4 * int(adapter.hidden_size())
    OUT.mkdir(parents=True, exist_ok=True)

    results = {}
    for dname in cfg["domain_names"]:
        val = np.fromfile(Path(cfg["data_dir"]) / cfg["val_files"][dname], dtype="<u2")
        stats = stream_collect_three_granularities(adapter, val, device, n_seq)
        results[dname] = stats
        print(
            f"[{k}D] {dname:18s} | "
            + " | ".join(
                f"{lbl}: Hill={r['alpha_csn']:.4f} (KS={r['ks']:.4f}, k*={r['k_star']})"
                for lbl, r in stats.items()
            ),
            flush=True,
        )

    out_path = OUT / f"spectrum_{k}d_with_token_level.json"
    out_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
