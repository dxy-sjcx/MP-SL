#!/usr/bin/env python3
"""
[G0] Fast CPU Audit: Compare `token_level` vs `segments64` vs `original` spectral slopes
under the ONE unified effective-capacity MP-SL solver (M=5, 20 random subsets).

Prints a clean 3-benchmark comparison table (Dom MRE, w-MRE, Spearman rho, Top-1 Regret)
and checks whether switching to zero-window `token_level` improves or matches `segments64`.
Does NOT modify `run_manifest.json` automatically; writes `runs/acl_final/diagnostics/g0_token_level_audit.json`.
"""
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

os.environ["OMP_NUM_THREADS"] = "1"

ROOT = Path(os.environ.get("UQ_EXPLORE_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_phase1_cpu_decision import load_local4d, load_pile17, load_slimpajama7
from solvers.uq_scaling_law import PartialWeightPriors, UQScalingLawSolver, compute_exact_metrics, load_priors_npz


def parse_pos(val: str):
    return [int(x.strip()) for x in str(val).strip().strip("[]").replace(";", ",").split(",") if x.strip()]


def eval_granularity(Htr, Ltr, Ntr, Dtr, Hev, Lev, Nev, Dev, pr_base, alpha, xmin, W_dict, pos_list):
    mres, wmres, rhos, regs = [], [], [], []
    pr = PartialWeightPriors(
        domain_names=pr_base.domain_names, K=pr_base.K,
        O_mat=pr_base.O_mat, S_mat=pr_base.S_mat, G_conflict=pr_base.G_conflict,
        eta_clean=np.ones(pr_base.K), alpha_prior=np.clip(alpha, 1.05, 5.0),
        eb_shrinkage=np.ones(pr_base.K), pool_sizes=np.full(pr_base.K, np.inf),
    )
    for pos in pos_list:
        Ns = Ntr[pos] if np.ndim(Ntr) > 0 else Ntr
        Ds = Dtr[pos] if np.ndim(Dtr) > 0 else Dtr
        s = UQScalingLawSolver(pr, x_min_rel=xmin, d0_rel=1e-5, alpha_min=1.05, conflict_coupling="capacity", seed=42)
        s.fit_anchor(Htr[pos], Ltr[pos], Ns, Ds, n_restarts=5, max_iter=320)
        Lp = s.predict_losses(Hev, Nev, Dev)
        em = compute_exact_metrics(Lp, Lev, W_dict)
        mres.append(em["domain_mre_pct"])
        wmres.append(float(np.mean([v["weighted_mre_pct"] for v in em["per_w"].values()])))
        rhos.append(float(np.mean([v["rho"] for v in em["per_w"].values()])))
        regs.append(float(np.mean([v["top1_regret"] for v in em["per_w"].values()])))
    return {
        "dom_mre": float(np.mean(mres)), "dom_mre_std": float(np.std(mres)),
        "w_mre": float(np.mean(wmres)), "rho": float(np.mean(rhos)), "regret": float(np.mean(regs)),
    }


def main():
    manifest = json.load(open(ROOT / "splits_manifest.json", encoding="utf-8"))
    subs = pd.read_csv(ROOT / "runs" / "acl_final" / "subset_positions.csv")
    diag = ROOT / "runs" / "acl_final" / "diagnostics"

    d4 = load_local4d(manifest)
    p4 = load_priors_npz(ROOT / "runs/acl_final/priors_4d_gpt_100pct", alpha_min=1.05, use_raw_alpha=True, conflict_mode="mse")
    W4 = {"w0_Macro": [0.25]*4, "w1_CodeMath": [0.10, 0.45, 0.35, 0.10], "w2_Knowledge": [0.50, 0.10, 0.15, 0.25], "w3_PG19_Heavy": [0.15, 0.15, 0.10, 0.60], "w4_SingleGitHub": [0,1,0,0], "w5_SingleSE": [0,0,1,0]}

    H7_122, L7_122, H7_310, L7_310, d7 = load_slimpajama7()
    bm7 = manifest["benchmarks"]["slimpajama_7d"]
    p7 = load_priors_npz(ROOT / "runs/acl_final/priors_7d_slimpajama_100pct", alpha_min=1.05, use_raw_alpha=True, conflict_mode="mse")
    W7 = {"w_macro": [1/7]*7, "w_CodeMath": [0.20,0,0,0.45,0,0.35,0], "w_Knowledge": [0.35,0.25,0,0,0,0,0.40], "w_Web": [0,0,0.50,0,0.50,0,0], "w_SingleWiki": [0,0,0,0,0,0,1], "w_SingleGitHub": [0,0,0,1,0,0,0]}

    H17_all, L17_all, d17 = load_pile17()
    bm17 = manifest["benchmarks"]["pile_17d_1b25b"]
    p17 = load_priors_npz(ROOT / "runs/acl_final/priors_17d_pile_100pct", alpha_min=1.05, use_raw_alpha=True, conflict_mode="mse")
    W17 = {"w_macro": [1/17]*17, "w_PileCC": [1.0 if d=="pile_cc" else 0.0 for d in d17], "w_Code": [0.6 if d=="github" else (0.4 if d=="stackexchange" else 0.0) for d in d17], "w_Academic": [0.4 if d=="arxiv" else (0.3 if d in ("pubmed_central","pubmed_abstracts") else 0.0) for d in d17], "w_ProseBooks": [0.4 if d=="gutenberg_pg_19" else (0.3 if d in ("wikipedia_en","pile_cc") else 0.0) for d in d17]}

    specs = [
        ("17D_Pile", 17, d17, H17_all[bm17["train_indices"]], L17_all[bm17["train_indices"]], 1.1e9, 25e9, H17_all[bm17["val_indices"]], L17_all[bm17["val_indices"]], 1.1e9, 25e9, p17, 0.0015, W17),
        ("7D_SlimPajama", 7, d7, H7_122[bm7["train_indices"]], L7_122[bm7["train_indices"]], 1.22e8, 9.998e9, H7_310, L7_310, 3.10e8, 20e9, p7, 0.0, W7),
        ("4D_GPT", 4, d4["domains"], d4["H_tr"], d4["L_tr"], d4["N_tr"], d4["D_tr"], d4["H_500"], d4["L_500"], d4["N_500"], d4["D_500"], p4, 0.0, W4),
    ]

    out = {}
    for bm, k, doms, Htr, Ltr, Ntr, Dtr, Hev, Lev, Nev, Dev, pr, xmin, Wd in specs:
        sp_path = diag / f"spectrum_{k}d_with_token_level.json"
        sp = json.load(open(sp_path, encoding="utf-8"))
        pos_list = [parse_pos(r["train_positions"]) for _, r in subs[(subs["benchmark"]==bm)&(subs["M"]==5)&(subs["sample"].str.startswith("rand_"))].iterrows()]
        out[bm] = {}
        print(f"\n=== [G0 Audit] {bm} (M=5, 20 rand) ===")
        for gran in ("original", "segments64", "token_level"):
            alpha = np.array([sp[d][gran]["alpha_csn"] for d in doms], dtype=float)
            res = eval_granularity(Htr, Ltr, Ntr, Dtr, Hev, Lev, Nev, Dev, pr, alpha, xmin, Wd, pos_list)
            res["alphas"] = {d: round(float(a), 4) for d, a in zip(doms, alpha)}
            out[bm][gran] = res
            print(f"  {gran:12s}: DomMRE={res['dom_mre']:.2f}+-{res['dom_mre_std']:.2f}% | wMRE={res['w_mre']:.2f}% | rho={res['rho']:.3f} | reg={res['regret']:.4f}")

    out_path = diag / "g0_token_level_audit.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
