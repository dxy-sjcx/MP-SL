"""
ACL 2027 Final All-in-One CPU Suite (`scripts/run_final_cpu_suite.py`).

Produces ALL finalized CPU tables, multi-w evaluations, 9-row ablations, and frozen
`final_gpu_plan.json` mixtures under the locked zero-magic-number `MP-SL` formulation:
  - Auto-uses `runs/acl_final/priors_*` (100% theta_non_emb + CSN Hill MLE) when present,
    falling back seamlessly to `runs/fast_core_proof/priors_*` for local verification.
  - Task 1: Full M-sweep MRE across 17D Pile, 7D SlimPajama (122M->310M), 4D GPT (120M->500M).
  - Task 2: Expanded multi-w evaluation (5-6 targets/benchmark incl. single-domain Obs. 2 targets).
  - Task 3: Unified 9-row ablation ladder + prior quality diagnostics.
  - Task 4: Freeze `final_gpu_plan.json` for ACL P0 & P1 closed-loop GPU runs
            (incl. finite-pool `c1_wor` `w_SingleWiki` mixture for LLaMA-310M/20B!).

Usage:
  python scripts/run_final_cpu_suite.py --workers 12           # full suite (~8-10 min)
  python scripts/run_final_cpu_suite.py --quick --workers 8    # fast smoke test (~25s)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

ROOT = Path(os.environ.get("UQ_EXPLORE_ROOT", Path(__file__).resolve().parents[1]))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from baselines.offline_mixing_baselines import (
    BiMixBaseline,
    DMLExpBaseline,
    DZOfficialBaseline,
    OlmixLogLinBaseline,
    RegMixBaseline,
    ShukorAddBaseline,
)
from solvers.uq_scaling_law import (
    PartialWeightPriors,
    UQScalingLawSolver,
    compute_exact_metrics,
    farthest_point_sampling,
    load_priors_npz,
)
from solvers.uq_v2 import effective_weights_c1_wor
from run_phase1_cpu_decision import (
    ALPHA_MIN,
    FAST_DIR,
    SOLVER_SEED,
    center_fixed_random_subsets,
    load_local4d,
    load_pile17,
    load_slimpajama7,
)


def _w_from_names(doms: Sequence[str], picks: Dict[str, float]) -> List[float]:
    w = np.zeros(len(doms), dtype=np.float64)
    for name, val in picks.items():
        if name not in doms:
            raise KeyError(f"Domain '{name}' not in {list(doms)}")
        w[list(doms).index(name)] = float(val)
    return (w / np.sum(w)).tolist()


def _clone_priors(p: PartialWeightPriors, O_mat=None, G_conflict=None) -> PartialWeightPriors:
    return PartialWeightPriors(
        domain_names=list(p.domain_names),
        K=p.K,
        O_mat=p.O_mat.copy() if O_mat is None else O_mat.copy(),
        S_mat=p.S_mat.copy(),
        G_conflict=p.G_conflict.copy() if G_conflict is None else G_conflict.copy(),
        eta_clean=p.eta_clean.copy(),
        alpha_prior=p.alpha_prior.copy(),
        eb_shrinkage=p.eb_shrinkage.copy(),
        pool_sizes=p.pool_sizes.copy(),
        C_mat=None if p.C_mat is None else p.C_mat.copy(),
    )


def solve_finite_pool_mixture(
    sol: UQScalingLawSolver,
    w: Sequence[float],
    N: float,
    D: float,
    pool_sizes: Sequence[float],
    pool_tau: float = 0.5,
    steps: int = 600,
    lr: float = 0.4,
    n_restarts: int = 5,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Solve h* on Delta^{K-1} under Appendix A.1 finite-pool `c1_wor` saturation map
    (used for ACL Observation 2 scarce-domain LLM test, e.g., Wikipedia |D_wiki|=2B < D=20B).
    """
    assert sol.params_ is not None
    p = sol.params_
    K = sol.K
    w_arr = np.asarray(w, dtype=np.float64)
    w_arr = w_arr / np.sum(w_arr)
    pools = np.asarray(pool_sizes, dtype=np.float64)
    N_hat = max(float(N) / p.N_ref, 1e-8)
    D_hat = max(float(D) / p.D_ref, 1e-8)
    T = sol._transfer_matrix(p.kappa)

    def _eval(h: np.ndarray) -> Tuple[float, np.ndarray]:
        h_s = np.maximum(h, 1e-12)
        h_tilde, rho = effective_weights_c1_wor(h_s, D, pools, pool_mode="c1_wor", pool_tau=pool_tau)
        D_eff = D_hat * (T @ h_tilde) + sol.d0_rel
        L_data = p.A * (D_eff ** (-p.a))
        F_data = float(np.dot(w_arr, L_data))
        coeff_i = w_arr * p.a * p.A * (D_eff ** (-p.a - 1.0))
        grad_data = -D_hat * rho * (T.T @ coeff_i)

        from solvers.uq_scaling_law import solve_inner_capacity
        x_star, lam = solve_inner_capacity(h_s, p.c, p.b, N_cap=N_hat, x_min_rel=sol.x_min_rel)
        L_cap = p.c * (x_star ** (-p.b))
        F_cap = float(np.dot(w_arr, L_cap))
        F_floor = float(np.dot(w_arr, p.E))

        Q_vec = np.zeros(K, dtype=np.float64)
        F_conf = 0.0
        grad_conf = np.zeros(K, dtype=np.float64)
        is_cap_coupled = getattr(sol, "conflict_coupling", "capacity") == "capacity"
        if p.gamma > 0.0:
            for i in range(K):
                if w_arr[i] == 0.0:
                    continue
                num = h_tilde * sol.O_mat_[i]
                dc = max(float(np.sum(num)), 1e-15)
                pi = num / dc
                g_pi = sol.G_conf_[i] @ pi
                qi = float(np.dot(pi, g_pi))
                Q_vec[i] = qi
                if is_cap_coupled:
                    denom_i = 1.0 + p.gamma * qi
                    mult_i = denom_i ** p.b[i]
                    F_conf += w_arr[i] * L_cap[i] * (mult_i - 1.0)
                    dL_dQ_i = p.gamma * p.b[i] * L_cap[i] * (denom_i ** (p.b[i] - 1.0))
                    grad_conf += w_arr[i] * dL_dQ_i * rho * (2.0 * sol.O_mat_[i] / dc) * (g_pi - qi)
                else:
                    F_conf += p.gamma * w_arr[i] * qi
                    grad_conf += p.gamma * w_arr[i] * rho * (2.0 * sol.O_mat_[i] / dc) * (g_pi - qi)

        w_cap = w_arr * ((1.0 + p.gamma * Q_vec) ** p.b) if is_cap_coupled else w_arr
        active = (x_star > sol.x_min_rel * N_hat * (1.0 + 1e-9)) if sol.x_min_rel > 0.0 else np.ones(K, dtype=bool)
        nu = np.where(active, x_star / (p.b + 1.0), 0.0)
        s_nu = float(np.sum(nu))
        R_bar = float(np.sum(nu * (w_cap / h_s)) / s_nu) if s_nu > 1e-15 else 0.0
        grad_cap = np.where(active, (lam * nu / h_s) * (R_bar - (w_cap / h_s)), 0.0)
        return float(F_cap + F_data + F_conf + F_floor), grad_cap + grad_data + grad_conf

    rng = np.random.default_rng(seed + 101)
    inits = [np.full(K, 1.0 / K), np.clip(w_arr + 0.05 / K, 1e-4, 1.0)]
    inits[1] /= np.sum(inits[1])
    for _ in range(max(0, n_restarts - 2)):
        inits.append(rng.dirichlet(np.ones(K)))

    best_J, best_h = float("inf"), inits[0].copy()
    for h0 in inits:
        h = h0.copy()
        for t in range(steps):
            J, g = _eval(h)
            if J < best_J:
                best_J, best_h = J, h.copy()
            g_scale = float(np.max(np.abs(g))) + 1e-12
            eta = lr / np.sqrt(1.0 + 0.05 * t)
            h = h * np.exp(np.clip(-eta * (g / g_scale), -4.0, 4.0))
            h = np.maximum(h, 1e-4)
            h /= np.sum(h)
    return {"h_star": [round(float(x), 6) for x in (best_h / np.sum(best_h)).tolist()], "pred_loss": round(best_J, 6)}


def _run_task(task: Dict[str, object]) -> Dict[str, object]:
    var = str(task["variant"])
    H_tr = np.asarray(task["H_tr"], dtype=np.float64)
    L_tr = np.asarray(task["L_tr"], dtype=np.float64)
    N_tr, D_tr = task["N_tr"], task["D_tr"]
    K = int(H_tr.shape[1])
    lbl = str(task["subset_label"])
    is_full = lbl == "full"
    is_canon = lbl == "canonical"

    n_restarts = 10 if is_full else (6 if is_canon else 5)
    max_iter = 400 if (is_full or is_canon) else 350
    n_basins = 8 if (is_full or is_canon) else 5
    n_seeds = 3 if (is_full or is_canon) else 2

    t0 = time.perf_counter()
    if var == "RegMix":
        sol = RegMixBaseline(K=K, seed=SOLVER_SEED)
        sol.fit(H_tr, L_tr, N_tr, D_tr)
    elif var == "DML-Exp":
        sol = DMLExpBaseline(K=K, seed=SOLVER_SEED)
        sol.fit(H_tr, L_tr, N_tr, D_tr, n_restarts=4, max_iter=300)
    elif var == "Shukor-Add":
        sol = ShukorAddBaseline(K=K, seed=SOLVER_SEED)
        sol.fit(H_tr, L_tr, N_tr, D_tr, n_restarts=4, max_iter=300)
    elif var == "Olmix-LogLin":
        sol = OlmixLogLinBaseline(K=K, seed=SOLVER_SEED)
        sol.fit(H_tr, L_tr, N_tr, D_tr)
    elif var == "BiMix":
        sol = BiMixBaseline(K=K, d0_rel=task["d0_rel"], seed=SOLVER_SEED)
        sol.fit(H_tr, L_tr, N_tr, D_tr, n_restarts=6, max_iter=350)
    elif var in ("DZ_Official", "DZ_Official_h01"):
        min_h = 0.1 if var == "DZ_Official_h01" else 0.0
        sol = DZOfficialBaseline(K=K, d0_rel=task["d0_rel"], min_h_obs=min_h, seed=SOLVER_SEED)
        sol.fit(H_tr, L_tr, N_tr, D_tr, n_basins=n_basins, n_seeds=n_seeds, max_iter=max_iter)
    elif var == "DZ_Eq3":
        sol = UQScalingLawSolver(K=K, d0_rel=task["d0_rel"], x_min_rel=task["x_min_rel"], alpha_min=ALPHA_MIN, seed=SOLVER_SEED)
        sol.fit_vanilla_dz(H_tr, L_tr, N_tr, D_tr, n_basins=n_basins, n_seeds=n_seeds, max_iter=max_iter)
    elif var == "DZ_Eq3-Coupled":
        sol = UQScalingLawSolver(K=K, d0_rel=task["d0_rel"], x_min_rel=task["x_min_rel"], alpha_min=ALPHA_MIN, seed=SOLVER_SEED)
        sol.fit_dz_coupled(H_tr, L_tr, N_tr, D_tr, alpha_bounds=(ALPHA_MIN, 3.00), n_basins=n_basins, n_seeds=n_seeds, max_iter=max_iter)
    elif var == "MP-SL-NoSG":
        sol = UQScalingLawSolver(priors=task["priors"], d0_rel=task["d0_rel"], x_min_rel=task["x_min_rel"], alpha_min=ALPHA_MIN, seed=SOLVER_SEED)
        sol.fit_anchor(H_tr, L_tr, N_tr, D_tr, fit_kappa=False, fit_gamma=False, n_restarts=n_restarts, max_iter=max_iter)
    elif var == "MP-SL-SynergyOnly":
        sol = UQScalingLawSolver(priors=task["priors"], d0_rel=task["d0_rel"], x_min_rel=task["x_min_rel"], alpha_min=ALPHA_MIN, seed=SOLVER_SEED)
        sol.fit_anchor(H_tr, L_tr, N_tr, D_tr, fit_kappa=True, fit_gamma=False, n_restarts=n_restarts, max_iter=max_iter)
    elif var == "MP-SL-ConflictOnly":
        sol = UQScalingLawSolver(priors=task["priors"], d0_rel=task["d0_rel"], x_min_rel=task["x_min_rel"], alpha_min=ALPHA_MIN, seed=SOLVER_SEED)
        sol.fit_anchor(H_tr, L_tr, N_tr, D_tr, fit_kappa=False, fit_gamma=True, n_restarts=n_restarts, max_iter=max_iter)
    elif var in ("MP-SL", "MP-SL-CurvWF", "MP-SL-UnifPi"):
        sol = UQScalingLawSolver(priors=task["priors"], d0_rel=task["d0_rel"], x_min_rel=task["x_min_rel"], alpha_min=ALPHA_MIN, seed=SOLVER_SEED)
        sol.fit_anchor(H_tr, L_tr, N_tr, D_tr, fit_kappa=True, fit_gamma=True, n_restarts=n_restarts, max_iter=max_iter)
    elif var == "MP-SL-Anchor-Scale":
        sol = UQScalingLawSolver(priors=task["priors"], d0_rel=task["d0_rel"], x_min_rel=task["x_min_rel"], alpha_min=ALPHA_MIN, seed=SOLVER_SEED)
        sol.fit_anchor_scale(H_tr, L_tr, N_tr, D_tr, fit_kappa=True, fit_gamma=True, scale_bounds=(0.2, 3.0), n_restarts=n_restarts, max_iter=max_iter)
    else:
        raise ValueError(f"Unknown variant: {var}")

    cpu_s = float(time.perf_counter() - t0)
    is_uq = isinstance(sol, UQScalingLawSolver)
    kappa_val = float(sol.params_.kappa) if is_uq else 0.0
    gamma_val = float(sol.params_.gamma) if is_uq else 0.0
    if var == "DZ_Eq3":
        p = sol.params_
        b_hit = (p.b <= 0.05 + 1e-3) | (p.b >= 2.00 - 1e-3)
        a_hit = (p.a <= 0.05 + 1e-3) | (p.a >= 0.95 - 1e-3)
        bound_hit_pct = float(100.0 * (np.sum(b_hit) + np.sum(a_hit)) / (2.0 * K))
    elif var == "DZ_Eq3-Coupled":
        alpha_est = sol.params_.b + 1.0
        a_hit = (alpha_est <= ALPHA_MIN + 1e-3) | (alpha_est >= 3.00 - 1e-3)
        bound_hit_pct = float(100.0 * np.mean(a_hit))
    elif var in ("BiMix", "DZ_Official", "DZ_Official_h01"):
        bound_hit_pct = float(sol.bound_hit_pct_)
    else:
        bound_hit_pct = 0.0

    eval_out = {}
    for ev in task["eval_sets"]:
        L_pred = sol.predict_losses(ev["H"], N_vals=ev["N"], D_vals=ev["D"])
        eval_out[ev["name"]] = compute_exact_metrics(L_pred, ev["L"], task["target_weights"])

    solved = None
    if task.get("solve_plan") is not None:
        solved = {}
        for s_key, spec in task["solve_plan"].items():
            if spec.get("pool_sizes") is not None:
                if is_uq:
                    solved[s_key] = solve_finite_pool_mixture(sol, spec["w"], spec["N"], spec["D"], spec["pool_sizes"])
                elif isinstance(sol, DZOfficialBaseline):
                    r = sol.solve(spec["w"], N=spec["N"], D=spec["D"], pool_sizes=spec["pool_sizes"])
                    hs = np.asarray(r["h_star"], dtype=np.float64)
                    solved[s_key] = {
                        "h_star": [round(float(x), 6) for x in (hs / np.sum(hs)).tolist()],
                        "pred_loss": round(float(r["J"]), 6),
                    }
            else:
                r = (
                    sol.solve(spec["w"], N=spec["N"], D=spec["D"], steps=500, lr=0.5, n_restarts=5)
                    if is_uq else sol.solve(spec["w"], N=spec["N"], D=spec["D"])
                )
                hs = np.asarray(r["h_star"], dtype=np.float64)
                solved[s_key] = {
                    "h_star": [round(float(x), 6) for x in (hs / np.sum(hs)).tolist()],
                    "pred_loss": round(float(r["J"]), 6),
                }

    return {
        "benchmark": task["benchmark"],
        "M": task["M"],
        "subset_label": lbl,
        "variant": var,
        "cpu_fit_s": cpu_s,
        "bound_hit_pct": bound_hit_pct,
        "kappa": kappa_val,
        "gamma": gamma_val,
        "eval": eval_out,
        "solved": solved,
    }


def _resolve_prior(acl_dir: Path, name: str, fallback: Path) -> Tuple[Path, str]:
    cand = acl_dir / name
    if Path(f"{cand}.npz").exists():
        return cand, "100pct_non_emb_csn"
    return fallback, "legacy_405k_reconstructed_mse"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--priors_dir", type=str, default=str(ROOT / "runs" / "acl_final"))
    parser.add_argument("--out_dir", type=str, default=str(ROOT / "runs" / "acl_final"))
    parser.add_argument("--workers", type=int, default=min(12, max(1, (os.cpu_count() or 4) - 2)))
    parser.add_argument("--quick", action="store_true", help="Fast smoke test (M=5 canonical + 3 rand + full)")
    args = parser.parse_args()

    t_global = time.perf_counter()
    priors_dir = Path(args.priors_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.load(open(ROOT / "splits_manifest.json", encoding="utf-8"))

    # Resolve priors (auto-picks 100% theta_non_emb + CSN if extracted, else falls back cleanly)
    pref17, src17 = _resolve_prior(priors_dir, "priors_17d_pile_100pct", FAST_DIR / "priors_17d_pile_human1b_1m")
    pref7, src7 = _resolve_prior(priors_dir, "priors_7d_slimpajama_100pct", FAST_DIR / "priors_7d_slimpajama_f0")
    pref4, src4 = _resolve_prior(priors_dir, "priors_4d_gpt_100pct", FAST_DIR / "priors_4d_local")
    print(f"=== ACL Final CPU Suite (workers={args.workers}, quick={args.quick}) ===")
    print(f"  17D prior: {pref17} ({src17})")
    print(f"  7D  prior: {pref7} ({src7})")
    print(f"  4D  prior: {pref4} ({src4})")

    p17 = load_priors_npz(pref17, alpha_min=ALPHA_MIN, use_raw_alpha=True, conflict_mode="mse")
    p7 = load_priors_npz(pref7, alpha_min=ALPHA_MIN, use_raw_alpha=True, conflict_mode="mse")
    p4 = load_priors_npz(pref4, alpha_min=ALPHA_MIN, use_raw_alpha=True, conflict_mode="mse")
    p17_wf = load_priors_npz(FAST_DIR / "priors_17d_pile_human1b_1m", alpha_min=ALPHA_MIN, use_raw_alpha=True, conflict_mode="saved")
    p7_wf = load_priors_npz(FAST_DIR / "priors_7d_slimpajama_f0", alpha_min=ALPHA_MIN, use_raw_alpha=True, conflict_mode="saved")
    p4_wf = load_priors_npz(FAST_DIR / "priors_4d_local", alpha_min=ALPHA_MIN, use_raw_alpha=True, conflict_mode="saved")

    # Datasets + Expanded Multi-w Targets
    H17_all, L17_all, d17 = load_pile17()
    bm17 = manifest["benchmarks"]["pile_17d_1b25b"]
    H17_tr, L17_tr = H17_all[bm17["train_indices"]], L17_all[bm17["train_indices"]]
    H17_va, L17_va = H17_all[bm17["val_indices"]], L17_all[bm17["val_indices"]]
    W17 = {
        "w_macro": [1.0 / 17.0] * 17,
        "w_PileCC": _w_from_names(d17, {"pile_cc": 1.0}),
        "w_Code": _w_from_names(d17, {"github": 0.5, "stackexchange": 0.5}),
        "w_Academic": _w_from_names(d17, {"arxiv": 0.25, "pubmed_central": 0.25, "pubmed_abstracts": 0.25, "philpapers": 0.25}),
        "w_ProseBooks": _w_from_names(d17, {"gutenberg_pg_19": 0.4, "wikipedia_en": 0.3, "pile_cc": 0.3}),
    }

    H7_122, L7_122, H7_310, L7_310, d7 = load_slimpajama7()
    bm7 = manifest["benchmarks"]["slimpajama_7d"]
    H7_tr, L7_tr = H7_122[bm7["train_indices"]], L7_122[bm7["train_indices"]]
    H7_va, L7_va = H7_122[bm7["val_indices"]], L7_122[bm7["val_indices"]]
    W7 = {
        "w_macro": [1.0 / 7.0] * 7,
        "w_CodeMath": _w_from_names(d7, {"github": 0.45, "stackexchange": 0.35, "arxiv": 0.20}),
        "w_Knowledge": _w_from_names(d7, {"wikipedia": 0.50, "arxiv": 0.25, "book": 0.25}),
        "w_Web": _w_from_names(d7, {"c4": 0.50, "commoncrawl": 0.50}),
        "w_SingleWiki": _w_from_names(d7, {"wikipedia": 1.0}),
        "w_SingleGitHub": _w_from_names(d7, {"github": 1.0}),
    }

    d4 = load_local4d(manifest)
    W4 = {
        "w0_Macro": [0.25, 0.25, 0.25, 0.25],
        "w1_CodeMath": [0.10, 0.45, 0.35, 0.10],
        "w2_Knowledge": [0.50, 0.10, 0.15, 0.25],
        "w3_PG19_Heavy": [0.15, 0.15, 0.10, 0.60],
        "w4_SingleGitHub": [0.0, 1.0, 0.0, 0.0],
        "w5_SingleSE": [0.0, 0.0, 1.0, 0.0],
    }

    n_rand = 3 if args.quick else 20
    sweep_17 = [5, 43] if args.quick else [3, 4, 5, 6, 8, 10, 15, 25, 43]
    sweep_7 = [5, 48] if args.quick else [3, 4, 5, 6, 8, 10, 15, 24, 48]
    sweep_4 = [5, 15] if args.quick else [3, 4, 5, 6, 8, 10, 15]

    MAIN_VARS = ["RegMix", "DML-Exp", "Shukor-Add", "Olmix-LogLin", "BiMix", "DZ_Eq3", "DZ_Official", "MP-SL"]
    ABLATION_VARS = [
        "DZ_Eq3", "DZ_Eq3-Coupled", "MP-SL-NoSG", "MP-SL-SynergyOnly",
        "MP-SL-ConflictOnly", "MP-SL", "MP-SL-CurvWF", "MP-SL-UnifPi", "MP-SL-Anchor-Scale",
    ]
    FULL_VARS = list(dict.fromkeys(MAIN_VARS + ABLATION_VARS))

    def _priors_for(v: str, p_clean: PartialWeightPriors, p_wf: PartialWeightPriors) -> Optional[PartialWeightPriors]:
        if v in ("RegMix", "DML-Exp", "Shukor-Add", "Olmix-LogLin", "BiMix") or v.startswith("DZ"):
            return None
        if v == "MP-SL-CurvWF":
            return p_wf
        if v == "MP-SL-UnifPi":
            return _clone_priors(p_clean, O_mat=np.ones_like(p_clean.O_mat))
        return p_clean

    # Target mixtures to freeze for ACL GPU P0 + P1 runs
    # Note: server already has 7.0B tokens/domain on disk; real7B_2Bwiki uses existing 7B shards + 2B capped Wikipedia (zero re-tokenization!)
    wiki_pools_real7b_2b = [7.0e9] * 7
    wiki_pools_real7b_2b[d7.index("wikipedia")] = 2.0e9
    wiki_pools_2b = [float("inf")] * 7
    wiki_pools_2b[d7.index("wikipedia")] = 2.0e9
    wiki_pools_4b = [float("inf")] * 7
    wiki_pools_4b[d7.index("wikipedia")] = 4.0e9
    solve_plan_7d = {
        "w_macro_310m": {"w": W7["w_macro"], "N": 3.10e8, "D": 20.0e9},
        "w_CodeMath_310m": {"w": W7["w_CodeMath"], "N": 3.10e8, "D": 20.0e9},
        "w_SingleWiki_inf_310m": {"w": W7["w_SingleWiki"], "N": 3.10e8, "D": 20.0e9},
        "w_SingleWiki_real7B_2Bwiki_310m": {"w": W7["w_SingleWiki"], "N": 3.10e8, "D": 20.0e9, "pool_sizes": wiki_pools_real7b_2b},
        "w_SingleWiki_4Bpool_310m": {"w": W7["w_SingleWiki"], "N": 3.10e8, "D": 20.0e9, "pool_sizes": wiki_pools_4b},
        "w_SingleWiki_2Bpool_310m": {"w": W7["w_SingleWiki"], "N": 3.10e8, "D": 20.0e9, "pool_sizes": wiki_pools_2b},
    }
    solve_plan_4d = {
        wk: {"w": W4[wk], "N": float(d4["N_500"][0]), "D": float(d4["D_500"][0])}
        for wk in ["w0_Macro", "w1_CodeMath", "w2_Knowledge", "w3_PG19_Heavy"]
    }

    tasks: List[Dict[str, object]] = []

    # Build 7D SlimPajama tasks
    eval7 = [
        {"name": "in_122m_12", "H": H7_va, "L": L7_va, "N": 1.22e8, "D": 9.998e9},
        {"name": "cross_310m_60", "H": H7_310, "L": L7_310, "N": 3.10e8, "D": 20.0e9},
    ]
    for M in sweep_7:
        subsets = [("full", list(range(48)))] if M == 48 else (
            [("canonical", list(bm7["canonical_fps_m5_local_train_positions"]) if M == 5 else farthest_point_sampling(H7_tr, M))]
            + center_fixed_random_subsets(H7_tr, M, n_rand)
        )
        vlist = list(dict.fromkeys(FULL_VARS + ["DZ_Official_h01"])) if M in (5, 48) else MAIN_VARS
        for lbl, pos in subsets:
            for v in vlist:
                # Only run h_i >= 0.1 official mask on canonical M=5 and full M=48 to save time
                if v == "DZ_Official_h01" and lbl not in ("canonical", "full"):
                    continue
                need_solve = (
                    (lbl == "canonical" and M == 5 and v in ("MP-SL", "DZ_Eq3", "DZ_Official", "BiMix", "RegMix", "Olmix-LogLin"))
                    or (lbl == "full" and M == 48 and v in ("MP-SL", "DZ_Eq3", "DZ_Official", "DML-Exp", "Shukor-Add", "Olmix-LogLin"))
                )
                tasks.append({
                    "benchmark": "7D_SlimPajama", "M": M, "subset_label": lbl, "variant": v,
                    "priors": _priors_for(v, p7, p7_wf),
                    "H_tr": H7_tr[pos], "L_tr": L7_tr[pos], "N_tr": 1.22e8, "D_tr": 9.998e9,
                    "x_min_rel": 0.0, "d0_rel": 1e-5, "eval_sets": eval7, "target_weights": W7,
                    "solve_plan": solve_plan_7d if need_solve else None,
                })

    # Build 4D Local GPT tasks
    eval4 = [
        {"name": "in_120m_10", "H": d4["H_un"], "L": d4["L_un"], "N": d4["N_un"], "D": d4["D_un"]},
        {"name": "cross_500m_37", "H": d4["H_500"], "L": d4["L_500"], "N": d4["N_500"], "D": d4["D_500"]},
    ]
    for M in sweep_4:
        subsets = [("full", list(range(15)))] if M == 15 else (
            [("canonical", d4["canonical_m5"] if M == 5 else farthest_point_sampling(d4["H_tr"], M))]
            + center_fixed_random_subsets(d4["H_tr"], M, n_rand)
        )
        vlist = FULL_VARS if M in (5, 15) else MAIN_VARS
        for lbl, pos in subsets:
            for v in vlist:
                need_solve = (
                    (lbl == "canonical" and M == 5 and v in ("MP-SL", "DZ_Eq3", "DZ_Official"))
                    or (lbl == "full" and M == 15 and v in ("MP-SL", "DZ_Official", "RegMix", "Shukor-Add", "Olmix-LogLin", "DML-Exp", "BiMix"))
                )
                tasks.append({
                    "benchmark": "4D_GPT", "M": M, "subset_label": lbl, "variant": v,
                    "priors": _priors_for(v, p4, p4_wf),
                    "H_tr": d4["H_tr"][pos], "L_tr": d4["L_tr"][pos], "N_tr": d4["N_tr"][pos], "D_tr": d4["D_tr"][pos],
                    "x_min_rel": 0.0, "d0_rel": 1e-5, "eval_sets": eval4, "target_weights": W4,
                    "solve_plan": solve_plan_4d if need_solve else None,
                })

    # Build 17D Pile tasks
    eval17 = [{"name": "val_19", "H": H17_va, "L": L17_va, "N": 1.1e9, "D": 25e9}]
    for M in sweep_17:
        subsets = [("full", list(range(43)))] if M == 43 else (
            [("canonical", list(bm17["canonical_fps_m5_local_train_positions"]) if M == 5 else farthest_point_sampling(H17_tr, M))]
            + center_fixed_random_subsets(H17_tr, M, n_rand)
        )
        vlist = FULL_VARS if M in (5, 43) else MAIN_VARS
        for lbl, pos in subsets:
            for v in vlist:
                tasks.append({
                    "benchmark": "17D_Pile", "M": M, "subset_label": lbl, "variant": v,
                    "priors": _priors_for(v, p17, p17_wf),
                    "H_tr": H17_tr[pos], "L_tr": L17_tr[pos], "N_tr": 1.1e9, "D_tr": 25e9,
                    "x_min_rel": 0.0015, "d0_rel": 1e-5, "eval_sets": eval17, "target_weights": W17,
                    "solve_plan": None,
                })

    print(f"Dispatching {len(tasks)} CPU tasks across {args.workers} workers...", flush=True)
    rows: List[Dict[str, object]] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_task, t) for t in tasks]
        for fut in as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % max(1, len(tasks) // 5) == 0 or done == len(tasks):
                print(f"  Progress: {done}/{len(tasks)} ({time.perf_counter()-t_global:.1f}s)", flush=True)

    # Extract frozen GPU plan for P0 & P1 (including zero-overhead Chameleon ICML'25 weights from Batch 0 JSON!)
    chameleon_plan: Dict[str, object] = {}
    for bm_key, pref in [("17D_Pile", pref17), ("7D_SlimPajama", pref7), ("4D_GPT", pref4)]:
        jpath = Path(f"{pref}.json")
        if jpath.exists():
            meta = json.load(open(jpath, encoding="utf-8"))
            if "chameleon_h_pt" in meta:
                chameleon_plan[bm_key] = {
                    "chameleon_h_pt": meta["chameleon_h_pt"],
                    "chameleon_h_ft": meta["chameleon_h_ft"],
                    "chameleon_krls": meta["chameleon_krls"],
                }

    gpu_plan: Dict[str, object] = {
        "prior_sources": {"17D_Pile": src17, "7D_SlimPajama": src7, "4D_GPT": src4},
        "7D_SlimPajama_domain_order": d7,
        "4D_GPT_domain_order": d4["domains"],
        "chameleon_single_f0": chameleon_plan,
        "mixtures": {},
    }
    for r in rows:
        if r["solved"] is not None:
            key = f"{r['benchmark']}_M{r['M']}_{r['variant']}"
            gpu_plan["mixtures"][key] = {
                "kappa": round(r["kappa"], 4),
                "gamma": round(r["gamma"], 4),
                **r["solved"],
            }

    json.dump(rows, open(out_dir / "acl_cpu_suite_results.json", "w", encoding="utf-8"), indent=2)
    json.dump(gpu_plan, open(out_dir / "final_gpu_plan.json", "w", encoding="utf-8"), indent=2)

    # Write concise human-readable Markdown summary (Full M-sweep + 9-row ablation + Per-w breakdown)
    lines = [
        f"# ACL 2027 Final CPU Suite Report (`quick={args.quick}`, `wall={time.perf_counter()-t_global:.1f}s`)",
        f"- Priors: `17D={src17}`, `7D={src7}`, `4D={src4}`\n",
    ]
    for bm, ev_name, in_ev_name, W_dict, sweep_all, M_abl in [
        ("17D_Pile", "val_19", None, W17, sweep_17, [5, 43]),
        ("7D_SlimPajama", "cross_310m_60", "in_122m_12", W7, sweep_7, [5, 48]),
        ("4D_GPT", "cross_500m_37", "in_120m_10", W4, sweep_4, [5, 15]),
    ]:
        lines.append(f"## {bm} (`{ev_name}`" + (f", in-scale `{in_ev_name}`" if in_ev_name else "") + ")\n")
        # 1. Full M-Sweep (8 Published Methods incl. exact DZ_Official 5K+1 MSE + learnable H)
        lines.append("### M-Sweep Summary (`RegMix` / `DML-Exp` / `Shukor-Add` / `Olmix-LogLin` / `BiMix` / `DZ_Eq3` / `DZ_Official` / `MP-SL`)")
        in_hdr = " In-Scale MRE % |" if in_ev_name else ""
        in_sep = " :---: |" if in_ev_name else ""
        lines.append(f"| M | Method |{in_hdr} Dom MRE % | MAE | Avg Multi-$w$ MRE % | Avg Multi-$w$ $\\rho$ | Bound-Hit % |")
        lines.append(f"| :---: | :--- |{in_sep} :---: | :---: | :---: | :---: | :---: |")
        for M in sweep_all:
            mode = "full" if M in (15, 43, 48) else "rand"
            for v in MAIN_VARS:
                sub = [
                    r for r in rows
                    if r["benchmark"] == bm and r["M"] == M and r["variant"] == v
                    and (r["subset_label"].startswith("rand_") if mode == "rand" else r["subset_label"] == "full")
                ]
                if not sub:
                    continue
                dmre = np.array([r["eval"][ev_name]["domain_mre_pct"] for r in sub])
                mae = np.array([r["eval"][ev_name]["mae_nll"] for r in sub])
                wmre = np.array([np.mean([r["eval"][ev_name]["per_w"][wk]["weighted_mre_pct"] for wk in W_dict]) for r in sub])
                rho = np.array([np.mean([r["eval"][ev_name]["per_w"][wk]["rho"] for wk in W_dict]) for r in sub])
                bh = np.array([r["bound_hit_pct"] for r in sub])
                s_mre = f"{dmre.mean():.2f} ± {dmre.std(ddof=1):.2f}%" if len(sub) > 1 else f"{dmre[0]:.2f}%"
                in_cell = ""
                if in_ev_name:
                    im = np.array([r["eval"][in_ev_name]["domain_mre_pct"] for r in sub])
                    in_cell = f" {im.mean():.2f}% |"
                lines.append(f"| {M} | `{v}` |{in_cell} {s_mre} | {mae.mean():.4f} | {wmre.mean():.2f}% | {rho.mean():+.4f} | {bh.mean():.1f}% |")
        lines.append("")

        # Extra 7D official h_i >= 0.1 fairness diagnostic
        if bm == "7D_SlimPajama":
            lines.append("### DZ Official `5K+1` Fairness Diagnostic (All Obs vs `h_i >= 0.1` Mask, Canonical M=5 & Full M=48)")
            lines.append("| M | Variant | In-Scale 122M MRE % | Cross-Scale 310M MRE % | Avg Multi-$w$ MRE % | Avg Multi-$w$ $\\rho$ |")
            lines.append("| :---: | :--- | :---: | :---: | :---: | :---: |")
            for M, lbl in [(5, "canonical"), (48, "full")]:
                for v in ["DZ_Eq3", "DZ_Official", "DZ_Official_h01", "MP-SL"]:
                    sub = [r for r in rows if r["benchmark"] == bm and r["M"] == M and r["subset_label"] == lbl and r["variant"] == v]
                    if not sub:
                        continue
                    r0 = sub[0]
                    im = r0["eval"]["in_122m_12"]["domain_mre_pct"]
                    cm = r0["eval"]["cross_310m_60"]["domain_mre_pct"]
                    wm = float(np.mean([r0["eval"]["cross_310m_60"]["per_w"][wk]["weighted_mre_pct"] for wk in W_dict]))
                    rh = float(np.mean([r0["eval"]["cross_310m_60"]["per_w"][wk]["rho"] for wk in W_dict]))
                    lines.append(f"| {M} | `{v}` | {im:.2f}% | {cm:.2f}% | {wm:.2f}% | {rh:+.4f} |")
            lines.append("")

        # 2. Per-w Breakdown at M=5 (rand) & Full M
        lines.append("### Per-$w$ Breakdown (`DZ_Eq3` vs `MP-SL`)")
        lines.append("| M | Target $w$ | `DZ_Eq3` W_MRE % | `MP-SL` W_MRE % | `DZ_Eq3` $\\rho$ | `MP-SL` $\\rho$ |")
        lines.append("| :---: | :--- | :---: | :---: | :---: | :---: |")
        for M in M_abl:
            mode = "full" if M in (15, 43, 48) else "rand"
            s_dz = [r for r in rows if r["benchmark"] == bm and r["M"] == M and r["variant"] == "DZ_Eq3" and (r["subset_label"].startswith("rand_") if mode == "rand" else r["subset_label"] == "full")]
            s_mp = [r for r in rows if r["benchmark"] == bm and r["M"] == M and r["variant"] == "MP-SL" and (r["subset_label"].startswith("rand_") if mode == "rand" else r["subset_label"] == "full")]
            if not s_dz or not s_mp:
                continue
            for wk in W_dict:
                dz_m = np.mean([r["eval"][ev_name]["per_w"][wk]["weighted_mre_pct"] for r in s_dz])
                mp_m = np.mean([r["eval"][ev_name]["per_w"][wk]["weighted_mre_pct"] for r in s_mp])
                dz_r = np.mean([r["eval"][ev_name]["per_w"][wk]["rho"] for r in s_dz])
                mp_r = np.mean([r["eval"][ev_name]["per_w"][wk]["rho"] for r in s_mp])
                lines.append(f"| {M} | `{wk}` | {dz_m:.2f}% | **{mp_m:.2f}%** | {dz_r:+.4f} | **{mp_r:+.4f}** |")
        lines.append("")

        # 3. 9-Row Ablation Ladder
        for M in M_abl:
            mode = "full" if M in (15, 43, 48) else "rand"
            lines.append(f"### 9-Row Ablation Ladder — M={M} ({mode})")
            lines.append("| Variant | Dom MRE % | MAE | Avg Multi-$w$ MRE % | Avg Multi-$w$ $\\rho$ | Bound-Hit % | Fit Time (s) |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for v in ABLATION_VARS:
                sub = [
                    r for r in rows
                    if r["benchmark"] == bm and r["M"] == M and r["variant"] == v
                    and (r["subset_label"].startswith("rand_") if mode == "rand" else r["subset_label"] == "full")
                ]
                if not sub:
                    continue
                dmre = np.array([r["eval"][ev_name]["domain_mre_pct"] for r in sub])
                mae = np.array([r["eval"][ev_name]["mae_nll"] for r in sub])
                wmre = np.array([np.mean([r["eval"][ev_name]["per_w"][wk]["weighted_mre_pct"] for wk in W_dict]) for r in sub])
                rho = np.array([np.mean([r["eval"][ev_name]["per_w"][wk]["rho"] for wk in W_dict]) for r in sub])
                bh = np.array([r["bound_hit_pct"] for r in sub])
                ft = np.array([r["cpu_fit_s"] for r in sub])
                s_mre = f"{dmre.mean():.2f} ± {dmre.std(ddof=1):.2f}%" if len(sub) > 1 else f"{dmre[0]:.2f}%"
                lines.append(f"| `{v}` | {s_mre} | {mae.mean():.4f} | {wmre.mean():.2f}% | {rho.mean():+.4f} | {bh.mean():.1f}% | {ft.mean():.2f} |")
            lines.append("")

    # 4. Single-N (c_i, E_i) Identifiability Diagnostic: +1 Uniform Target-Scale Anchor (2-Scale Check)
    lines.append("## Single-$N$ $(c_i, E_i)$ Identifiability Diagnostic (+1 Uniform Target-Scale Anchor)\n")
    lines.append("| Benchmark | Proxy Pool | `DZ_Eq3` (1-Scale) | `MP-SL` (1-Scale) | `DZ_Eq3` (+1 Unif Anchor) | **`MP-SL` (+1 Unif Anchor)** |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    # 4D GPT: 120M -> 500M
    u4 = int(np.argmin(np.sum((d4["H_500"] - 0.25) ** 2, axis=1)))
    m4 = np.arange(len(d4["H_500"])) != u4
    for m_lbl, pos in [("M=5 (canon)", d4["canonical_m5"]), ("M=15 (full)", list(range(15)))]:
        H2 = np.vstack([d4["H_tr"][pos], d4["H_500"][u4 : u4 + 1]])
        L2 = np.vstack([d4["L_tr"][pos], d4["L_500"][u4 : u4 + 1]])
        N2 = np.concatenate([d4["N_tr"][pos], d4["N_500"][u4 : u4 + 1]])
        D2 = np.concatenate([d4["D_tr"][pos], d4["D_500"][u4 : u4 + 1]])
        s_dz1 = UQScalingLawSolver(K=4, alpha_min=ALPHA_MIN, seed=SOLVER_SEED); s_dz1.fit_vanilla_dz(d4["H_tr"][pos], d4["L_tr"][pos], d4["N_tr"][pos], d4["D_tr"][pos], n_basins=5, n_seeds=2)
        s_mp1 = UQScalingLawSolver(priors=p4, alpha_min=ALPHA_MIN, seed=SOLVER_SEED); s_mp1.fit_anchor(d4["H_tr"][pos], d4["L_tr"][pos], d4["N_tr"][pos], d4["D_tr"][pos], True, True, n_restarts=8)
        s_dz2 = UQScalingLawSolver(K=4, alpha_min=ALPHA_MIN, seed=SOLVER_SEED); s_dz2.fit_vanilla_dz(H2, L2, N2, D2, n_basins=5, n_seeds=2)
        s_mp2 = UQScalingLawSolver(priors=p4, alpha_min=ALPHA_MIN, seed=SOLVER_SEED); s_mp2.fit_anchor(H2, L2, N2, D2, True, True, n_restarts=8)
        e_dz1 = compute_exact_metrics(s_dz1.predict_losses(d4["H_500"][m4], d4["N_500"][m4], d4["D_500"][m4]), d4["L_500"][m4], W4)["domain_mre_pct"]
        e_mp1 = compute_exact_metrics(s_mp1.predict_losses(d4["H_500"][m4], d4["N_500"][m4], d4["D_500"][m4]), d4["L_500"][m4], W4)["domain_mre_pct"]
        e_dz2 = compute_exact_metrics(s_dz2.predict_losses(d4["H_500"][m4], d4["N_500"][m4], d4["D_500"][m4]), d4["L_500"][m4], W4)["domain_mre_pct"]
        e_mp2 = compute_exact_metrics(s_mp2.predict_losses(d4["H_500"][m4], d4["N_500"][m4], d4["D_500"][m4]), d4["L_500"][m4], W4)["domain_mre_pct"]
        lines.append(f"| `4D_GPT (500M)` | {m_lbl} | {e_dz1:.2f}% | {e_mp1:.2f}% | {e_dz2:.2f}% | **{e_mp2:.2f}%** |")
    # 7D SlimPajama: 122M -> 310M
    u7 = int(np.argmin(np.sum((H7_310 - 1.0 / 7.0) ** 2, axis=1)))
    m7 = np.arange(len(H7_310)) != u7
    for m_lbl, pos in [("M=5 (canon)", list(bm7["canonical_fps_m5_local_train_positions"])), ("M=48 (full)", list(range(48)))]:
        H2 = np.vstack([H7_tr[pos], H7_310[u7 : u7 + 1]])
        L2 = np.vstack([L7_tr[pos], L7_310[u7 : u7 + 1]])
        N2 = np.concatenate([np.full(len(pos), 1.22e8), np.array([3.10e8])])
        D2 = np.concatenate([np.full(len(pos), 9.998e9), np.array([20.0e9])])
        s_dz1 = UQScalingLawSolver(K=7, alpha_min=ALPHA_MIN, seed=SOLVER_SEED); s_dz1.fit_vanilla_dz(H7_tr[pos], L7_tr[pos], 1.22e8, 9.998e9, n_basins=5, n_seeds=2)
        s_mp1 = UQScalingLawSolver(priors=p7, alpha_min=ALPHA_MIN, seed=SOLVER_SEED); s_mp1.fit_anchor(H7_tr[pos], L7_tr[pos], 1.22e8, 9.998e9, True, True, n_restarts=8)
        s_dz2 = UQScalingLawSolver(K=7, alpha_min=ALPHA_MIN, seed=SOLVER_SEED); s_dz2.fit_vanilla_dz(H2, L2, N2, D2, n_basins=5, n_seeds=2)
        s_mp2 = UQScalingLawSolver(priors=p7, alpha_min=ALPHA_MIN, seed=SOLVER_SEED); s_mp2.fit_anchor(H2, L2, N2, D2, True, True, n_restarts=8)
        e_dz1 = compute_exact_metrics(s_dz1.predict_losses(H7_310[m7], 3.10e8, 20.0e9), L7_310[m7], W7)["domain_mre_pct"]
        e_mp1 = compute_exact_metrics(s_mp1.predict_losses(H7_310[m7], 3.10e8, 20.0e9), L7_310[m7], W7)["domain_mre_pct"]
        e_dz2 = compute_exact_metrics(s_dz2.predict_losses(H7_310[m7], 3.10e8, 20.0e9), L7_310[m7], W7)["domain_mre_pct"]
        e_mp2 = compute_exact_metrics(s_mp2.predict_losses(H7_310[m7], 3.10e8, 20.0e9), L7_310[m7], W7)["domain_mre_pct"]
        lines.append(f"| `7D_SlimPajama (310M)` | {m_lbl} | {e_dz1:.2f}% | {e_mp1:.2f}% | {e_dz2:.2f}% | **{e_mp2:.2f}%** |")
    lines.append("")

    (out_dir / "ACL_FINAL_CPU_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[DONE] Saved {out_dir / 'ACL_FINAL_CPU_REPORT.md'} & {out_dir / 'final_gpu_plan.json'} in {time.perf_counter()-t_global:.1f}s")


if __name__ == "__main__":
    main()
