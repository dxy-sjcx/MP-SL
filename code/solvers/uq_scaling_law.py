"""
Model-Prior Data Mixing Scaling Law Solver (`solvers/uq_scaling_law.py`).

Clean zero-magic-number formulation (`MP-SL`):
  - Exact spectral exponent anchoring: Clauset-Shalizi-Newman (2009) KS-optimal Hill MLE
    (with Theil-Sen upper-half median slope diagnostic) anchoring (b_i, a_i) = (alpha_i - 1, 1 - 1/alpha_i).
  - Exact 100% non-embedding backbone priors (O_mat, C_mat) via dense or 2-pass streaming reduction
    with scale-invariant Tikhonov whitening damping lambda_F = 1e-2 * mean(F_bar).
  - Exact normalized overlap responsibility (no epsilon): pi_{i,k}(h) = (h_k * O_{ik}) / (sum_j h_j * O_{ij}).
  - Parameter-free PSD conflict Gram matrix (no w_i^F): G^(i)_{k,l} = C_{kl} - C_{ki} - C_{il} + 1.
  - Supports:
      * MP-SL / UQ-SL-Anchor (locks (b_i, a_i) to spectral priors; 3K+2 params)
      * DZ_Eq3_Single (Dai & Zheng Eq. 3 baseline: kappa=0, gamma=0, Basin-Hopping + L-BFGS-B + Huber)
      * Legacy UQ-SL_Single (5K+2 LOOCV) & curv_wf conflict mode kept strictly for ablation comparisons.
"""

from __future__ import annotations

import json
import math
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import basinhopping, minimize
from scipy.stats import theilslopes


LAMBDA_GRID = (0.0, 1e-3, 1e-2, 1e-1, 1.0)


# ==============================================================================
# 1. Exact Non-Embedding Fisher, 2-Fold EB Natural Gradients & Spectral Priors
# ==============================================================================

def estimate_alpha_csn_hill(
    eigenvalues: np.ndarray,
    alpha_bounds: Tuple[float, float] = (1.01, 5.00),
) -> Tuple[float, int, float]:
    """
    Clauset-Shalizi-Newman (2009, SIAM Review) KS-optimal exact finite-k Hill MLE
    for rank-ordered covariance eigenvalues lambda_m ~ m^{-alpha} (equivalently
    Pareto tail P(Lambda >= lambda) ~ lambda^{-1/alpha}).

    Zero hand-picked rank window: automatically selects cutoff k* in [max(10, 5% d), 50% d]
    (above the Marchenko-Pastur noise edge) minimizing the Kolmogorov-Smirnov distance.
    Returns: (alpha_hat, k_star, ks_distance).
    """
    ev = np.sort(np.asarray(eigenvalues, dtype=np.float64))[::-1]
    ev = ev[ev > 1e-30]
    d = len(ev)
    if d < 12:
        return float(np.clip(1.50, alpha_bounds[0], alpha_bounds[1])), max(1, d // 2), 1.0

    k_lo = max(10, d // 20)
    k_hi = max(k_lo + 1, d // 2)
    step = max(1, (k_hi - k_lo) // 120)
    log_ev = np.log(ev)
    ranks = np.arange(1, d + 1, dtype=np.float64)
    log_ranks = np.log(ranks)

    best_ks = float("inf")
    best_alpha = 1.50
    best_k = (k_lo + k_hi) // 2

    for k in range(k_lo, k_hi + 1, step):
        if k >= d:
            break
        num = float(np.sum(log_ev[:k] - log_ev[k]))
        den = float(k * math.log(k + 1.0) - np.sum(log_ranks[:k]))
        if den <= 1e-12 or num <= 0.0:
            continue
        alpha_k = num / den
        if alpha_k <= alpha_bounds[0] or alpha_k > alpha_bounds[1]:
            continue
        emp_ccdf = ranks[:k] / float(k)
        mod_ccdf = np.exp(-(log_ev[:k] - log_ev[k]) / alpha_k)
        ks = float(np.max(np.abs(emp_ccdf - mod_ccdf)))
        if ks < best_ks:
            best_ks = ks
            best_alpha = alpha_k
            best_k = k

    if not math.isfinite(best_ks):
        # Fallback if all candidate k fell slightly below 1.01
        k_mid = min(d - 1, max(k_lo, d // 4))
        num = float(np.sum(log_ev[:k_mid] - log_ev[k_mid]))
        den = float(k_mid * math.log(k_mid + 1.0) - np.sum(log_ranks[:k_mid]))
        raw = num / max(den, 1e-12)
        best_alpha = float(np.clip(raw, alpha_bounds[0], alpha_bounds[1]))
        best_k = k_mid
        best_ks = 1.0
    return float(best_alpha), int(best_k), float(best_ks)


def estimate_alpha_theilsen_upper(
    eigenvalues: np.ndarray,
    alpha_bounds: Tuple[float, float] = (1.01, 5.00),
) -> Tuple[float, float]:
    """
    Parameter-free spike-robust diagnostic estimator: Theil-Sen median log-log slope
    over above-median eigenvalues (ranks 1..floor(d/2)). Returns (clipped_alpha, raw_alpha).
    """
    ev = np.sort(np.asarray(eigenvalues, dtype=np.float64))[::-1]
    if len(ev) == 0 or ev[0] <= 0.0:
        return 1.50, 1.50
    ev = ev[ev > max(1e-30, 1e-12 * float(ev[0]))]
    k = len(ev) // 2
    if k < 5:
        return 1.50, 1.50
    lx = np.log(np.arange(1, k + 1, dtype=np.float64))
    ly = np.log(ev[:k])
    raw_alpha = -float(theilslopes(ly, lx).slope)
    return float(np.clip(raw_alpha, alpha_bounds[0], alpha_bounds[1])), float(raw_alpha)


def estimate_power_law_alpha(
    eigenvalues: np.ndarray,
    m_min: int = 10,
    m_max: int = 300,
    alpha_bounds: Tuple[float, float] = (1.05, 3.00),
    weighted: bool = True,
) -> Tuple[float, float]:
    """Legacy weighted log-log eigenspectrum slope over m in [m_min, m_max] (retained for diagnostics)."""
    ev = np.sort(np.asarray(eigenvalues, dtype=np.float64))[::-1]
    ev = ev[ev > 1e-30]
    if len(ev) <= m_min + 2:
        return float(np.clip(1.50, alpha_bounds[0], alpha_bounds[1])), 1.50
    hi = max(min(len(ev), m_max), m_min + 3)
    ranks = np.arange(m_min, hi + 1, dtype=np.float64)
    vals = ev[m_min - 1 : hi]
    x = np.log(ranks)
    y = np.log(vals)
    w = (1.0 / ranks) if weighted else np.ones_like(ranks)
    w = w / np.sum(w)
    x_m = float(np.sum(w * x))
    y_m = float(np.sum(w * y))
    denom = float(np.sum(w * (x - x_m) ** 2))
    if denom < 1e-12:
        return float(np.clip(1.50, alpha_bounds[0], alpha_bounds[1])), 1.50
    raw_alpha = -float(np.sum(w * (x - x_m) * (y - y_m)) / denom)
    clipped = float(np.clip(raw_alpha, alpha_bounds[0], alpha_bounds[1]))
    return clipped, raw_alpha


def build_mse_conflict_from_C(C_mat: np.ndarray) -> np.ndarray:
    """
    Parameter-free PSD conflict Gram tensor from natural-gradient cosine matrix C:
      G^(i)_{k,l} = <d_hat_k - d_hat_i, d_hat_l - d_hat_i> = C_{kl} - C_{ki} - C_{il} + 1.
    Guarantees G^(i) >= 0 (PSD), G^(i)_{i,.} = G^(i)_{.,i} = 0, G^(i)_{kk} = 2(1 - C_{ik}) in [0, 4].
    """
    C = np.asarray(C_mat, dtype=np.float64)
    C = 0.5 * (C + C.T)
    C = np.clip(C, -1.0, 1.0)
    np.fill_diagonal(C, 1.0)
    K = C.shape[0]
    G = np.zeros((K, K, K), dtype=np.float64)
    for i in range(K):
        Gi = C - C[:, [i]] - C[[i], :] + 1.0
        Gi = 0.5 * (Gi + Gi.T)
        Gi[i, :] = 0.0
        Gi[:, i] = 0.0
        ev_min = float(np.min(np.linalg.eigvalsh(Gi)))
        if ev_min < 0.0:
            vals, vecs = np.linalg.eigh(Gi)
            Gi = (vecs * np.maximum(vals, 0.0)) @ vecs.T
            Gi = 0.5 * (Gi + Gi.T)
            Gi[i, :] = 0.0
            Gi[:, i] = 0.0
        G[i] = Gi
    return G


def build_mse_conflict_from_OS(O_mat: np.ndarray, S_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Reconstruct exact cosine matrix C_{kl} = S_{kl} / O_{kl} (valid whenever S_{kl} > 0) and G_MSE."""
    O = np.asarray(O_mat, dtype=np.float64)
    S = np.asarray(S_mat, dtype=np.float64)
    C = np.clip(S / np.maximum(O, 1e-12), -1.0, 1.0)
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, 1.0)
    return C, build_mse_conflict_from_C(C)


@dataclass
class PartialWeightPriors:
    """Structural K-domain priors extracted once from an in-distribution reference model f_0."""
    domain_names: List[str]
    K: int
    O_mat: np.ndarray          # (K, K) True Diagonal GGN Fisher overlap in [0, 1]
    S_mat: np.ndarray          # (K, K) gradient-aligned positive synergy in [0, 1], diag=1
    G_conflict: np.ndarray     # (K, K, K) PSD conflict Gram tensors (default: C_{kl} - C_{ki} - C_{il} + 1)
    eta_clean: np.ndarray      # (K,) fixed ones [1.0, ..., 1.0]
    alpha_prior: np.ndarray    # (K,) spectral power-law decay exponent alpha_i > 1
    eb_shrinkage: np.ndarray   # (K,) 2-fold EB shrinkage factor rho_k^EB in [0, 1]
    pool_sizes: np.ndarray     # (K,) fixed [inf, ..., inf]
    C_mat: Optional[np.ndarray] = None  # (K, K) EB-shrunk Fisher-whitened gradient cosine in [-1, 1]

    def __post_init__(self) -> None:
        K = int(self.K)
        if self.O_mat.shape != (K, K):
            raise ValueError(f"O_mat shape {self.O_mat.shape} != ({K}, {K})")
        if self.S_mat.shape != (K, K):
            raise ValueError(f"S_mat shape {self.S_mat.shape} != ({K}, {K})")
        if self.G_conflict.shape != (K, K, K):
            raise ValueError(f"G_conflict shape {self.G_conflict.shape} != ({K}, {K}, {K})")
        if self.C_mat is None:
            C = np.clip(self.S_mat / np.maximum(self.O_mat, 1e-12), -1.0, 1.0)
            C = 0.5 * (C + C.T)
            np.fill_diagonal(C, 1.0)
            self.C_mat = C


def build_partial_weight_priors(
    fisher_train: Sequence[np.ndarray],
    grad_fold_a: Sequence[np.ndarray],
    grad_fold_b: Sequence[np.ndarray],
    fisher_eval: Optional[Sequence[np.ndarray]] = None,
    eigvals_list: Optional[Sequence[np.ndarray]] = None,
    alpha_prior_override: Optional[Sequence[float]] = None,
    domain_names: Optional[List[str]] = None,
    rel_damping: float = 1e-2,
    conflict_mode: str = "mse",
) -> PartialWeightPriors:
    """
    Build (K, K) O_mat, C_mat, S_mat, PSD (K, K, K) G_conflict, and alpha_prior from dense arrays.
      - Uses scale-invariant Tikhonov whitening damping: lambda_F = rel_damping * mean(F_bar).
      - `conflict_mode="mse"` (default): parameter-free G^(i)_{k,l} = C_{kl} - C_{ki} - C_{il} + 1 (no w_i^F).
      - `conflict_mode="curv_wf"`: legacy domain-specific w_i^F weighting (retained for ablations).
    """
    K = len(fisher_train)
    if domain_names is None:
        domain_names = [f"D{k+1}" for k in range(K)]
    if fisher_eval is None:
        fisher_eval = fisher_train

    F_tr = np.vstack([np.maximum(np.asarray(f, dtype=np.float64).ravel(), 0.0) for f in fisher_train])
    F_ev = np.vstack([np.maximum(np.asarray(f, dtype=np.float64).ravel(), 0.0) for f in fisher_eval])
    ga = np.vstack([np.asarray(g, dtype=np.float64).ravel() for g in grad_fold_a])
    gb = np.vstack([np.asarray(g, dtype=np.float64).ravel() for g in grad_fold_b])

    # 1. Cross-layer Fisher overlap O_ik in [0, 1]
    O_mat = np.zeros((K, K), dtype=np.float64)
    n_ev = np.linalg.norm(F_ev, axis=1) + 1e-12
    n_tr = np.linalg.norm(F_tr, axis=1) + 1e-12
    for i in range(K):
        for k in range(K):
            O_mat[i, k] = float(np.dot(F_ev[i], F_tr[k]) / (n_ev[i] * n_tr[k]))
        O_mat[i, i] = max(O_mat[i, i], 1e-6)

    # 2. Scale-invariant Fisher whitening & 2-Fold EB-Shrunk Natural Gradients
    F_mean = np.mean(F_tr, axis=0)
    eff_lam = max(float(rel_damping) * float(np.mean(F_mean)), 1e-15)
    inv_sqrt_F = 1.0 / np.sqrt(F_mean + eff_lam)

    delta_a = -ga * inv_sqrt_F[None, :]
    delta_b = -gb * inv_sqrt_F[None, :]
    delta_full = 0.5 * (delta_a + delta_b)
    delta_glob = np.mean(delta_full, axis=0)

    eb_shrinkage = np.zeros(K, dtype=np.float64)
    delta_eb = np.zeros_like(delta_full)
    for k in range(K):
        da = delta_a[k] - delta_glob
        db = delta_b[k] - delta_glob
        df = delta_full[k] - delta_glob
        rho_k = float(np.clip(float(np.dot(da, db)) / (float(np.dot(df, df)) + 1e-12), 0.0, 1.0))
        eb_shrinkage[k] = rho_k
        delta_eb[k] = delta_glob + rho_k * df

    # 3. Natural-gradient cosine C_kl in [-1, 1] & positive synergy S_ik = O_ik * max(0, C_ik)
    d_norms = np.linalg.norm(delta_eb, axis=1) + 1e-12
    C_mat = (delta_eb @ delta_eb.T) / np.outer(d_norms, d_norms)
    C_mat = 0.5 * (C_mat + C_mat.T)
    C_mat = np.clip(C_mat, -1.0, 1.0)
    np.fill_diagonal(C_mat, 1.0)

    S_mat = O_mat * np.maximum(0.0, C_mat)
    np.fill_diagonal(S_mat, 1.0)

    # 4. PSD conflict Gram matrices G^(i)
    if conflict_mode == "mse":
        G_conflict = build_mse_conflict_from_C(C_mat)
    elif conflict_mode == "curv_wf":
        G_conflict = np.zeros((K, K, K), dtype=np.float64)
        for i in range(K):
            w_i = np.sqrt(F_ev[i] / max(float(np.mean(F_ev[i])), 1e-15))
            ref_norm = float(np.linalg.norm(w_i * delta_eb[i])) + 1e-12
            U = np.zeros((K, F_tr.shape[1]), dtype=np.float64)
            for k in range(K):
                U[k] = (w_i * (delta_eb[k] - delta_eb[i])) / ref_norm
            Gi = U @ U.T
            Gi = 0.5 * (Gi + Gi.T)
            Gi[i, :] = 0.0
            Gi[:, i] = 0.0
            G_conflict[i] = Gi
    else:
        raise ValueError(f"Unknown conflict_mode: {conflict_mode}")

    # 5. Spectral power-law prior alpha_i (CSN 2009 KS-optimal exact Hill MLE by default)
    eta = np.ones(K, dtype=np.float64)
    pools = np.full(K, np.inf, dtype=np.float64)
    if alpha_prior_override is not None:
        alpha_prior = np.clip(np.asarray(alpha_prior_override, dtype=np.float64), 1.01, 5.00)
    elif eigvals_list is not None:
        alpha_prior = np.array([estimate_alpha_csn_hill(ev)[0] for ev in eigvals_list], dtype=np.float64)
    else:
        alpha_prior = np.array([estimate_alpha_csn_hill(F_tr[k])[0] for k in range(K)], dtype=np.float64)

    return PartialWeightPriors(
        domain_names=domain_names,
        K=K,
        O_mat=O_mat,
        S_mat=S_mat,
        G_conflict=G_conflict,
        eta_clean=eta,
        alpha_prior=alpha_prior,
        eb_shrinkage=eb_shrinkage,
        pool_sizes=pools,
        C_mat=C_mat,
    )


def reduce_streaming_priors(
    fisher_arrays: Sequence[np.ndarray],
    grad_a_arrays: Sequence[np.ndarray],
    grad_b_arrays: Sequence[np.ndarray],
    alpha_prior: Sequence[float],
    domain_names: List[str],
    rel_damping: float = 1e-2,
    chunk_size: int = 4_000_000,
) -> PartialWeightPriors:
    """
    Exact 2-pass chunk-streaming reducer for 100% theta_non_emb (handles P up to 1B+ in < 2 GB RAM).
    Accepts any sequence of 1D arrays or numpy.memmap arrays of identical length P.
    Produces mathematically identical (O_mat, C_mat, S_mat, G_conflict, eb_shrinkage) to dense
    `build_partial_weight_priors(..., conflict_mode="mse")` to machine precision (~1e-13).
    """
    K = len(fisher_arrays)
    P = int(fisher_arrays[0].shape[0])
    if P == 0:
        raise ValueError("Empty parameter arrays in reduce_streaming_priors")

    # Compute exact global mean(F_bar) in one tiny streaming pass (or from per-domain sums)
    f_bar_sum = 0.0
    for k in range(K):
        for s in range(0, P, chunk_size):
            e = min(P, s + chunk_size)
            f_bar_sum += float(np.sum(np.maximum(np.asarray(fisher_arrays[k][s:e], dtype=np.float64), 0.0)))
    mean_f_bar = f_bar_sum / float(K * P)
    eff_lam = max(float(rel_damping) * mean_f_bar, 1e-15)

    # Pass 1: Exact Fisher Gram M_F (for O_mat) and exact 2-fold EB numerator/denominator
    M_F = np.zeros((K, K), dtype=np.float64)
    eb_num = np.zeros(K, dtype=np.float64)
    eb_den = np.zeros(K, dtype=np.float64)

    for s in range(0, P, chunk_size):
        e = min(P, s + chunk_size)
        F_c = np.vstack([np.maximum(np.asarray(fisher_arrays[k][s:e], dtype=np.float64), 0.0) for k in range(K)])
        ga_c = np.vstack([np.asarray(grad_a_arrays[k][s:e], dtype=np.float64) for k in range(K)])
        gb_c = np.vstack([np.asarray(grad_b_arrays[k][s:e], dtype=np.float64) for k in range(K)])

        M_F += F_c @ F_c.T

        inv_sqrt_F = 1.0 / np.sqrt(np.mean(F_c, axis=0) + eff_lam)
        da_c = -ga_c * inv_sqrt_F[None, :]
        db_c = -gb_c * inv_sqrt_F[None, :]
        df_c = 0.5 * (da_c + db_c)
        dg_c = np.mean(df_c, axis=0, keepdims=True)

        diff_a = da_c - dg_c
        diff_b = db_c - dg_c
        diff_f = df_c - dg_c
        eb_num += np.sum(diff_a * diff_b, axis=1)
        eb_den += np.sum(diff_f * diff_f, axis=1)

    f_norms = np.sqrt(np.maximum(np.diag(M_F), 0.0)) + 1e-12
    O_mat = M_F / np.outer(f_norms, f_norms)
    O_mat = 0.5 * (O_mat + O_mat.T)
    O_mat = np.clip(O_mat, 0.0, 1.0)
    np.fill_diagonal(O_mat, 1.0)

    eb_shrinkage = np.clip(eb_num / (eb_den + 1e-12), 0.0, 1.0)

    # Pass 2: Exact Gram M_delta of EB-shrunk whitened directions (for C_mat, S_mat, G_conflict)
    M_delta = np.zeros((K, K), dtype=np.float64)
    for s in range(0, P, chunk_size):
        e = min(P, s + chunk_size)
        F_c = np.vstack([np.maximum(np.asarray(fisher_arrays[k][s:e], dtype=np.float64), 0.0) for k in range(K)])
        ga_c = np.vstack([np.asarray(grad_a_arrays[k][s:e], dtype=np.float64) for k in range(K)])
        gb_c = np.vstack([np.asarray(grad_b_arrays[k][s:e], dtype=np.float64) for k in range(K)])

        inv_sqrt_F = 1.0 / np.sqrt(np.mean(F_c, axis=0) + eff_lam)
        df_c = -0.5 * (ga_c + gb_c) * inv_sqrt_F[None, :]
        dg_c = np.mean(df_c, axis=0, keepdims=True)
        delta_eb_c = dg_c + eb_shrinkage[:, None] * (df_c - dg_c)
        M_delta += delta_eb_c @ delta_eb_c.T

    d_norms = np.sqrt(np.maximum(np.diag(M_delta), 0.0)) + 1e-12
    C_mat = M_delta / np.outer(d_norms, d_norms)
    C_mat = 0.5 * (C_mat + C_mat.T)
    C_mat = np.clip(C_mat, -1.0, 1.0)
    np.fill_diagonal(C_mat, 1.0)

    S_mat = O_mat * np.maximum(0.0, C_mat)
    np.fill_diagonal(S_mat, 1.0)
    G_conflict = build_mse_conflict_from_C(C_mat)

    return PartialWeightPriors(
        domain_names=list(domain_names),
        K=K,
        O_mat=O_mat,
        S_mat=S_mat,
        G_conflict=G_conflict,
        eta_clean=np.ones(K, dtype=np.float64),
        alpha_prior=np.clip(np.asarray(alpha_prior, dtype=np.float64), 1.01, 5.00),
        eb_shrinkage=eb_shrinkage,
        pool_sizes=np.full(K, np.inf, dtype=np.float64),
        C_mat=C_mat,
    )


def load_priors_npz(
    out_prefix: Union[str, Path],
    alpha_min: float = 1.05,
    use_raw_alpha: bool = False,
    conflict_mode: str = "mse",
) -> PartialWeightPriors:
    """Pure-NumPy loader for saved `.npz`/`.json` priors (no torch import).

    - `conflict_mode="mse"` (default): uses exact parameter-free G^(i)_{k,l} = C_{kl} - C_{ki} - C_{il} + 1
      (reads saved `C_mat` when present, or reconstructs exact `C_mat = S_mat / O_mat` from legacy files).
    - `conflict_mode="saved"`: loads raw `G_conflict` directly from `.npz` (for legacy `curv_wf` ablations).
    - `use_raw_alpha=True`: loads unclipped `alpha_raw_pooled` from `{out_prefix}.json` (if present)
      and clips only to `[alpha_min, 5.00]`.
    """
    prefix = Path(out_prefix)
    z = np.load(f"{prefix}.npz", allow_pickle=True)
    names = [str(x) for x in z["domain_names"].tolist()]
    K = len(names)
    O_mat = np.asarray(z["O_mat"], dtype=np.float64)
    S_mat = np.asarray(z["S_mat"], dtype=np.float64)
    if "C_mat" in z.files:
        C_mat = np.asarray(z["C_mat"], dtype=np.float64)
    else:
        C_mat, _ = build_mse_conflict_from_OS(O_mat, S_mat)

    if conflict_mode == "mse":
        G = build_mse_conflict_from_C(C_mat)
    elif conflict_mode == "saved":
        G = np.asarray(z["G_conflict"], dtype=np.float64)
    else:
        raise ValueError(f"Unknown conflict_mode: {conflict_mode}")

    if G.shape != (K, K, K):
        raise ValueError(f"Expected G_conflict shape ({K}, {K}, {K}) in {prefix}.npz, got {G.shape}")
    alpha = np.asarray(z["alpha_prior"], dtype=np.float64)
    if use_raw_alpha:
        json_path = Path(f"{prefix}.json")
        if json_path.exists():
            meta = json.load(open(json_path, "r", encoding="utf-8"))
            if "alpha_csn_hill" in meta and len(meta["alpha_csn_hill"]) == K:
                alpha = np.clip(np.asarray(meta["alpha_csn_hill"], dtype=np.float64), float(alpha_min), 5.00)
            elif "alpha_raw_pooled" in meta and len(meta["alpha_raw_pooled"]) == K:
                alpha = np.clip(np.asarray(meta["alpha_raw_pooled"], dtype=np.float64), float(alpha_min), 5.00)
    return PartialWeightPriors(
        domain_names=names,
        K=K,
        O_mat=O_mat,
        S_mat=S_mat,
        G_conflict=G,
        eta_clean=np.ones(K, dtype=np.float64),
        alpha_prior=alpha,
        eb_shrinkage=np.asarray(z["eb_shrinkage"], dtype=np.float64),
        pool_sizes=np.full(K, np.inf, dtype=np.float64),
        C_mat=C_mat,
    )


# ==============================================================================
# 2. Vectorized Inner Capacity Allocation Solver (KKT with optional lower floor)
# ==============================================================================

def solve_inner_capacity(
    h: np.ndarray,
    c: np.ndarray,
    b: np.ndarray,
    N_cap: float,
    x_min_rel: float = 0.0,
    n_newton: int = 35,
) -> Tuple[np.ndarray, float]:
    """
    Exact KKT solver for min_x sum_i h_i c_i x_i^{-b_i} s.t. sum_i x_i = N_cap, x_i >= x_min.
    When x_min_rel == 0.0 (dense mixtures), solves unconstrained log-space Newton directly.
    When x_min_rel > 0.0 (sparse mixtures with h_i = 0), solves x_i(lam) = max(x_min, (h_i b_i c_i / lam)^{1/(b_i+1)})
    with x_min = x_min_rel * N_cap via safeguarded Newton/bisection in log-lambda space.
    """
    h_arr = np.asarray(h, dtype=np.float64)
    K = len(h_arr)
    N_val = max(float(N_cap), 1e-12)
    inv_p = 1.0 / (b + 1.0)

    if x_min_rel <= 0.0:
        h_safe = np.maximum(h_arr, 1e-12)
        log_num = np.log(np.maximum(h_safe * b * c, 1e-300))
        log_N = np.log(N_val)
        log_lam = float(np.mean(log_num - (b + 1.0) * np.log(N_val / K)))
        for _ in range(n_newton):
            log_x = (log_num - log_lam) * inv_p
            m = float(np.max(log_x))
            ex = np.exp(log_x - m)
            sum_ex = float(np.sum(ex))
            err = (m + np.log(sum_ex)) - log_N
            if abs(err) < 1e-13:
                break
            d_log_S = -float(np.dot(ex / sum_ex, inv_p))
            log_lam = log_lam - np.clip(err / d_log_S, -10.0, 10.0)
        x_star = np.exp((log_num - log_lam) * inv_p)
        return x_star, float(np.exp(log_lam))

    x_min = x_min_rel * N_val
    if K * x_min >= N_val:
        return np.full(K, N_val / K, dtype=np.float64), 1.0

    pos = h_arr > 0.0
    if not np.any(pos):
        return np.full(K, N_val / K, dtype=np.float64), 1.0

    log_x_min = np.log(x_min)
    log_num = np.full(K, -1e30, dtype=np.float64)
    log_num[pos] = np.log(np.maximum(h_arr[pos] * b[pos] * c[pos], 1e-300))

    # Exact bracket in log-lambda: at hi all x_i = x_min (sum = K*x_min < N_val); at lo sum > N_val.
    hi = float(np.max(log_num[pos] - (b[pos] + 1.0) * log_x_min)) + 1.0
    lo = float(np.min(log_num[pos] - (b[pos] + 1.0) * np.log(N_val))) - 2.0
    for _ in range(20):
        x_lo = np.where(pos, np.maximum(np.exp(np.clip((log_num - lo) * inv_p, -60.0, 60.0)), x_min), x_min)
        if float(np.sum(x_lo)) > N_val:
            break
        lo -= 10.0

    for _ in range(70):
        mid = 0.5 * (lo + hi)
        x_mid = np.where(pos, np.maximum(np.exp(np.clip((log_num - mid) * inv_p, -60.0, 60.0)), x_min), x_min)
        s = float(np.sum(x_mid))
        if abs(s - N_val) <= 1e-13 * N_val:
            lo = hi = mid
            break
        if s > N_val:
            lo = mid
        else:
            hi = mid

    log_lam = 0.5 * (lo + hi)
    x_star = np.where(pos, np.maximum(np.exp(np.clip((log_num - log_lam) * inv_p, -60.0, 60.0)), x_min), x_min)
    return x_star, float(np.exp(np.clip(log_lam, -600.0, 600.0)))


def solve_inner_capacity_batch(
    H: np.ndarray,
    c: np.ndarray,
    b: np.ndarray,
    N_caps: np.ndarray,
    x_min_rel: float = 0.0,
    n_newton: int = 35,
) -> np.ndarray:
    """Vectorized exact KKT solver over (M, K) mixtures and (M,) capacities."""
    M, K = H.shape
    N_safe = np.maximum(N_caps, 1e-12)[:, None]  # (M, 1)
    inv_p = (1.0 / (b + 1.0))[None, :]           # (1, K)

    if x_min_rel <= 0.0:
        H_safe = np.maximum(H, 1e-12)
        log_num = np.log(np.maximum(H_safe * (b * c)[None, :], 1e-300))
        log_N = np.log(N_safe)
        log_lam = np.mean(log_num - (b + 1.0)[None, :] * np.log(N_safe / K), axis=1, keepdims=True)
        for _ in range(n_newton):
            log_x = (log_num - log_lam) * inv_p
            m = np.max(log_x, axis=1, keepdims=True)
            ex = np.exp(log_x - m)
            sum_ex = np.sum(ex, axis=1, keepdims=True)
            err = (m + np.log(sum_ex)) - log_N
            if float(np.max(np.abs(err))) < 1e-13:
                break
            d_log_S = -np.sum((ex / sum_ex) * inv_p, axis=1, keepdims=True)
            log_lam = log_lam - np.clip(err / d_log_S, -10.0, 10.0)
        return np.exp((log_num - log_lam) * inv_p)

    x_min = x_min_rel * N_safe  # (M, 1)
    pos = H > 0.0
    bc = np.maximum(b * c, 1e-300)[None, :]
    log_num = np.where(pos, np.log(np.maximum(H, 1e-300) * bc), -1e30)
    log_x_min = np.log(x_min)

    # Bracket per row in log-lambda
    crit_hi = np.where(pos, log_num - (b + 1.0)[None, :] * log_x_min, -1e30)
    hi = np.max(crit_hi, axis=1, keepdims=True) + 1.0
    crit_lo = np.where(pos, log_num - (b + 1.0)[None, :] * np.log(N_safe), 1e30)
    lo = np.min(crit_lo, axis=1, keepdims=True) - 2.0

    for _ in range(15):
        x_lo = np.where(pos, np.maximum(np.exp(np.clip((log_num - lo) * inv_p, -60.0, 60.0)), x_min), x_min)
        need_lower = np.sum(x_lo, axis=1, keepdims=True) <= N_safe
        if not np.any(need_lower):
            break
        lo = np.where(need_lower, lo - 10.0, lo)

    for _ in range(65):
        mid = 0.5 * (lo + hi)
        x_mid = np.where(pos, np.maximum(np.exp(np.clip((log_num - mid) * inv_p, -60.0, 60.0)), x_min), x_min)
        s = np.sum(x_mid, axis=1, keepdims=True)
        too_high = s > N_safe
        lo = np.where(too_high, mid, lo)
        hi = np.where(~too_high, mid, hi)

    log_lam = 0.5 * (lo + hi)
    return np.where(pos, np.maximum(np.exp(np.clip((log_num - log_lam) * inv_p, -60.0, 60.0)), x_min), x_min)


# ==============================================================================
# 3. Clean UQ-Informed Multi-Domain Scaling Law Solver
# ==============================================================================

@dataclass
class ScalingLawParams:
    c: np.ndarray          # (K,) capacity scale
    b: np.ndarray          # (K,) capacity exponent (prior: alpha_i - 1)
    A: np.ndarray          # (K,) data/epistemic scale
    a: np.ndarray          # (K,) data/epistemic exponent (prior: 1 - 1/alpha_i)
    E: np.ndarray          # (K,) intrinsic aleatoric floor
    kappa: float           # scalar cross-domain synergy transfer efficiency in [0, 1]
    gamma: float           # scalar cross-layer gradient conflict scale >= 0
    N_ref: float           # normalization scale for N
    D_ref: float           # normalization scale for D


class UQScalingLawSolver:
    """
    Unified clean UQ-SL & Dai-Zheng Eq. (3) solver:
      - `fit_few_proxy(...)` : MAP Spectral-Regularized UQ-SL (5K+2 params, LOOCV lambda_spec)
      - `fit_anchor(...)`    : Strictly overdetermined UQ-SL-Anchor (locks b_i, a_i to spectral priors; 3K+2 params)
      - `fit_vanilla_dz(...)`: Dai & Zheng (2026) Eq. (3) baseline (Basin-Hopping + L-BFGS-B + Huber, 5K params)
    """

    CONFLICT_EPS = 0.0

    def __init__(
        self,
        priors: Optional[PartialWeightPriors] = None,
        K: Optional[int] = None,
        transfer_base: str = "S",
        d0_rel: float = 1e-5,
        x_min_rel: float = 0.0,
        alpha_min: float = 1.05,
        conflict_coupling: str = "capacity",
        seed: int = 42,
    ):
        self.priors = priors
        self.K = priors.K if priors is not None else int(K)
        self.transfer_base = transfer_base
        self.d0_rel = float(d0_rel)
        self.x_min_rel = float(x_min_rel)
        self.alpha_min = float(alpha_min)
        if conflict_coupling not in ("capacity", "additive"):
            raise ValueError(f"Unknown conflict_coupling: {conflict_coupling}")
        self.conflict_coupling = conflict_coupling
        self.seed = int(seed)
        self.params_: Optional[ScalingLawParams] = None
        self.fit_time_s_: float = 0.0
        self.scale_factors_: Tuple[float, float] = (1.0, 1.0)

        if priors is None:
            self.O_mat_ = np.eye(self.K, dtype=np.float64)
            self.S_mat_ = np.eye(self.K, dtype=np.float64)
            self.G_conf_ = np.zeros((self.K, self.K, self.K), dtype=np.float64)
            self.alpha_prior_ = np.full(self.K, 1.5, dtype=np.float64)
        else:
            self.O_mat_ = np.asarray(priors.O_mat, dtype=np.float64).copy()
            self.S_mat_ = np.asarray(priors.S_mat, dtype=np.float64).copy()
            self.G_conf_ = np.asarray(priors.G_conflict, dtype=np.float64).copy()
            self.alpha_prior_ = np.asarray(priors.alpha_prior, dtype=np.float64).copy()

        self.T_base_ = self.O_mat_.copy() if transfer_base == "O" else self.S_mat_.copy()
        self.eta_ = np.ones(self.K, dtype=np.float64)
        self.pool_sizes_ = np.full(self.K, np.inf, dtype=np.float64)

    def _transfer_matrix(self, kappa: float) -> np.ndarray:
        T = float(kappa) * self.T_base_
        np.fill_diagonal(T, 1.0)
        return T

    def _spectral_exponents(self) -> Tuple[np.ndarray, np.ndarray]:
        b_min = max(self.alpha_min - 1.0, 1e-3)
        a_min = min(0.16, max(1.0 - 1.0 / self.alpha_min, 1e-3))
        b_prior = np.clip(self.alpha_prior_ - 1.0, b_min, 2.00)
        a_prior = np.clip(1.0 - 1.0 / self.alpha_prior_, a_min, 0.67)
        return b_prior, a_prior

    def _unpack_theta(
        self,
        theta: np.ndarray,
        fit_kappa: bool,
        fit_gamma: bool,
        N_ref: float,
        D_ref: float,
    ) -> ScalingLawParams:
        K = self.K
        c = np.exp(np.clip(theta[0:K], -10.0, 10.0))
        b = 0.05 + 1.95 / (1.0 + np.exp(-np.clip(theta[K : 2 * K], -10.0, 10.0)))
        A = np.exp(np.clip(theta[2 * K : 3 * K], -10.0, 10.0))
        a = 0.05 + 0.85 / (1.0 + np.exp(-np.clip(theta[3 * K : 4 * K], -10.0, 10.0)))
        E = np.exp(np.clip(theta[4 * K : 5 * K], -12.0, 6.0))
        idx = 5 * K
        if fit_kappa:
            kappa = float(1.0 / (1.0 + np.exp(-np.clip(theta[idx], -10.0, 10.0))))
            idx += 1
        else:
            kappa = 0.0
        if fit_gamma:
            gamma = float(np.exp(np.clip(theta[idx], -12.0, 3.0)))
            idx += 1
        else:
            gamma = 0.0
        return ScalingLawParams(c=c, b=b, A=A, a=a, E=E, kappa=kappa, gamma=gamma, N_ref=N_ref, D_ref=D_ref)

    def _unpack_anchor_theta(
        self,
        theta: np.ndarray,
        b_fixed: np.ndarray,
        a_fixed: np.ndarray,
        fit_kappa: bool,
        fit_gamma: bool,
        N_ref: float,
        D_ref: float,
    ) -> ScalingLawParams:
        K = self.K
        c = np.exp(np.clip(theta[0:K], -10.0, 10.0))
        A = np.exp(np.clip(theta[K : 2 * K], -10.0, 10.0))
        E = np.exp(np.clip(theta[2 * K : 3 * K], -12.0, 6.0))
        idx = 3 * K
        if fit_kappa:
            kappa = float(1.0 / (1.0 + np.exp(-np.clip(theta[idx], -10.0, 10.0))))
            idx += 1
        else:
            kappa = 0.0
        if fit_gamma:
            gamma = float(np.exp(np.clip(theta[idx], -12.0, 3.0)))
            idx += 1
        else:
            gamma = 0.0
        return ScalingLawParams(
            c=c, b=b_fixed.copy(), A=A, a=a_fixed.copy(), E=E,
            kappa=kappa, gamma=gamma, N_ref=N_ref, D_ref=D_ref,
        )

    def _normalize_H(self, H_mat: np.ndarray) -> np.ndarray:
        H = np.atleast_2d(np.asarray(H_mat, dtype=np.float64))
        if self.x_min_rel > 0.0:
            H = np.maximum(H, 0.0)
        else:
            H = np.maximum(H, 1e-8)
        row_sums = np.sum(H, axis=1, keepdims=True)
        return H / np.maximum(row_sums, 1e-12)

    def predict_components(
        self,
        H_mat: np.ndarray,
        N_vals: Union[float, np.ndarray],
        D_vals: Union[float, np.ndarray],
        params: Optional[ScalingLawParams] = None,
    ) -> Dict[str, np.ndarray]:
        p = self.params_ if params is None else params
        assert p is not None, "Fit parameters first."
        H = self._normalize_H(H_mat)
        M = len(H)
        Ns = np.full(M, float(N_vals)) if np.ndim(N_vals) == 0 else np.asarray(N_vals, dtype=np.float64)
        Ds = np.full(M, float(D_vals)) if np.ndim(D_vals) == 0 else np.asarray(D_vals, dtype=np.float64)
        N_hats = np.maximum(Ns / p.N_ref, 1e-8)
        D_hats = np.maximum(Ds / p.D_ref, 1e-8)

        x_star = solve_inner_capacity_batch(H, p.c, p.b, N_hats, x_min_rel=self.x_min_rel)
        L_cap = p.c[None, :] * (x_star ** (-p.b[None, :]))

        T = self._transfer_matrix(p.kappa)
        D_eff = D_hats[:, None] * (H @ T.T) + self.d0_rel
        L_data = p.A[None, :] * (D_eff ** (-p.a[None, :]))

        L_conf = np.zeros((M, self.K), dtype=np.float64)
        if p.gamma > 0.0:
            for i in range(self.K):
                num_k = H * self.O_mat_[i][None, :]
                dc = np.maximum(np.sum(num_k, axis=1, keepdims=True) + self.CONFLICT_EPS, 1e-15)
                pi = num_k / dc
                g_pi = pi @ self.G_conf_[i]
                q_i = np.sum(pi * g_pi, axis=1)
                if self.conflict_coupling == "capacity":
                    L_conf[:, i] = L_cap[:, i] * (((1.0 + p.gamma * q_i) ** p.b[i]) - 1.0)
                else:
                    L_conf[:, i] = p.gamma * q_i

        L_floor = np.broadcast_to(p.E[None, :], (M, self.K)).copy()
        return {
            "L_total": L_cap + L_data + L_conf + L_floor,
            "L_cap": L_cap,
            "L_data": L_data,
            "L_conf": L_conf,
            "L_floor": L_floor,
        }

    def predict_losses(
        self,
        H_mat: np.ndarray,
        N_vals: Union[float, np.ndarray],
        D_vals: Union[float, np.ndarray],
        params: Optional[ScalingLawParams] = None,
    ) -> np.ndarray:
        return self.predict_components(H_mat, N_vals, D_vals, params=params)["L_total"]

    def _precompute_fit_cache(
        self, H_obs: np.ndarray, N_obs: np.ndarray, D_obs: np.ndarray, N_ref: float, D_ref: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        H_norm = self._normalize_H(H_obs)
        N_hats = np.maximum(N_obs / N_ref, 1e-8)
        D_hats = np.maximum(D_obs / D_ref, 1e-8)
        T_off = self.T_base_.copy()
        np.fill_diagonal(T_off, 0.0)
        U_transfer = D_hats[:, None] * (H_norm @ T_off.T)
        M = len(H_norm)
        C_conf = np.zeros((M, self.K), dtype=np.float64)
        for i in range(self.K):
            num_k = H_norm * self.O_mat_[i][None, :]
            dc = np.maximum(np.sum(num_k, axis=1, keepdims=True) + self.CONFLICT_EPS, 1e-15)
            pi = num_k / dc
            C_conf[:, i] = np.sum(pi * (pi @ self.G_conf_[i]), axis=1)
        return H_norm, N_hats, D_hats, U_transfer, C_conf

    def _huber_loss_and_param_grads(
        self,
        H_norm: np.ndarray,
        L: np.ndarray,
        N_hats: np.ndarray,
        D_hats: np.ndarray,
        U_transfer: np.ndarray,
        C_conf: np.ndarray,
        p: ScalingLawParams,
    ) -> Tuple[float, Dict[str, Union[np.ndarray, float]]]:
        M, K = H_norm.shape
        x_star = solve_inner_capacity_batch(H_norm, p.c, p.b, N_hats, x_min_rel=self.x_min_rel)
        x_pow = x_star ** (-p.b[None, :])
        L_cap = p.c[None, :] * x_pow

        D_eff = D_hats[:, None] * H_norm + p.kappa * U_transfer + self.d0_rel
        D_pow = D_eff ** (-p.a[None, :])
        L_data = p.A[None, :] * D_pow

        if self.conflict_coupling == "capacity":
            denom_q = 1.0 + p.gamma * C_conf
            mult = denom_q ** p.b[None, :]
            L_cap_eff = L_cap * mult
            L_pred = L_cap_eff + L_data + p.E[None, :]
        else:
            denom_q = np.ones_like(L_cap)
            mult = np.ones_like(L_cap)
            L_cap_eff = L_cap
            L_pred = L_cap + L_data + p.gamma * C_conf + p.E[None, :]
        diff = L_pred - L
        abs_d = np.abs(diff)
        huber = np.where(abs_d <= 1.0, 0.5 * diff ** 2, abs_d - 0.5)
        data_loss = float(np.mean(huber))
        G = np.where(abs_d <= 1.0, diff, np.sign(diff)) / float(M * K)

        log_x = np.log(x_star)
        grad_c_dir = np.sum(G * mult * x_pow, axis=0)
        if self.conflict_coupling == "capacity":
            grad_b_dir = np.sum(G * L_cap_eff * (np.log(denom_q) - log_x), axis=0)
        else:
            grad_b_dir = -np.sum(G * L_cap_eff * log_x, axis=0)

        if self.x_min_rel > 0.0:
            active = x_star > (self.x_min_rel * N_hats[:, None]) * (1.0 + 1e-9)
        else:
            active = np.ones_like(x_star, dtype=bool)
        gx = -G * p.b[None, :] * L_cap_eff / x_star
        gam = np.where(active, x_star / (p.b[None, :] + 1.0), 0.0)
        sum_gam = np.sum(gam, axis=1, keepdims=True)
        gx_bar = np.where(
            sum_gam > 1e-15, np.sum(gx * gam, axis=1, keepdims=True) / np.maximum(sum_gam, 1e-15), 0.0
        )
        w_ind = np.where(active, (gx - gx_bar) * gam, 0.0)

        grad_c = grad_c_dir + np.sum(w_ind, axis=0) / p.c
        grad_b = grad_b_dir + np.sum(w_ind * ((1.0 / p.b[None, :]) - log_x), axis=0)
        grad_A = np.sum(G * D_pow, axis=0)
        grad_a = -np.sum(G * L_data * np.log(D_eff), axis=0)
        grad_E = np.sum(G, axis=0)
        grad_kappa = float(np.sum(G * (-p.a[None, :] * L_data / D_eff) * U_transfer))
        if self.conflict_coupling == "capacity":
            grad_gamma = float(np.sum(G * L_cap_eff * (p.b[None, :] * C_conf / denom_q)))
        else:
            grad_gamma = float(np.sum(G * C_conf))
        return data_loss, {
            "c": grad_c,
            "b": grad_b,
            "A": grad_A,
            "a": grad_a,
            "E": grad_E,
            "kappa": grad_kappa,
            "gamma": grad_gamma,
        }

    def fit_few_proxy(
        self,
        H_obs: np.ndarray,
        L_obs: np.ndarray,
        N_obs: Union[float, np.ndarray],
        D_obs: Union[float, np.ndarray],
        spectral_prior_weight: float = 0.0,
        fit_kappa: bool = True,
        fit_gamma: bool = True,
        n_restarts: int = 6,
        max_iter: int = 400,
    ) -> ScalingLawParams:
        """MAP Spectral-Regularized UQ-SL fit (5K+2 parameters) with exact analytical gradients."""
        t0 = time.perf_counter()
        H = np.asarray(H_obs, dtype=np.float64)
        L = np.asarray(L_obs, dtype=np.float64)
        M_rows = len(H)
        K = self.K
        Ns = np.full(M_rows, float(N_obs)) if np.ndim(N_obs) == 0 else np.asarray(N_obs, dtype=np.float64)
        Ds = np.full(M_rows, float(D_obs)) if np.ndim(D_obs) == 0 else np.asarray(D_obs, dtype=np.float64)

        N_ref = float(np.median(Ns))
        D_ref = float(np.max(Ds))
        b_prior, a_prior = self._spectral_exponents()
        L_scale = float(np.mean(L ** 2)) + 1e-12
        H_norm, N_hats, D_hats, U_transfer, C_conf = self._precompute_fit_cache(H, Ns, Ds, N_ref, D_ref)

        def _logit(p_val: np.ndarray, lo: float, hi: float) -> np.ndarray:
            q = np.clip((p_val - lo) / (hi - lo), 1e-4, 1.0 - 1e-4)
            return np.log(q / (1.0 - q))

        mean_L = np.maximum(np.mean(L, axis=0), 1e-3)
        n_extra = (1 if fit_kappa else 0) + (1 if fit_gamma else 0)
        n_th = 5 * K + n_extra
        base_theta = np.zeros(n_th, dtype=np.float64)
        base_theta[0:K] = np.log(0.20 * mean_L * ((1.0 / K) ** b_prior))
        base_theta[K : 2 * K] = _logit(b_prior, 0.05, 2.00)
        base_theta[2 * K : 3 * K] = np.log(0.25 * mean_L * ((1.0 / K) ** a_prior))
        base_theta[3 * K : 4 * K] = _logit(a_prior, 0.05, 0.90)
        base_theta[4 * K : 5 * K] = np.log(0.50 * mean_L)
        idx0 = 5 * K
        if fit_kappa:
            base_theta[idx0] = 0.5
            idx0 += 1
        if fit_gamma:
            base_theta[idx0] = -3.0

        def loss_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            p = self._unpack_theta(theta, fit_kappa, fit_gamma, N_ref, D_ref)
            data_loss, g = self._huber_loss_and_param_grads(H_norm, L, N_hats, D_hats, U_transfer, C_conf, p)
            reg = 1e-5 * float(np.mean(theta ** 2))
            gc, gb, gA, ga, gE = g["c"], g["b"], g["A"], g["a"], g["E"]
            if spectral_prior_weight > 0.0:
                w_sp = spectral_prior_weight * L_scale
                reg += w_sp * (float(np.mean((p.b - b_prior) ** 2)) + float(np.mean((p.a - a_prior) ** 2)))
                gb = gb + (2.0 * w_sp / K) * (p.b - b_prior)
                ga = ga + (2.0 * w_sp / K) * (p.a - a_prior)

            g_th = (2e-5 / n_th) * theta
            sb = (p.b - 0.05) / 1.95
            sa = (p.a - 0.05) / 0.85
            g_th[0:K] += gc * p.c * ((theta[0:K] > -10.0) & (theta[0:K] < 10.0))
            g_th[K : 2 * K] += gb * (1.95 * sb * (1.0 - sb)) * ((theta[K : 2 * K] > -10.0) & (theta[K : 2 * K] < 10.0))
            g_th[2 * K : 3 * K] += gA * p.A * ((theta[2 * K : 3 * K] > -10.0) & (theta[2 * K : 3 * K] < 10.0))
            g_th[3 * K : 4 * K] += ga * (0.85 * sa * (1.0 - sa)) * ((theta[3 * K : 4 * K] > -10.0) & (theta[3 * K : 4 * K] < 10.0))
            g_th[4 * K : 5 * K] += gE * p.E * ((theta[4 * K : 5 * K] > -12.0) & (theta[4 * K : 5 * K] < 6.0))
            ii = 5 * K
            if fit_kappa:
                if -10.0 < theta[ii] < 10.0:
                    g_th[ii] += float(g["kappa"]) * p.kappa * (1.0 - p.kappa)
                ii += 1
            if fit_gamma:
                if -12.0 < theta[ii] < 3.0:
                    g_th[ii] += float(g["gamma"]) * p.gamma
            return data_loss + reg, g_th

        rng = np.random.default_rng(self.seed)
        best_val = float("inf")
        best_theta = base_theta.copy()
        for r_idx in range(n_restarts):
            th0 = base_theta.copy() if r_idx == 0 else base_theta + rng.normal(0.0, 0.40, size=n_th)
            res = minimize(loss_and_grad, th0, method="L-BFGS-B", jac=True, options={"maxiter": max_iter})
            if res.fun < best_val:
                best_val = float(res.fun)
                best_theta = res.x.copy()

        self.params_ = self._unpack_theta(best_theta, fit_kappa, fit_gamma, N_ref, D_ref)
        self.fit_time_s_ = time.perf_counter() - t0
        return self.params_

    def fit_anchor(
        self,
        H_obs: np.ndarray,
        L_obs: np.ndarray,
        N_obs: Union[float, np.ndarray],
        D_obs: Union[float, np.ndarray],
        fit_kappa: bool = True,
        fit_gamma: bool = True,
        n_restarts: int = 6,
        max_iter: int = 400,
    ) -> ScalingLawParams:
        """
        UQ-SL-Anchor: Locks (b_i, a_i) strictly to spectral priors (alpha_i - 1, 1 - 1/alpha_i),
        fitting only 3K+2 parameters (c_i, A_i, E_i, kappa, gamma) -> strictly overdetermined for M=5, K>=2.
        """
        t0 = time.perf_counter()
        H = np.asarray(H_obs, dtype=np.float64)
        L = np.asarray(L_obs, dtype=np.float64)
        M_rows = len(H)
        K = self.K
        Ns = np.full(M_rows, float(N_obs)) if np.ndim(N_obs) == 0 else np.asarray(N_obs, dtype=np.float64)
        Ds = np.full(M_rows, float(D_obs)) if np.ndim(D_obs) == 0 else np.asarray(D_obs, dtype=np.float64)

        N_ref = float(np.median(Ns))
        D_ref = float(np.max(Ds))
        b_fixed, a_fixed = self._spectral_exponents()
        H_norm, N_hats, D_hats, U_transfer, C_conf = self._precompute_fit_cache(H, Ns, Ds, N_ref, D_ref)

        mean_L = np.maximum(np.mean(L, axis=0), 1e-3)
        n_extra = (1 if fit_kappa else 0) + (1 if fit_gamma else 0)
        n_th = 3 * K + n_extra
        base_theta = np.zeros(n_th, dtype=np.float64)
        base_theta[0:K] = np.log(0.20 * mean_L * ((1.0 / K) ** b_fixed))
        base_theta[K : 2 * K] = np.log(0.25 * mean_L * ((1.0 / K) ** a_fixed))
        base_theta[2 * K : 3 * K] = np.log(0.50 * mean_L)
        idx0 = 3 * K
        if fit_kappa:
            base_theta[idx0] = 0.5
            idx0 += 1
        if fit_gamma:
            base_theta[idx0] = -3.0

        def loss_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            p = self._unpack_anchor_theta(theta, b_fixed, a_fixed, fit_kappa, fit_gamma, N_ref, D_ref)
            data_loss, g = self._huber_loss_and_param_grads(H_norm, L, N_hats, D_hats, U_transfer, C_conf, p)
            reg = 1e-5 * float(np.mean(theta ** 2))
            g_th = (2e-5 / n_th) * theta
            g_th[0:K] += g["c"] * p.c * ((theta[0:K] > -10.0) & (theta[0:K] < 10.0))
            g_th[K : 2 * K] += g["A"] * p.A * ((theta[K : 2 * K] > -10.0) & (theta[K : 2 * K] < 10.0))
            g_th[2 * K : 3 * K] += g["E"] * p.E * ((theta[2 * K : 3 * K] > -12.0) & (theta[2 * K : 3 * K] < 6.0))
            ii = 3 * K
            if fit_kappa:
                if -10.0 < theta[ii] < 10.0:
                    g_th[ii] += float(g["kappa"]) * p.kappa * (1.0 - p.kappa)
                ii += 1
            if fit_gamma:
                if -12.0 < theta[ii] < 3.0:
                    g_th[ii] += float(g["gamma"]) * p.gamma
            return data_loss + reg, g_th

        rng = np.random.default_rng(self.seed)
        best_val = float("inf")
        best_theta = base_theta.copy()
        for r_idx in range(n_restarts):
            th0 = base_theta.copy() if r_idx == 0 else base_theta + rng.normal(0.0, 0.40, size=n_th)
            res = minimize(loss_and_grad, th0, method="L-BFGS-B", jac=True, options={"maxiter": max_iter})
            if res.fun < best_val:
                best_val = float(res.fun)
                best_theta = res.x.copy()

        self.params_ = self._unpack_anchor_theta(best_theta, b_fixed, a_fixed, fit_kappa, fit_gamma, N_ref, D_ref)
        self.scale_factors_ = (1.0, 1.0)
        self.fit_time_s_ = time.perf_counter() - t0
        return self.params_

    def fit_anchor_scale(
        self,
        H_obs: np.ndarray,
        L_obs: np.ndarray,
        N_obs: Union[float, np.ndarray],
        D_obs: Union[float, np.ndarray],
        fit_kappa: bool = True,
        fit_gamma: bool = True,
        scale_bounds: Tuple[float, float] = (0.2, 3.0),
        n_restarts: int = 6,
        max_iter: int = 400,
    ) -> ScalingLawParams:
        """
        UQ-SL-Anchor-Scale (3K+4 params):
          b_i = s_b * (alpha_i - 1), a_i = s_a * (1 - 1/alpha_i)
          with 2 global positive calibration scalars s_b, s_a in scale_bounds (init 1.0),
          plus full (S_ik, G^(i)) via (kappa, gamma).
        """
        t0 = time.perf_counter()
        H = np.asarray(H_obs, dtype=np.float64)
        L = np.asarray(L_obs, dtype=np.float64)
        M_rows = len(H)
        K = self.K
        Ns = np.full(M_rows, float(N_obs)) if np.ndim(N_obs) == 0 else np.asarray(N_obs, dtype=np.float64)
        Ds = np.full(M_rows, float(D_obs)) if np.ndim(D_obs) == 0 else np.asarray(D_obs, dtype=np.float64)

        N_ref = float(np.median(Ns))
        D_ref = float(np.max(Ds))
        b_base, a_base = self._spectral_exponents()
        H_norm, N_hats, D_hats, U_transfer, C_conf = self._precompute_fit_cache(H, Ns, Ds, N_ref, D_ref)

        s_lo, s_hi = float(scale_bounds[0]), float(scale_bounds[1])
        s_span = s_hi - s_lo
        q_init = np.clip((1.0 - s_lo) / s_span, 1e-4, 1.0 - 1e-4)
        th_s_init = float(math.log(q_init / (1.0 - q_init)))

        mean_L = np.maximum(np.mean(L, axis=0), 1e-3)
        n_extra = (1 if fit_kappa else 0) + (1 if fit_gamma else 0) + 2
        n_th = 3 * K + n_extra
        base_theta = np.zeros(n_th, dtype=np.float64)
        base_theta[0:K] = np.log(0.20 * mean_L * ((1.0 / K) ** b_base))
        base_theta[K : 2 * K] = np.log(0.25 * mean_L * ((1.0 / K) ** a_base))
        base_theta[2 * K : 3 * K] = np.log(0.50 * mean_L)
        idx0 = 3 * K
        if fit_kappa:
            base_theta[idx0] = 0.5
            idx0 += 1
        if fit_gamma:
            base_theta[idx0] = -3.0
            idx0 += 1
        base_theta[idx0] = th_s_init      # s_b = 1.0
        base_theta[idx0 + 1] = th_s_init  # s_a = 1.0

        def _unpack_scale(theta: np.ndarray) -> Tuple[ScalingLawParams, float, float, float, float]:
            c = np.exp(np.clip(theta[0:K], -10.0, 10.0))
            A = np.exp(np.clip(theta[K : 2 * K], -10.0, 10.0))
            E = np.exp(np.clip(theta[2 * K : 3 * K], -12.0, 6.0))
            ii = 3 * K
            if fit_kappa:
                kappa = float(1.0 / (1.0 + np.exp(-np.clip(theta[ii], -10.0, 10.0))))
                ii += 1
            else:
                kappa = 0.0
            if fit_gamma:
                gamma = float(np.exp(np.clip(theta[ii], -12.0, 3.0)))
                ii += 1
            else:
                gamma = 0.0
            qb = float(1.0 / (1.0 + np.exp(-np.clip(theta[ii], -10.0, 10.0))))
            qa = float(1.0 / (1.0 + np.exp(-np.clip(theta[ii + 1], -10.0, 10.0))))
            s_b = s_lo + s_span * qb
            s_a = s_lo + s_span * qa
            p = ScalingLawParams(
                c=c, b=s_b * b_base, A=A, a=s_a * a_base, E=E,
                kappa=kappa, gamma=gamma, N_ref=N_ref, D_ref=D_ref,
            )
            return p, s_b, s_a, qb, qa

        def loss_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            p, _, _, qb, qa = _unpack_scale(theta)
            data_loss, g = self._huber_loss_and_param_grads(H_norm, L, N_hats, D_hats, U_transfer, C_conf, p)
            reg = 1e-5 * float(np.mean(theta ** 2))
            g_th = (2e-5 / n_th) * theta
            g_th[0:K] += g["c"] * p.c * ((theta[0:K] > -10.0) & (theta[0:K] < 10.0))
            g_th[K : 2 * K] += g["A"] * p.A * ((theta[K : 2 * K] > -10.0) & (theta[K : 2 * K] < 10.0))
            g_th[2 * K : 3 * K] += g["E"] * p.E * ((theta[2 * K : 3 * K] > -12.0) & (theta[2 * K : 3 * K] < 6.0))
            ii = 3 * K
            if fit_kappa:
                if -10.0 < theta[ii] < 10.0:
                    g_th[ii] += float(g["kappa"]) * p.kappa * (1.0 - p.kappa)
                ii += 1
            if fit_gamma:
                if -12.0 < theta[ii] < 3.0:
                    g_th[ii] += float(g["gamma"]) * p.gamma
                ii += 1
            if -10.0 < theta[ii] < 10.0:
                g_sb = float(np.dot(g["b"], b_base))
                g_th[ii] += g_sb * (s_span * qb * (1.0 - qb))
            if -10.0 < theta[ii + 1] < 10.0:
                g_sa = float(np.dot(g["a"], a_base))
                g_th[ii + 1] += g_sa * (s_span * qa * (1.0 - qa))
            return data_loss + reg, g_th

        rng = np.random.default_rng(self.seed)
        best_val = float("inf")
        best_theta = base_theta.copy()
        for r_idx in range(n_restarts):
            th0 = base_theta.copy() if r_idx == 0 else base_theta + rng.normal(0.0, 0.35, size=n_th)
            res = minimize(loss_and_grad, th0, method="L-BFGS-B", jac=True, options={"maxiter": max_iter})
            if res.fun < best_val:
                best_val = float(res.fun)
                best_theta = res.x.copy()

        p_best, sb_best, sa_best, _, _ = _unpack_scale(best_theta)
        self.params_ = p_best
        self.scale_factors_ = (float(sb_best), float(sa_best))
        self.fit_time_s_ = time.perf_counter() - t0
        return self.params_

    def fit_dz_coupled(
        self,
        H_obs: np.ndarray,
        L_obs: np.ndarray,
        N_obs: Union[float, np.ndarray],
        D_obs: Union[float, np.ndarray],
        alpha_bounds: Tuple[float, float] = (1.05, 3.00),
        n_basins: int = 8,
        n_seeds: int = 3,
        max_iter: int = 400,
    ) -> ScalingLawParams:
        """
        DZ_Eq3-Coupled (4K params):
          Free scalar alpha_i > 1 per domain with Dai & Zheng Theorem 4.1 coupling
          b_i = alpha_i - 1, a_i = 1 - 1/alpha_i, and kappa = gamma = 0.
          Uses the exact same Basin-Hopping + L-BFGS-B + log-space polish + Huber solver as DZ_Eq3.
        """
        t0 = time.perf_counter()
        H = np.asarray(H_obs, dtype=np.float64)
        L = np.asarray(L_obs, dtype=np.float64)
        M_rows = len(H)
        Ns = np.full(M_rows, float(N_obs)) if np.ndim(N_obs) == 0 else np.asarray(N_obs, dtype=np.float64)
        Ds = np.full(M_rows, float(D_obs)) if np.ndim(D_obs) == 0 else np.asarray(D_obs, dtype=np.float64)

        N_ref = float(np.median(Ns))
        D_ref = float(np.max(Ds))
        K = self.K
        H_norm, N_hats, D_hats, U_transfer, C_conf = self._precompute_fit_cache(H, Ns, Ds, N_ref, D_ref)

        a_lo, a_hi = float(alpha_bounds[0]), float(alpha_bounds[1])
        bounds = (
            [(1e-4, 20.0)] * K
            + [(a_lo, a_hi)] * K
            + [(1e-4, 20.0)] * K
            + [(1e-4, 4.00)] * K
        )

        def _vec_to_params(x: np.ndarray) -> ScalingLawParams:
            c = x[0:K]
            alpha = x[K : 2 * K]
            A = x[2 * K : 3 * K]
            E = x[3 * K : 4 * K]
            return ScalingLawParams(
                c=c, b=alpha - 1.0, A=A, a=1.0 - 1.0 / alpha, E=E,
                kappa=0.0, gamma=0.0, N_ref=N_ref, D_ref=D_ref,
            )

        def obj_and_grad(x: np.ndarray) -> Tuple[float, np.ndarray]:
            p = _vec_to_params(x)
            alpha = x[K : 2 * K]
            val, g = self._huber_loss_and_param_grads(H_norm, L, N_hats, D_hats, U_transfer, C_conf, p)
            g_alpha = g["b"] + g["a"] / (alpha ** 2)
            grad = np.concatenate([g["c"], g_alpha, g["A"], g["E"]])
            return val, grad

        rng = np.random.default_rng(self.seed)
        best_fun = float("inf")
        best_x = None
        mean_L = np.maximum(np.mean(L, axis=0), 0.2)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for s_idx in range(n_seeds):
                if s_idx == 0:
                    x0 = np.concatenate([
                        0.25 * mean_L * ((1.0 / K) ** 0.35),
                        np.full(K, 1.35),
                        0.30 * mean_L * ((1.0 / K) ** 0.26),
                        0.45 * mean_L,
                    ])
                else:
                    x0 = np.concatenate([
                        rng.uniform(0.05, 3.0, K),
                        rng.uniform(max(a_lo + 0.05, 1.10), min(a_hi - 0.10, 1.80), K),
                        rng.uniform(0.05, 3.0, K),
                        rng.uniform(0.05, np.maximum(mean_L * 0.7, 0.2)),
                    ])
                res = basinhopping(
                    obj_and_grad,
                    x0,
                    niter=n_basins,
                    T=1e-4,
                    stepsize=0.25,
                    minimizer_kwargs={
                        "method": "L-BFGS-B",
                        "jac": True,
                        "bounds": bounds,
                        "options": {"maxiter": max_iter},
                    },
                    seed=int(self.seed + 101 * s_idx),
                )
                if float(res.fun) < best_fun:
                    best_fun = float(res.fun)
                    best_x = res.x.copy()

        assert best_x is not None
        log_bounds = [(math.log(lo), math.log(hi)) for lo, hi in bounds]

        def _polish_obj_and_grad(z: np.ndarray) -> Tuple[float, np.ndarray]:
            x_cur = np.exp(z)
            val, grad_x = obj_and_grad(x_cur)
            return val, grad_x * x_cur

        z0 = np.log(np.clip(best_x, 1e-4, 20.0))
        res_p = minimize(
            _polish_obj_and_grad, z0, method="L-BFGS-B", jac=True, bounds=log_bounds, options={"maxiter": max_iter}
        )
        if float(res_p.fun) < best_fun:
            best_x = np.exp(res_p.x)
        self.params_ = _vec_to_params(best_x)
        self.scale_factors_ = (1.0, 1.0)
        self.fit_time_s_ = time.perf_counter() - t0
        return self.params_

    def fit_vanilla_dz(
        self,
        H_obs: np.ndarray,
        L_obs: np.ndarray,
        N_obs: Union[float, np.ndarray],
        D_obs: Union[float, np.ndarray],
        n_basins: int = 8,
        n_seeds: int = 3,
        max_iter: int = 400,
    ) -> ScalingLawParams:
        """Dai & Zheng (2026) Eq. (3) baseline: Basin-Hopping + L-BFGS-B (exact grad) + Huber loss, kappa=0, gamma=0."""
        t0 = time.perf_counter()
        H = np.asarray(H_obs, dtype=np.float64)
        L = np.asarray(L_obs, dtype=np.float64)
        M_rows = len(H)
        Ns = np.full(M_rows, float(N_obs)) if np.ndim(N_obs) == 0 else np.asarray(N_obs, dtype=np.float64)
        Ds = np.full(M_rows, float(D_obs)) if np.ndim(D_obs) == 0 else np.asarray(D_obs, dtype=np.float64)

        N_ref = float(np.median(Ns))
        D_ref = float(np.max(Ds))
        K = self.K
        H_norm, N_hats, D_hats, U_transfer, C_conf = self._precompute_fit_cache(H, Ns, Ds, N_ref, D_ref)

        bounds = (
            [(1e-4, 20.0)] * K
            + [(0.02, 1.50)] * K
            + [(1e-4, 20.0)] * K
            + [(0.02, 1.00)] * K
            + [(1e-4, 4.00)] * K
        )

        def _vec_to_params(x: np.ndarray) -> ScalingLawParams:
            return ScalingLawParams(
                c=x[0:K], b=x[K : 2 * K], A=x[2 * K : 3 * K], a=x[3 * K : 4 * K], E=x[4 * K : 5 * K],
                kappa=0.0, gamma=0.0, N_ref=N_ref, D_ref=D_ref,
            )

        def obj_and_grad(x: np.ndarray) -> Tuple[float, np.ndarray]:
            p = _vec_to_params(x)
            val, g = self._huber_loss_and_param_grads(H_norm, L, N_hats, D_hats, U_transfer, C_conf, p)
            grad = np.concatenate([g["c"], g["b"], g["A"], g["a"], g["E"]])
            return val, grad

        rng = np.random.default_rng(self.seed)
        best_fun = float("inf")
        best_x = None
        mean_L = np.maximum(np.mean(L, axis=0), 0.2)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for s_idx in range(n_seeds):
                if s_idx == 0:
                    x0 = np.concatenate([
                        0.25 * mean_L * ((1.0 / K) ** 0.35),
                        np.full(K, 0.35),
                        0.30 * mean_L * ((1.0 / K) ** 0.25),
                        np.full(K, 0.25),
                        0.45 * mean_L,
                    ])
                else:
                    x0 = np.concatenate([
                        rng.uniform(0.05, 3.0, K),
                        rng.uniform(0.10, 0.70, K),
                        rng.uniform(0.05, 3.0, K),
                        rng.uniform(0.10, 0.50, K),
                        rng.uniform(0.05, np.maximum(mean_L * 0.7, 0.2)),
                    ])
                res = basinhopping(
                    obj_and_grad,
                    x0,
                    niter=n_basins,
                    T=1e-4,
                    stepsize=0.25,
                    minimizer_kwargs={
                        "method": "L-BFGS-B",
                        "jac": True,
                        "bounds": bounds,
                        "options": {"maxiter": max_iter},
                    },
                    seed=int(self.seed + 101 * s_idx),
                )
                if float(res.fun) < best_fun:
                    best_fun = float(res.fun)
                    best_x = res.x.copy()

        assert best_x is not None
        log_bounds = [(math.log(lo), math.log(hi)) for lo, hi in bounds]

        def _polish_obj_and_grad(z: np.ndarray) -> Tuple[float, np.ndarray]:
            x_cur = np.exp(z)
            val, grad_x = obj_and_grad(x_cur)
            return val, grad_x * x_cur

        z0 = np.log(np.clip(best_x, 1e-4, 20.0))
        res_p = minimize(
            _polish_obj_and_grad, z0, method="L-BFGS-B", jac=True, bounds=log_bounds, options={"maxiter": max_iter}
        )
        if float(res_p.fun) < best_fun:
            best_x = np.exp(res_p.x)
        self.params_ = _vec_to_params(best_x)
        self.fit_time_s_ = time.perf_counter() - t0
        return self.params_

    def evaluate_and_grad(
        self, h: np.ndarray, w: np.ndarray, N: float, D: float
    ) -> Dict[str, Union[float, np.ndarray]]:
        assert self.params_ is not None, "Fit parameters first."
        p = self.params_
        K = self.K
        h = np.maximum(np.asarray(h, dtype=np.float64), 1e-12)
        w = np.asarray(w, dtype=np.float64)
        w = w / np.sum(w)

        N_hat = max(float(N) / p.N_ref, 1e-8)
        D_hat = max(float(D) / p.D_ref, 1e-8)

        x_star, lam = solve_inner_capacity(h, p.c, p.b, N_cap=N_hat, x_min_rel=self.x_min_rel)
        L_cap = p.c * (x_star ** (-p.b))
        F_cap = float(np.dot(w, L_cap))

        T = self._transfer_matrix(p.kappa)
        D_eff = D_hat * (T @ h) + self.d0_rel
        L_data = p.A * (D_eff ** (-p.a))
        F_data = float(np.dot(w, L_data))
        coeff_i = w * p.a * p.A * (D_eff ** (-p.a - 1.0))
        grad_data = -D_hat * (T.T @ coeff_i)

        Q_vec = np.zeros(K, dtype=np.float64)
        F_conf = 0.0
        grad_conf = np.zeros(K, dtype=np.float64)
        if p.gamma > 0.0:
            for i in range(K):
                if w[i] == 0.0:
                    continue
                num = h * self.O_mat_[i]
                dc = max(float(np.sum(num)) + self.CONFLICT_EPS, 1e-15)
                pi = num / dc
                g_pi = self.G_conf_[i] @ pi
                qi = float(np.dot(pi, g_pi))
                Q_vec[i] = qi
                if self.conflict_coupling == "capacity":
                    denom_i = 1.0 + p.gamma * qi
                    mult_i = denom_i ** p.b[i]
                    F_conf += w[i] * L_cap[i] * (mult_i - 1.0)
                    dL_dQ_i = p.gamma * p.b[i] * L_cap[i] * (denom_i ** (p.b[i] - 1.0))
                    grad_conf += w[i] * dL_dQ_i * (2.0 * self.O_mat_[i] / dc) * (g_pi - qi)
                else:
                    F_conf += p.gamma * w[i] * qi
                    grad_conf += p.gamma * w[i] * (2.0 * self.O_mat_[i] / dc) * (g_pi - qi)

        # Active-set KKT sensitivity with exact capacity-conflict weight w_cap = w * (1 + gamma * Q_i)^{b_i}
        w_cap = w * ((1.0 + p.gamma * Q_vec) ** p.b) if self.conflict_coupling == "capacity" else w
        if self.x_min_rel > 0.0:
            x_min = self.x_min_rel * N_hat
            active = x_star > x_min * (1.0 + 1e-9)
        else:
            active = np.ones(K, dtype=bool)
        gamma_vec = np.where(active, x_star / (p.b + 1.0), 0.0)
        sum_gamma = float(np.sum(gamma_vec))
        if sum_gamma > 1e-15:
            R_bar = float(np.sum(gamma_vec * (w_cap / h)) / sum_gamma)
            grad_cap = np.where(active, (lam * gamma_vec / h) * (R_bar - (w_cap / h)), 0.0)
        else:
            grad_cap = np.zeros(K, dtype=np.float64)

        F_floor = float(np.dot(w, p.E))
        return {
            "J": float(F_cap + F_data + F_conf + F_floor),
            "F_cap": F_cap,
            "F_data": F_data,
            "F_conf": float(F_conf),
            "F_floor": F_floor,
            "grad": grad_cap + grad_data + grad_conf,
        }

    def check_gradient(
        self, h: np.ndarray, w: np.ndarray, N: float, D: float, eps: float = 1e-6
    ) -> Dict[str, float]:
        res = self.evaluate_and_grad(h, w, N, D)
        g_ana = np.asarray(res["grad"], dtype=np.float64)
        g_num = np.zeros_like(g_ana)
        for k in range(self.K):
            hp = h.copy()
            hp[k] += eps
            hm = h.copy()
            hm[k] -= eps
            g_num[k] = (
                float(self.evaluate_and_grad(hp, w, N, D)["J"])
                - float(self.evaluate_and_grad(hm, w, N, D)["J"])
            ) / (2.0 * eps)
        return {
            "max_abs_err": float(np.max(np.abs(g_ana - g_num))),
            "cosine_sim": float(np.dot(g_ana, g_num) / (np.linalg.norm(g_ana) * np.linalg.norm(g_num) + 1e-15)),
        }

    def solve(
        self,
        w: Sequence[float],
        N: float,
        D: float,
        steps: int = 500,
        lr: float = 0.5,
        n_restarts: int = 5,
        min_h: float = 1e-4,
    ) -> Dict[str, Union[float, np.ndarray]]:
        """Multi-Start Entropic Mirror Descent with exact analytical gradients."""
        assert self.params_ is not None
        w_arr = np.asarray(w, dtype=np.float64)
        w_arr = w_arr / np.sum(w_arr)

        rng = np.random.default_rng(self.seed + 303)
        inits = [np.full(self.K, 1.0 / self.K)]
        w_init = np.clip(w_arr + 0.05 / self.K, min_h, 1.0)
        inits.append(w_init / np.sum(w_init))
        for _ in range(max(0, n_restarts - 2)):
            inits.append(rng.dirichlet(np.ones(self.K)))

        t0 = time.perf_counter()
        best = None
        for h0 in inits:
            h = h0.copy()
            best_h = h.copy()
            best_r = self.evaluate_and_grad(h, w_arr, N, D)
            for t in range(steps):
                r = self.evaluate_and_grad(h, w_arr, N, D)
                if float(r["J"]) < float(best_r["J"]):
                    best_r, best_h = r, h.copy()
                g = np.asarray(r["grad"], dtype=np.float64)
                gs = float(np.max(np.abs(g))) + 1e-12
                step = lr / np.sqrt(1.0 + 0.05 * t)
                h = h * np.exp(np.clip(-step * (g / gs), -4.0, 4.0))
                h = np.maximum(h, min_h)
                h /= np.sum(h)
            if best is None or float(best_r["J"]) < float(best["J"]):
                best = {"h_star": best_h, **best_r}
        assert best is not None
        best["t_solve_ms"] = (time.perf_counter() - t0) * 1000.0
        return best


# ==============================================================================
# 4. Exact Standardized Metrics & Farthest-Point Sampling
# ==============================================================================

def farthest_point_sampling(H_pool: np.ndarray, M: int) -> List[int]:
    """
    Deterministic k-center / Farthest-Point Sampling in L1 simplex geometry:
      m_0 = argmin_m ||h^(m) - 1/K||_1
      m_t = argmax_{m not in S_{t-1}} min_{s in S_{t-1}} ||h^(m) - h^(s)||_1
    """
    H = np.asarray(H_pool, dtype=np.float64)
    n, K = H.shape
    if M > n:
        raise ValueError(f"Requested M={M} > pool size {n}")
    unif = np.full(K, 1.0 / K, dtype=np.float64)
    sel = [int(np.argmin(np.sum(np.abs(H - unif), axis=1)))]
    while len(sel) < M:
        best_i, best_d = -1, -1.0
        for i in range(n):
            if i in sel:
                continue
            d = min(float(np.sum(np.abs(H[i] - H[s]))) for s in sel)
            if d > best_d:
                best_d = d
                best_i = i
        sel.append(best_i)
    return sel


def compute_exact_metrics(
    L_pred: np.ndarray,
    L_gt: np.ndarray,
    target_weights: Dict[str, Sequence[float]],
) -> Dict[str, object]:
    """
    Exact metric definitions (Rule 8):
      - Domain_MRE (%)   : (1/(M*K)) sum_{m,i} |L_hat - L| / L * 100
      - MAE (NLL)        : (1/(M*K)) sum_{m,i} |L_hat - L|
      - Weighted_MRE (%) : (1/M) sum_m |L_hat_w - L_w| / L_w * 100
      - Spearman rho     : rank correlation between L_hat_w and L_w
      - Top1_Regret      : L_w(argmin L_hat_w) - min L_w
    """
    from scipy.stats import spearmanr

    Lp = np.asarray(L_pred, dtype=np.float64)
    Lt = np.asarray(L_gt, dtype=np.float64)
    abs_err = np.abs(Lp - Lt)
    rel_err_pct = abs_err / np.maximum(Lt, 1e-12) * 100.0
    domain_mre_pct = float(np.mean(rel_err_pct))
    per_domain_mre_pct = np.mean(rel_err_pct, axis=0)
    max_domain_err_pct = float(np.max(per_domain_mre_pct))
    mae_nll = float(np.mean(abs_err))

    per_w: Dict[str, Dict[str, float]] = {}
    for w_name, w_vec in target_weights.items():
        wv = np.asarray(w_vec, dtype=np.float64)
        wv = wv / np.sum(wv)
        yt = Lt @ wv
        yp = Lp @ wv
        w_mre_pct = float(np.mean(np.abs(yp - yt) / np.maximum(yt, 1e-12)) * 100.0)
        w_mae = float(np.mean(np.abs(yp - yt)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rho = float(spearmanr(yp, yt).statistic)
        rho = rho if np.isfinite(rho) else 0.0
        best_idx = int(np.argmin(yp))
        regret = float(yt[best_idx] - np.min(yt))
        per_w[w_name] = {
            "weighted_mre_pct": w_mre_pct,
            "weighted_mae_nll": w_mae,
            "rho": rho,
            "top1_regret": regret,
            "pred_best_idx": best_idx,
            "gt_best_idx": int(np.argmin(yt)),
        }

    return {
        "n_eval": int(len(Lt)),
        "domain_mre_pct": domain_mre_pct,
        "max_domain_err_pct": max_domain_err_pct,
        "per_domain_mre_pct": [float(x) for x in per_domain_mre_pct.tolist()],
        "mae_nll": mae_nll,
        "per_w": per_w,
    }


def select_lambda_loocv(
    H_obs: np.ndarray,
    L_obs: np.ndarray,
    N_obs: Union[float, np.ndarray],
    D_obs: Union[float, np.ndarray],
    priors: PartialWeightPriors,
    lambda_grid: Sequence[float] = LAMBDA_GRID,
    d0_rel: float = 1e-5,
    x_min_rel: float = 0.0,
    n_restarts: int = 6,
    max_iter: int = 400,
    seed: int = 42,
) -> Dict[str, object]:
    """Leave-One-Proxy-Out CV for lambda_spec selection in strictly Single-endpoint mode."""
    H = np.asarray(H_obs, dtype=np.float64)
    L = np.asarray(L_obs, dtype=np.float64)
    M = len(H)
    Ns = np.full(M, float(N_obs)) if np.ndim(N_obs) == 0 else np.asarray(N_obs, dtype=np.float64)
    Ds = np.full(M, float(D_obs)) if np.ndim(D_obs) == 0 else np.asarray(D_obs, dtype=np.float64)

    grid_rows = []
    for lam in lambda_grid:
        mses = []
        for fold in range(M):
            mask = np.ones(M, dtype=bool)
            mask[fold] = False
            sol = UQScalingLawSolver(
                priors=priors, d0_rel=d0_rel, x_min_rel=x_min_rel, seed=seed
            )
            sol.fit_few_proxy(
                H[mask],
                L[mask],
                N_obs=Ns[mask],
                D_obs=Ds[mask],
                spectral_prior_weight=float(lam),
                n_restarts=n_restarts,
                max_iter=max_iter,
            )
            pred = sol.predict_losses(H[fold : fold + 1], Ns[fold : fold + 1], Ds[fold : fold + 1])
            mses.append(float(np.mean((pred - L[fold : fold + 1]) ** 2)))
        grid_rows.append({"lambda_spec": float(lam), "loocv_mse": float(np.mean(mses))})

    best = min(grid_rows, key=lambda r: r["loocv_mse"])
    return {
        "selected_lambda": float(best["lambda_spec"]),
        "best_loocv_mse": float(best["loocv_mse"]),
        "grid": grid_rows,
    }
