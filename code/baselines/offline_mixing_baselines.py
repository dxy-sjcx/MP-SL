"""
Published Offline Data Mixing Scaling Law & Single-f0 Baselines (`baselines/offline_mixing_baselines.py`).

Implements canonical published baselines with a unified `fit(...) -> predict_losses(...) / solve(...)` interface:
  1. `RegMixBaseline`      (Liu et al., ICLR 2025): Per-domain LightGBM regression + Dirichlet top-100 search.
  2. `DMLExpBaseline`      (Ye et al., ICLR 2025): O(K^2) exponential law L_i(h) = c_i + k_i exp(sum_j t_{ij} h_j).
  3. `ShukorAddBaseline`   (Shukor et al., NeurIPS 2025): O(K^2) additive inverse-power law
                           L_i(h) = E_i + 1 / sum_j C_{ij} (h_j + d0)^{gamma_{ij}}, K(2K+1) params (595 for 17D).
  4. `OlmixLogLinBaseline` (Chen et al., ICML 2026): AI2+Stanford closed-form log-linear surrogate
                           log L_i(h) = b_i + sum_j a_{ij} log(h_j + d0), K(K+1) params.
  5. `BiMixBaseline`       (Ge et al., 2025): 3K diagonal power law L_i(h, D) = A_i (D_hat * h_i + d0)^{-a_i} + E_i.
  6. `compute_chameleon_weights` (Xie, Tonin & Cevher, ICML 2025, LIONS-EPFL/Chameleon):
                           Single-f0 Kernel Ridge Leverage Scores (KRLS) over domain mean embeddings.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import minimize

try:
    from lightgbm import LGBMRegressor
    _HAS_LIGHTGBM = True
except ImportError:  # Graceful fallback on local machines without lightgbm
    from sklearn.ensemble import GradientBoostingRegressor
    _HAS_LIGHTGBM = False


def _huber_loss_and_grad(resid: np.ndarray, delta: float = 1.0) -> Tuple[float, np.ndarray]:
    abs_r = np.abs(resid)
    quad = abs_r <= delta
    loss = float(np.sum(np.where(quad, 0.5 * resid * resid, delta * (abs_r - 0.5 * delta))))
    grad = np.where(quad, resid, delta * np.sign(resid))
    return loss, grad


def _sample_dirichlet_grid(K: int, n_samples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scales = [0.15, 0.4, 1.0, 2.5, 5.0]
    base = np.ones(K, dtype=np.float64)
    chunks = []
    per = n_samples // len(scales)
    rem = n_samples - per * len(scales)
    for idx, s in enumerate(scales):
        cnt = per + (1 if idx < rem else 0)
        if cnt > 0:
            chunks.append(rng.dirichlet(s * base, size=cnt))
    H = np.clip(np.vstack(chunks), 1e-4, 1.0)
    return H / np.sum(H, axis=-1, keepdims=True)


class RegMixBaseline:
    """RegMix (Liu et al., ICLR 2025): per-domain LightGBM surrogate + top-k Dirichlet mean."""

    def __init__(self, K: int, seed: int = 42, n_sim: int = 20_000, top_k: int = 100):
        self.K = int(K)
        self.seed = int(seed)
        self.n_sim = int(n_sim)
        self.top_k = int(top_k)
        self.models_: List[object] = []
        self.backend_: str = "lightgbm" if _HAS_LIGHTGBM else "sklearn_gbr_fallback"

    def fit(self, H: np.ndarray, L: np.ndarray, N_obs=None, D_obs=None) -> "RegMixBaseline":
        H = np.asarray(H, dtype=np.float64)
        L = np.asarray(L, dtype=np.float64)
        M = H.shape[0]
        self.models_ = []
        for i in range(self.K):
            y = L[:, i]
            if _HAS_LIGHTGBM:
                reg = LGBMRegressor(
                    n_estimators=100,
                    learning_rate=0.05,
                    num_leaves=31 if M >= 20 else 7,
                    min_child_samples=2,
                    min_data_in_leaf=2,
                    subsample=0.8,
                    subsample_freq=1,
                    reg_lambda=0.1,
                    random_state=self.seed + i,
                    verbose=-1,
                    n_jobs=1,
                )
            else:
                reg = GradientBoostingRegressor(
                    n_estimators=100,
                    learning_rate=0.05,
                    max_depth=4 if M >= 20 else 2,
                    min_samples_leaf=2 if M >= 4 else 1,
                    subsample=0.8 if M >= 5 else 1.0,
                    random_state=self.seed + i,
                )
            reg.fit(H, y)
            self.models_.append(reg)
        return self

    def predict_losses(self, H: np.ndarray, N_vals=None, D_vals=None) -> np.ndarray:
        H = np.asarray(H, dtype=np.float64)
        out = np.zeros((H.shape[0], self.K), dtype=np.float64)
        for i, reg in enumerate(self.models_):
            out[:, i] = np.asarray(reg.predict(H), dtype=np.float64)
        return out

    def solve(self, w: np.ndarray, N=None, D=None) -> Dict[str, object]:
        w_arr = np.asarray(w, dtype=np.float64)
        w_arr = w_arr / np.sum(w_arr)
        H_sim = _sample_dirichlet_grid(self.K, self.n_sim, self.seed + 900)
        L_pred = self.predict_losses(H_sim)
        scores = L_pred @ w_arr
        k = min(self.top_k, len(scores))
        top_idx = np.argpartition(scores, k)[:k]
        h_star = np.mean(H_sim[top_idx], axis=0)
        h_star = h_star / np.sum(h_star)
        J = float((self.predict_losses(h_star[None, :]) @ w_arr)[0])
        return {"h_star": h_star, "J": J, "backend": self.backend_}


class DMLExpBaseline:
    """
    Data Mixing Laws (Ye et al., ICLR 2025):
      L_i(h) = c_i + k_i * exp(sum_j t_{ij} * h_j),   K(K + 2) free parameters.
    Fitted per domain with multi-start L-BFGS-B on Huber loss + tiny L2 ridge (1e-4) on t_{ij}
    so small-M fits remain numerically finite without NaN explosion.
    """

    def __init__(self, K: int, ridge_t: float = 1e-4, seed: int = 42):
        self.K = int(K)
        self.ridge_t = float(ridge_t)
        self.seed = int(seed)
        self.c_: Optional[np.ndarray] = None
        self.k_: Optional[np.ndarray] = None
        self.T_: Optional[np.ndarray] = None  # shape (K, K)

    def fit(
        self,
        H: np.ndarray,
        L: np.ndarray,
        N_obs=None,
        D_obs=None,
        n_restarts: int = 4,
        max_iter: int = 300,
    ) -> "DMLExpBaseline":
        H = np.asarray(H, dtype=np.float64)
        L = np.asarray(L, dtype=np.float64)
        K = self.K
        rng = np.random.default_rng(self.seed)

        c_arr = np.zeros(K, dtype=np.float64)
        k_arr = np.ones(K, dtype=np.float64)
        T_mat = np.zeros((K, K), dtype=np.float64)
        bounds = [(0.0, None), (-12.0, 6.0)] + [(-10.0, 10.0)] * K

        for i in range(K):
            y = L[:, i]
            y_min = max(0.0, float(np.min(y)) * 0.6)
            y_span = max(float(np.mean(y) - y_min), 1e-2)

            def _obj(theta: np.ndarray) -> Tuple[float, np.ndarray]:
                ci = theta[0]
                log_ki = theta[1]
                ti = theta[2:]
                ki = np.exp(log_ki)
                z = np.clip(H @ ti, -12.0, 12.0)
                ez = np.exp(z)
                pred = ci + ki * ez
                loss, dL_dp = _huber_loss_and_grad(pred - y, delta=1.0)
                loss += 0.5 * self.ridge_t * float(np.dot(ti, ti))

                g = np.empty_like(theta)
                g[0] = float(np.sum(dL_dp))
                g[1] = float(np.sum(dL_dp * (ki * ez)))
                g[2:] = (H.T @ (dL_dp * (ki * ez))) + self.ridge_t * ti
                return loss, g

            best_val, best_x = float("inf"), None
            for r in range(n_restarts):
                x0 = np.zeros(K + 2, dtype=np.float64)
                x0[0] = y_min * (0.8 + 0.3 * rng.random()) if r > 0 else y_min
                x0[1] = np.log(y_span) + (0.3 * rng.standard_normal() if r > 0 else 0.0)
                if r == 0:
                    x0[2 + i] = -1.0
                else:
                    x0[2:] = 0.5 * rng.standard_normal(K)
                    x0[2 + i] -= 0.8
                res = minimize(_obj, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": max_iter})
                if np.isfinite(res.fun) and res.fun < best_val:
                    best_val, best_x = float(res.fun), res.x.copy()
            assert best_x is not None
            c_arr[i] = float(best_x[0])
            k_arr[i] = float(np.exp(best_x[1]))
            T_mat[i] = best_x[2:]

        self.c_, self.k_, self.T_ = c_arr, k_arr, T_mat
        return self

    def predict_losses(self, H: np.ndarray, N_vals=None, D_vals=None) -> np.ndarray:
        assert self.c_ is not None and self.k_ is not None and self.T_ is not None
        H = np.asarray(H, dtype=np.float64)
        Z = np.clip(H @ self.T_.T, -12.0, 12.0)
        return self.c_[None, :] + self.k_[None, :] * np.exp(Z)

    def solve(self, w: np.ndarray, N=None, D=None, steps: int = 500, lr: float = 0.4, n_restarts: int = 5) -> Dict[str, object]:
        assert self.c_ is not None and self.k_ is not None and self.T_ is not None
        w_arr = np.asarray(w, dtype=np.float64)
        w_arr = w_arr / np.sum(w_arr)
        rng = np.random.default_rng(self.seed + 303)
        inits = [np.full(self.K, 1.0 / self.K), np.clip(w_arr + 0.05 / self.K, 1e-4, 1.0)]
        inits[1] /= np.sum(inits[1])
        for _ in range(max(0, n_restarts - 2)):
            inits.append(rng.dirichlet(np.ones(self.K)))

        best_J, best_h = float("inf"), inits[0].copy()
        for h0 in inits:
            h = h0.copy()
            for t in range(steps):
                z = np.clip(self.T_ @ h, -12.0, 12.0)
                k_ez = self.k_ * np.exp(z)
                J = float(np.dot(w_arr, self.c_ + k_ez))
                if J < best_J:
                    best_J, best_h = J, h.copy()
                grad = self.T_.T @ (w_arr * k_ez)
                g_scale = float(np.max(np.abs(grad))) + 1e-12
                eta = lr / np.sqrt(1.0 + 0.05 * t)
                h = h * np.exp(np.clip(-eta * (grad / g_scale), -4.0, 4.0))
                h = np.maximum(h, 1e-4)
                h /= np.sum(h)
        best_h /= np.sum(best_h)
        return {"h_star": best_h, "J": best_J}


class ShukorAddBaseline:
    """
    Additive / Inverse-Power Data Mixing Scaling Law (Shukor et al., NeurIPS 2025, Eq. 4;
    primary empirical scaling-law baseline in Dai & Zheng, ICML 2026 Table 2):
      L_i(h) = E_i + 1 / sum_{j=1}^K C_{ij} * (h_j + d0)^{gamma_{ij}}
    Has K(2K + 1) free parameters (36 for 4D, 105 for 7D, 595 for 17D).
    """

    def __init__(self, K: int, d0_rel: float = 1e-4, ridge: float = 1e-4, seed: int = 42):
        self.K = int(K)
        self.d0_rel = float(d0_rel)
        self.ridge = float(ridge)
        self.seed = int(seed)
        self.E_: Optional[np.ndarray] = None
        self.C_: Optional[np.ndarray] = None      # (K, K) >= 0
        self.gamma_: Optional[np.ndarray] = None  # (K, K) in [0, 3]

    def fit(
        self,
        H: np.ndarray,
        L: np.ndarray,
        N_obs=None,
        D_obs=None,
        n_restarts: int = 4,
        max_iter: int = 300,
    ) -> "ShukorAddBaseline":
        H = np.asarray(H, dtype=np.float64)
        L = np.asarray(L, dtype=np.float64)
        K = self.K
        H_s = np.maximum(H + self.d0_rel, 1e-8)
        log_H = np.log(H_s)
        rng = np.random.default_rng(self.seed + 71)

        E_arr = np.zeros(K, dtype=np.float64)
        C_mat = np.zeros((K, K), dtype=np.float64)
        G_mat = np.zeros((K, K), dtype=np.float64)
        bounds = [(0.0, None)] + [(-10.0, 6.0)] * K + [(0.0, 3.0)] * K

        for i in range(K):
            y = L[:, i]
            y_min = max(0.0, float(np.min(y)) * 0.65)
            y_span = max(float(np.mean(y) - y_min), 1e-2)

            def _obj(theta: np.ndarray) -> Tuple[float, np.ndarray]:
                Ei = theta[0]
                log_C = theta[1 : 1 + K]
                gam = theta[1 + K :]
                Ci = np.exp(log_C)
                pow_H = np.exp(log_H * gam[None, :])  # (M, K)
                terms = pow_H * Ci[None, :]           # (M, K)
                denom = np.maximum(np.sum(terms, axis=1), 1e-12)
                inv_d = 1.0 / denom
                pred = Ei + inv_d
                loss, dL_dp = _huber_loss_and_grad(pred - y, delta=1.0)
                # Mild ridge prevents unconstrained divergence when M < 2K + 1
                loss += 0.5 * self.ridge * (float(np.dot(log_C, log_C)) + float(np.dot(gam, gam)))

                dL_ddenom = -dL_dp * (inv_d * inv_d)  # (M,)
                g = np.empty_like(theta)
                g[0] = float(np.sum(dL_dp))
                g[1 : 1 + K] = (dL_ddenom[:, None] * terms).sum(axis=0) + self.ridge * log_C
                g[1 + K :] = (dL_ddenom[:, None] * terms * log_H).sum(axis=0) + self.ridge * gam
                return loss, g

            best_val, best_x = float("inf"), None
            for r in range(n_restarts):
                x0 = np.zeros(1 + 2 * K, dtype=np.float64)
                x0[0] = y_min * (0.7 + 0.4 * rng.random()) if r > 0 else y_min
                base_c = np.log(max(1.0 / (y_span * K), 1e-4))
                x0[1 : 1 + K] = base_c + (0.4 * rng.standard_normal(K) if r > 0 else 0.0)
                if r == 0:
                    x0[1 + i] += 1.0
                    x0[1 + K :] = 0.3
                    x0[1 + K + i] = 0.5
                else:
                    x0[1 + K :] = rng.uniform(0.05, 1.0, size=K)
                res = minimize(_obj, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": max_iter})
                if np.isfinite(res.fun) and res.fun < best_val:
                    best_val, best_x = float(res.fun), res.x.copy()
            assert best_x is not None
            E_arr[i] = float(best_x[0])
            C_mat[i] = np.exp(best_x[1 : 1 + K])
            G_mat[i] = best_x[1 + K :]

        self.E_, self.C_, self.gamma_ = E_arr, C_mat, G_mat
        return self

    def predict_losses(self, H: np.ndarray, N_vals=None, D_vals=None) -> np.ndarray:
        assert self.E_ is not None and self.C_ is not None and self.gamma_ is not None
        H = np.asarray(H, dtype=np.float64)
        log_H = np.log(np.maximum(H + self.d0_rel, 1e-8))  # (M, K)
        out = np.zeros((H.shape[0], self.K), dtype=np.float64)
        for i in range(self.K):
            denom = np.maximum(np.sum(self.C_[i][None, :] * np.exp(log_H * self.gamma_[i][None, :]), axis=1), 1e-12)
            out[:, i] = self.E_[i] + 1.0 / denom
        return out

    def solve(self, w: np.ndarray, N=None, D=None, steps: int = 500, lr: float = 0.4, n_restarts: int = 5) -> Dict[str, object]:
        assert self.E_ is not None and self.C_ is not None and self.gamma_ is not None
        w_arr = np.asarray(w, dtype=np.float64)
        w_arr = w_arr / np.sum(w_arr)
        rng = np.random.default_rng(self.seed + 404)
        inits = [np.full(self.K, 1.0 / self.K), np.clip(w_arr + 0.05 / self.K, 1e-4, 1.0)]
        inits[1] /= np.sum(inits[1])
        for _ in range(max(0, n_restarts - 2)):
            inits.append(rng.dirichlet(np.ones(self.K)))

        best_J, best_h = float("inf"), inits[0].copy()
        for h0 in inits:
            h = h0.copy()
            for t in range(steps):
                hs = np.maximum(h + self.d0_rel, 1e-8)
                log_hs = np.log(hs)
                J = 0.0
                grad = np.zeros(self.K, dtype=np.float64)
                for i in range(self.K):
                    if w_arr[i] == 0.0:
                        continue
                    terms = self.C_[i] * np.exp(self.gamma_[i] * log_hs)
                    denom = max(float(np.sum(terms)), 1e-12)
                    J += w_arr[i] * (self.E_[i] + 1.0 / denom)
                    grad += -w_arr[i] * (1.0 / (denom * denom)) * (terms * self.gamma_[i] / hs)
                if J < best_J:
                    best_J, best_h = J, h.copy()
                g_scale = float(np.max(np.abs(grad))) + 1e-12
                eta = lr / np.sqrt(1.0 + 0.05 * t)
                h = h * np.exp(np.clip(-eta * (grad / g_scale), -4.0, 4.0))
                h = np.maximum(h, 1e-4)
                h /= np.sum(h)
        best_h /= np.sum(best_h)
        return {"h_star": best_h, "J": best_J}


class OlmixLogLinBaseline:
    """
    Olmix Log-Linear Surrogate (Chen et al., ICML 2026 — AI2 + Stanford):
      log L_i(h) = b_i + sum_{j=1}^K a_{ij} * log(h_j + d0),   K(K + 1) free parameters.
    Closed-form Ridge OLS in log-loss space (exact K+1 params/domain; stabilizes once M >= 3(K+1)).
    """

    def __init__(self, K: int, d0_rel: float = 1e-4, ridge: float = 1e-3, seed: int = 42):
        self.K = int(K)
        self.d0_rel = float(d0_rel)
        self.ridge = float(ridge)
        self.seed = int(seed)
        self.b_: Optional[np.ndarray] = None  # (K,)
        self.A_: Optional[np.ndarray] = None  # (K, K)

    def fit(self, H: np.ndarray, L: np.ndarray, N_obs=None, D_obs=None) -> "OlmixLogLinBaseline":
        H = np.asarray(H, dtype=np.float64)
        L = np.asarray(L, dtype=np.float64)
        M, K = H.shape
        X_log = np.log(np.maximum(H + self.d0_rel, 1e-8))  # (M, K)
        X = np.hstack([np.ones((M, 1), dtype=np.float64), X_log])  # (M, K+1)
        Y_log = np.log(np.maximum(L, 1e-8))  # (M, K)
        reg = np.diag([0.0] + [self.ridge] * K)
        W = np.linalg.solve(X.T @ X + reg, X.T @ Y_log)  # (K+1, K)
        self.b_ = W[0].copy()
        self.A_ = W[1:].T.copy()  # (K, K), row i = coefficients for target domain i
        return self

    def predict_losses(self, H: np.ndarray, N_vals=None, D_vals=None) -> np.ndarray:
        assert self.b_ is not None and self.A_ is not None
        H = np.asarray(H, dtype=np.float64)
        X_log = np.log(np.maximum(H + self.d0_rel, 1e-8))
        log_pred = np.clip(self.b_[None, :] + X_log @ self.A_.T, -10.0, 10.0)
        return np.exp(log_pred)

    def solve(self, w: np.ndarray, N=None, D=None, steps: int = 500, lr: float = 0.4, n_restarts: int = 5) -> Dict[str, object]:
        assert self.b_ is not None and self.A_ is not None
        w_arr = np.asarray(w, dtype=np.float64)
        w_arr = w_arr / np.sum(w_arr)
        rng = np.random.default_rng(self.seed + 505)
        inits = [np.full(self.K, 1.0 / self.K), np.clip(w_arr + 0.05 / self.K, 1e-4, 1.0)]
        inits[1] /= np.sum(inits[1])
        for _ in range(max(0, n_restarts - 2)):
            inits.append(rng.dirichlet(np.ones(self.K)))

        best_J, best_h = float("inf"), inits[0].copy()
        for h0 in inits:
            h = h0.copy()
            for t in range(steps):
                hs = np.maximum(h + self.d0_rel, 1e-8)
                log_hs = np.log(hs)
                L_i = np.exp(np.clip(self.b_ + self.A_ @ log_hs, -10.0, 10.0))
                J = float(np.dot(w_arr, L_i))
                if J < best_J:
                    best_J, best_h = J, h.copy()
                grad = (self.A_.T @ (w_arr * L_i)) / hs
                g_scale = float(np.max(np.abs(grad))) + 1e-12
                eta = lr / np.sqrt(1.0 + 0.05 * t)
                h = h * np.exp(np.clip(-eta * (grad / g_scale), -4.0, 4.0))
                h = np.maximum(h, 1e-4)
                h /= np.sum(h)
        best_h /= np.sum(best_h)
        return {"h_star": best_h, "J": best_J}


def compute_chameleon_weights(
    domain_mean_embeddings: np.ndarray,
    lambda_reg: float = 10.0,
    pt_temperature: float = 5.0,
    ft_temperature: float = 0.2,
) -> Dict[str, List[float]]:
    """
    Faithful implementation of Chameleon (Xie, Tonin & Cevher, ICML 2025, LIONS-EPFL/Chameleon):
      1. Centered linear kernel Gram matrix A = H (E E^T) H, where E in R^{K x d} are domain mean embeddings from f_0
      2. Kernel Ridge Leverage Scores: s = diag(A (A + lambda_reg * K * I)^{-1}), normalized
      3. Pretraining (inverse KRLS): h_pt = softmax((1 / s) / pt_temperature)
      4. Finetuning  (direct KRLS):  h_ft = softmax(s / ft_temperature)
    Zero extra GPU cost when computed on the same sample-level mean embeddings already extracted by Batch 0!
    """
    E = np.asarray(domain_mean_embeddings, dtype=np.float64)
    K = E.shape[0]
    G = E @ E.T
    # Exact KernelCenterer: H G H
    H_c = np.eye(K, dtype=np.float64) - np.ones((K, K), dtype=np.float64) / float(K)
    A = H_c @ G @ H_c
    reg_A = A + (float(lambda_reg) * float(K)) * np.eye(K, dtype=np.float64)
    krls = np.diag(A @ np.linalg.solve(reg_A, np.eye(K, dtype=np.float64)))
    krls = np.maximum(krls, 1e-12)
    krls = krls / np.sum(krls)

    logits_pt = (1.0 / (krls + 1e-12)) / float(pt_temperature)
    logits_pt -= np.max(logits_pt)
    h_pt = np.exp(logits_pt)
    h_pt /= np.sum(h_pt)

    logits_ft = krls / float(ft_temperature)
    logits_ft -= np.max(logits_ft)
    h_ft = np.exp(logits_ft)
    h_ft /= np.sum(h_ft)

    return {
        "chameleon_krls": [round(float(x), 6) for x in krls.tolist()],
        "chameleon_h_pt": [round(float(x), 6) for x in h_pt.tolist()],
        "chameleon_h_ft": [round(float(x), 6) for x in h_ft.tolist()],
    }


class BiMixBaseline:
    """
    BiMix Diagonal Power-Law Scaling Law (Ge et al., 2025):
      L_i(h, D) = A_i * (D_hat * h_i + d0)^{-a_i} + E_i,   3K free parameters.
    Captures token-scale D extrapolation per domain but lacks capacity competition x*(h, N),
    spectral exponent anchoring, cross-domain synergy T_{ik}, and gradient conflict G^(i).
    """

    def __init__(self, K: int, d0_rel: float = 1e-5, seed: int = 42):
        self.K = int(K)
        self.d0_rel = float(d0_rel)
        self.seed = int(seed)
        self.D_ref_: float = 1.0
        self.A_: Optional[np.ndarray] = None
        self.a_: Optional[np.ndarray] = None
        self.E_: Optional[np.ndarray] = None
        self.bound_hit_pct_: float = 0.0

    def fit(
        self,
        H: np.ndarray,
        L: np.ndarray,
        N_obs=None,
        D_obs=1.0,
        n_restarts: int = 6,
        max_iter: int = 350,
    ) -> "BiMixBaseline":
        H = np.asarray(H, dtype=np.float64)
        L = np.asarray(L, dtype=np.float64)
        M = H.shape[0]
        D_arr = np.full(M, float(D_obs), dtype=np.float64) if np.ndim(D_obs) == 0 else np.asarray(D_obs, dtype=np.float64)
        self.D_ref_ = float(np.median(D_arr))
        D_hat = np.maximum(D_arr / self.D_ref_, 1e-8)

        rng = np.random.default_rng(self.seed)
        A_arr = np.zeros(self.K, dtype=np.float64)
        a_arr = np.zeros(self.K, dtype=np.float64)
        E_arr = np.zeros(self.K, dtype=np.float64)
        bounds = [(-12.0, 6.0), (0.05, 0.95), (0.0, None)]

        for i in range(self.K):
            y = L[:, i]
            d_eff = np.maximum(D_hat * H[:, i] + self.d0_rel, 1e-12)
            log_d = np.log(d_eff)
            y_min = max(0.0, float(np.min(y)) * 0.65)
            y_span = max(float(np.mean(y) - y_min), 1e-2)

            def _obj(theta: np.ndarray) -> Tuple[float, np.ndarray]:
                log_A, a, E = theta
                A = np.exp(log_A)
                term = A * np.exp(-a * log_d)
                pred = term + E
                loss, dL_dp = _huber_loss_and_grad(pred - y, delta=1.0)
                g0 = float(np.sum(dL_dp * term))
                g1 = float(np.sum(dL_dp * (-term * log_d)))
                g2 = float(np.sum(dL_dp))
                return loss, np.array([g0, g1, g2], dtype=np.float64)

            best_val, best_x = float("inf"), None
            for r in range(n_restarts):
                a0 = 0.25 if r == 0 else float(rng.uniform(0.08, 0.70))
                x0 = np.array([np.log(y_span), a0, y_min * (0.5 + 0.5 * rng.random())], dtype=np.float64)
                res = minimize(_obj, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": max_iter})
                if np.isfinite(res.fun) and res.fun < best_val:
                    best_val, best_x = float(res.fun), res.x.copy()
            assert best_x is not None
            A_arr[i] = float(np.exp(best_x[0]))
            a_arr[i] = float(best_x[1])
            E_arr[i] = float(best_x[2])

        self.A_, self.a_, self.E_ = A_arr, a_arr, E_arr
        hits = (a_arr <= 0.05 + 1e-3) | (a_arr >= 0.95 - 1e-3)
        self.bound_hit_pct_ = float(100.0 * np.mean(hits))
        return self

    def predict_losses(self, H: np.ndarray, N_vals=None, D_vals=1.0) -> np.ndarray:
        assert self.A_ is not None and self.a_ is not None and self.E_ is not None
        H = np.asarray(H, dtype=np.float64)
        M = H.shape[0]
        D_arr = np.full(M, float(D_vals), dtype=np.float64) if np.ndim(D_vals) == 0 else np.asarray(D_vals, dtype=np.float64)
        D_hat = np.maximum(D_arr / self.D_ref_, 1e-8)[:, None]
        d_eff = np.maximum(D_hat * H + self.d0_rel, 1e-12)
        return self.A_[None, :] * (d_eff ** (-self.a_[None, :])) + self.E_[None, :]

    def solve(self, w: np.ndarray, N=None, D: float = 1.0, steps: int = 500, lr: float = 0.5) -> Dict[str, object]:
        assert self.A_ is not None and self.a_ is not None and self.E_ is not None
        w_arr = np.asarray(w, dtype=np.float64)
        w_arr = w_arr / np.sum(w_arr)
        D_hat = max(float(D) / self.D_ref_, 1e-8)

        # Strictly convex on simplex -> single Entropic Mirror Descent converges to global optimum
        h = np.clip(w_arr + 0.05 / self.K, 1e-4, 1.0)
        h /= np.sum(h)
        best_J, best_h = float("inf"), h.copy()
        for t in range(steps):
            d_eff = np.maximum(D_hat * h + self.d0_rel, 1e-12)
            L_i = self.A_ * (d_eff ** (-self.a_)) + self.E_
            J = float(np.dot(w_arr, L_i))
            if J < best_J:
                best_J, best_h = J, h.copy()
            grad = -w_arr * self.a_ * self.A_ * D_hat * (d_eff ** (-self.a_ - 1.0))
            g_scale = float(np.max(np.abs(grad))) + 1e-12
            eta = lr / np.sqrt(1.0 + 0.05 * t)
            h = h * np.exp(np.clip(-eta * (grad / g_scale), -4.0, 4.0))
            h = np.maximum(h, 1e-4)
            h /= np.sum(h)
        best_h /= np.sum(best_h)
        return {"h_star": best_h, "J": best_J}


def _solve_shared_head_capacity(
    H_norm: np.ndarray,
    c: np.ndarray,
    b: np.ndarray,
    N_hats: np.ndarray,
    H_head: float,
) -> np.ndarray:
    """
    Exact Dai & Zheng (ICML 2026) official shared-head inner capacity program:
      min_{x_i >= H_head, sum_i x_i <= N_hat + (K-1)*H_head} sum_i h_i * c_i * x_i^{-b_i}
    Equivalently: x_i = max(H_head, (h_i * c_i * b_i / lam)^{1/(b_i + 1)}) with sum_i x_i = cap.
    """
    M, K = H_norm.shape
    H_eff = np.minimum(float(H_head), 0.99 * N_hats)  # (M,) safe guard if N_hat < H_head
    cap = N_hats + (K - 1.0) * H_eff                 # (M,)
    cb = np.maximum(H_norm * (c * b)[None, :], 1e-30)
    inv_bp1 = 1.0 / (b + 1.0)
    # Bracketing lambda via analytical upper/lower bounds
    # At lam_hi, all x_i = H_eff (sum = K*H_eff <= cap); at lam_lo, unconstrained sum > cap
    lam_hi = np.max(cb / (np.maximum(H_eff[:, None], 1e-12) ** (b[None, :] + 1.0)), axis=1) * 1.01 + 1e-12
    # Lower bound: if every domain takes cap/K
    lam_lo = np.min(cb / (np.maximum(cap[:, None] / K, 1e-12) ** (b[None, :] + 1.0)), axis=1) * 0.5
    lam_lo = np.maximum(lam_lo, 1e-30)
    # Vectorized 45-step log-bisection (<1e-12 relative accuracy)
    lo = np.log(lam_lo)
    hi = np.log(np.maximum(lam_hi, lam_lo * 10.0))
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        x_try = np.maximum(H_eff[:, None], np.exp((np.log(cb) - mid[:, None]) * inv_bp1[None, :]))
        s = np.sum(x_try, axis=1)
        too_big = s > cap
        lo = np.where(too_big, mid, lo)
        hi = np.where(too_big, hi, mid)
    lam = np.exp(0.5 * (lo + hi))
    return np.maximum(H_eff[:, None], np.exp((np.log(cb) - np.log(lam)[:, None]) * inv_bp1[None, :]))


class DZOfficialBaseline:
    """
    Faithful Dai & Zheng (ICML 2026) Official `ext/edmsl` 5K+1 Formulation:
      - 5K + 1 free parameters: {c_i, b_i, A_i, a_i, E_i}_{i=1}^K + learnable shared head H >= 0
      - Shared-head capacity sum: sum_{i=1}^K x_i = N_hat + (K - 1) * H, with x_i >= H
      - Exact MSE loss (optional `min_h_obs` mask, e.g. h_i >= 0.1 per 7D SlimPajama official code)
      - Basin-Hopping + L-BFGS-B optimization
      - Also supports identical `c1_wor` finite-pool saturation map for fair Observation 2 comparisons!
    """

    def __init__(
        self,
        K: int,
        d0_rel: float = 1e-5,
        min_h_obs: float = 0.0,
        seed: int = 42,
    ):
        self.K = int(K)
        self.d0_rel = float(d0_rel)
        self.min_h_obs = float(min_h_obs)
        self.seed = int(seed)
        self.N_ref_: float = 1.0
        self.D_ref_: float = 1.0
        self.c_: Optional[np.ndarray] = None
        self.b_: Optional[np.ndarray] = None
        self.A_: Optional[np.ndarray] = None
        self.a_: Optional[np.ndarray] = None
        self.E_: Optional[np.ndarray] = None
        self.H_head_: float = 0.0
        self.bound_hit_pct_: float = 0.0

    def fit(
        self,
        H: np.ndarray,
        L: np.ndarray,
        N_obs=1.0,
        D_obs=1.0,
        n_basins: int = 5,
        n_seeds: int = 2,
        max_iter: int = 350,
    ) -> "DZOfficialBaseline":
        import warnings
        from scipy.optimize import basinhopping

        H_arr = np.asarray(H, dtype=np.float64)
        H_norm = np.maximum(H_arr, 1e-12)
        H_norm = H_norm / np.sum(H_norm, axis=1, keepdims=True)
        L_arr = np.asarray(L, dtype=np.float64)
        M, K = H_norm.shape
        Ns = np.full(M, float(N_obs)) if np.ndim(N_obs) == 0 else np.asarray(N_obs, dtype=np.float64)
        Ds = np.full(M, float(D_obs)) if np.ndim(D_obs) == 0 else np.asarray(D_obs, dtype=np.float64)
        self.N_ref_ = float(np.median(Ns))
        self.D_ref_ = float(np.max(Ds))
        N_hats = np.maximum(Ns / self.N_ref_, 1e-8)
        D_hats = np.maximum(Ds / self.D_ref_, 1e-8)

        # Optional official h_i >= min_h_obs mask (fallback to all obs for any domain with < 2 masked rows)
        if self.min_h_obs > 0.0:
            mask = H_norm >= self.min_h_obs
            for i in range(K):
                if int(np.sum(mask[:, i])) < 2:
                    mask[:, i] = True
        else:
            mask = np.ones((M, K), dtype=bool)
        mask_f = mask.astype(np.float64)
        mask_denom = max(float(np.sum(mask_f)), 1.0)

        # 5K + 1 parameter vector: [c(K), b(K), A(K), a(K), E(K), H_head(1)]
        bounds = (
            [(1e-4, 20.0)] * K
            + [(0.02, 1.50)] * K
            + [(1e-4, 20.0)] * K
            + [(0.02, 1.00)] * K
            + [(1e-4, 4.00)] * K
            + [(0.0, 0.90)]
        )

        def _mse_loss_and_grad(x: np.ndarray) -> Tuple[float, np.ndarray]:
            c, b, A, a, E, H_h = x[0:K], x[K : 2 * K], x[2 * K : 3 * K], x[3 * K : 4 * K], x[4 * K : 5 * K], float(x[5 * K])
            x_star = _solve_shared_head_capacity(H_norm, c, b, N_hats, H_h)
            x_pow = x_star ** (-b[None, :])
            L_cap = c[None, :] * x_pow
            D_eff = np.maximum(D_hats[:, None] * H_norm + self.d0_rel, 1e-12)
            D_pow = D_eff ** (-a[None, :])
            L_data = A[None, :] * D_pow
            diff = (L_cap + L_data + E[None, :]) - L_arr
            loss = float(np.sum(mask_f * (diff * diff)) / mask_denom)
            G = (2.0 / mask_denom) * mask_f * diff

            log_x = np.log(x_star)
            grad_c_dir = np.sum(G * x_pow, axis=0)
            grad_b_dir = -np.sum(G * L_cap * log_x, axis=0)

            H_eff = np.minimum(H_h, 0.99 * N_hats)
            active = x_star > H_eff[:, None] * (1.0 + 1e-9)
            gx = -G * b[None, :] * L_cap / x_star
            gam = np.where(active, x_star / (b[None, :] + 1.0), 0.0)
            sum_gam = np.sum(gam, axis=1, keepdims=True)
            gx_bar = np.where(
                sum_gam > 1e-15, np.sum(gx * gam, axis=1, keepdims=True) / np.maximum(sum_gam, 1e-15), 0.0
            )
            w_ind = np.where(active, (gx - gx_bar) * gam, 0.0)

            grad_c = grad_c_dir + np.sum(w_ind, axis=0) / c
            grad_b = grad_b_dir + np.sum(w_ind * ((1.0 / b[None, :]) - log_x), axis=0)
            grad_A = np.sum(G * D_pow, axis=0)
            grad_a = -np.sum(G * L_data * np.log(D_eff), axis=0)
            grad_E = np.sum(G, axis=0)
            # Exact active-set derivative wrt shared head H_head:
            # Inactive domains move with d x_j / dH = 1; active domains share (|A| - 1) dH via gam_i / sum(gam).
            n_active = np.sum(active, axis=1)
            not_capped = (H_h < 0.99 * N_hats).astype(np.float64)
            dL_dH_rows = np.sum(np.where(~active, gx, 0.0), axis=1) + (n_active - 1.0) * gx_bar[:, 0]
            grad_H = float(np.sum(not_capped * dL_dH_rows))
            return loss, np.concatenate([grad_c, grad_b, grad_A, grad_a, grad_E, np.array([grad_H])])

        rng = np.random.default_rng(self.seed + 888)
        mean_L = np.maximum(np.mean(L_arr, axis=0), 0.2)
        best_fun, best_x = float("inf"), None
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
                        np.array([0.05]),
                    ])
                else:
                    x0 = np.concatenate([
                        rng.uniform(0.05, 3.0, K),
                        rng.uniform(0.10, 0.70, K),
                        rng.uniform(0.05, 3.0, K),
                        rng.uniform(0.10, 0.50, K),
                        rng.uniform(0.05, np.maximum(mean_L * 0.7, 0.2)),
                        rng.uniform(0.0, 0.30, 1),
                    ])
                res = basinhopping(
                    _mse_loss_and_grad,
                    x0,
                    niter=n_basins,
                    T=1e-4,
                    stepsize=0.20,
                    minimizer_kwargs={"method": "L-BFGS-B", "jac": True, "bounds": bounds, "options": {"maxiter": max_iter}},
                    seed=int(self.seed + 131 * s_idx),
                )
                if np.isfinite(res.fun) and float(res.fun) < best_fun:
                    best_fun, best_x = float(res.fun), res.x.copy()
        assert best_x is not None
        self.c_ = best_x[0:K].copy()
        self.b_ = best_x[K : 2 * K].copy()
        self.A_ = best_x[2 * K : 3 * K].copy()
        self.a_ = best_x[3 * K : 4 * K].copy()
        self.E_ = best_x[4 * K : 5 * K].copy()
        self.H_head_ = float(best_x[5 * K])
        b_hit = (self.b_ <= 0.02 + 1e-3) | (self.b_ >= 1.50 - 1e-3)
        a_hit = (self.a_ <= 0.02 + 1e-3) | (self.a_ >= 1.00 - 1e-3)
        self.bound_hit_pct_ = float(100.0 * (np.sum(b_hit) + np.sum(a_hit)) / (2.0 * K))
        return self

    def predict_losses(self, H: np.ndarray, N_vals=1.0, D_vals=1.0) -> np.ndarray:
        assert self.c_ is not None and self.b_ is not None and self.A_ is not None and self.a_ is not None and self.E_ is not None
        H_arr = np.asarray(H, dtype=np.float64)
        H_norm = np.maximum(H_arr, 1e-12)
        H_norm = H_norm / np.sum(H_norm, axis=1, keepdims=True)
        M = H_norm.shape[0]
        Ns = np.full(M, float(N_vals)) if np.ndim(N_vals) == 0 else np.asarray(N_vals, dtype=np.float64)
        Ds = np.full(M, float(D_vals)) if np.ndim(D_vals) == 0 else np.asarray(D_vals, dtype=np.float64)
        N_hats = np.maximum(Ns / self.N_ref_, 1e-8)
        D_hats = np.maximum(Ds / self.D_ref_, 1e-8)
        x_star = _solve_shared_head_capacity(H_norm, self.c_, self.b_, N_hats, self.H_head_)
        L_cap = self.c_[None, :] * (x_star ** (-self.b_[None, :]))
        D_eff = np.maximum(D_hats[:, None] * H_norm + self.d0_rel, 1e-12)
        L_data = self.A_[None, :] * (D_eff ** (-self.a_[None, :]))
        return L_cap + L_data + self.E_[None, :]

    def solve(
        self,
        w: np.ndarray,
        N: float = 1.0,
        D: float = 1.0,
        pool_sizes: Optional[np.ndarray] = None,
        pool_tau: float = 0.5,
        steps: int = 500,
        lr: float = 0.4,
        n_restarts: int = 5,
    ) -> Dict[str, object]:
        """Simplex Entropic Mirror Descent (supports optional identical `c1_wor` finite-pool map!)."""
        assert self.c_ is not None and self.b_ is not None and self.A_ is not None and self.a_ is not None and self.E_ is not None
        from solvers.uq_v2 import effective_weights_c1_wor

        w_arr = np.asarray(w, dtype=np.float64)
        w_arr = w_arr / np.sum(w_arr)
        N_hat = np.array([max(float(N) / self.N_ref_, 1e-8)], dtype=np.float64)
        D_hat = max(float(D) / self.D_ref_, 1e-8)
        pools = np.asarray(pool_sizes, dtype=np.float64) if pool_sizes is not None else None

        def _eval_and_grad(h: np.ndarray) -> Tuple[float, np.ndarray]:
            h_s = np.maximum(h, 1e-12)
            x_star = _solve_shared_head_capacity(h_s[None, :], self.c_, self.b_, N_hat, self.H_head_)[0]
            H_eff = min(self.H_head_, 0.99 * float(N_hat[0]))
            L_cap = self.c_ * (x_star ** (-self.b_))
            active = x_star > H_eff * (1.0 + 1e-9)
            # KKT multiplier lam = h_j * c_j * b_j * x_j^{-(b_j+1)} on active set
            lam_vals = h_s * self.c_ * self.b_ * (x_star ** (-(self.b_ + 1.0)))
            lam = float(np.mean(lam_vals[active])) if np.any(active) else 0.0
            nu = np.where(active, x_star / (self.b_ + 1.0), 0.0)
            s_nu = float(np.sum(nu))
            R_bar = float(np.sum(nu * (w_arr / h_s)) / s_nu) if s_nu > 1e-15 else 0.0
            grad_cap = np.where(active, (lam * nu / h_s) * (R_bar - (w_arr / h_s)), 0.0)

            if pools is not None:
                h_tilde, rho = effective_weights_c1_wor(h_s, D, pools, pool_mode="c1_wor", pool_tau=pool_tau)
            else:
                h_tilde, rho = h_s, np.ones(self.K, dtype=np.float64)
            D_eff = np.maximum(D_hat * h_tilde + self.d0_rel, 1e-12)
            L_data = self.A_ * (D_eff ** (-self.a_))
            grad_data = -w_arr * self.a_ * self.A_ * D_hat * rho * (D_eff ** (-self.a_ - 1.0))
            J = float(np.dot(w_arr, L_cap + L_data + self.E_))
            return J, grad_cap + grad_data

        rng = np.random.default_rng(self.seed + 606)
        inits = [np.full(self.K, 1.0 / self.K), np.clip(w_arr + 0.05 / self.K, 1e-4, 1.0)]
        inits[1] /= np.sum(inits[1])
        for _ in range(max(0, n_restarts - 2)):
            inits.append(rng.dirichlet(np.ones(self.K)))

        best_J, best_h = float("inf"), inits[0].copy()
        for h0 in inits:
            h = h0.copy()
            for t in range(steps):
                J, grad = _eval_and_grad(h)
                if J < best_J:
                    best_J, best_h = J, h.copy()
                g_scale = float(np.max(np.abs(grad))) + 1e-12
                eta = lr / np.sqrt(1.0 + 0.05 * t)
                h = h * np.exp(np.clip(-eta * (grad / g_scale), -4.0, 4.0))
                h = np.maximum(h, 1e-4)
                h /= np.sum(h)
        best_h /= np.sum(best_h)
        return {"h_star": best_h, "J": best_J}

