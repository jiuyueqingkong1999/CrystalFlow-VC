"""Core closed-form white-box modules for CrystalFlow-VC.

All estimators enforce strict train-only fitting (zero validation/test leakage):
  - DynWienerBridge: Closed-form Empirical-Bayes spectral Wiener shrinkage + Ridge-r head
    selected via approximate closed-form internal LOO (fixed training SVD basis).
  - DecoupledDEHead: Separate |delta_g| magnitude ranker decoupled from L2 MSE shrinkage.
  - ControlGatedTransport: Zero-target-label lineage transport replacing flat PDC lookup.
  - StatePostHocCalibrator: Non-destructive GeneAffine calibration with split-conformal CI.
  - DoubleLedgerQuarantine: Strict segregation of wet-lab vs synthetic predictions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
from scipy.stats import spearmanr
import torch
from torch.nn.functional import normalize


def _to_tensor(x, device: str | torch.device) -> torch.Tensor:
    if isinstance(x, np.ndarray) and not x.flags.writeable:
        x = x.copy()
    t = torch.as_tensor(x, device=device, dtype=torch.float32)
    if not torch.isfinite(t).all():
        raise ValueError("Input tensor contains NaN or Inf values.")
    return t


def pearson_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ac = a - a.mean(dim=1, keepdim=True)
    bc = b - b.mean(dim=1, keepdim=True)
    den = (ac.norm(dim=1) * bc.norm(dim=1)).clamp_min(1e-12)
    return (ac * bc).sum(dim=1) / den


def pds_from_sim(sim: torch.Tensor) -> float:
    d = sim.diagonal()[:, None]
    rank0 = (sim > d).sum(1) + 0.5 * ((sim == d).sum(1) - 1)
    return float((1.0 - rank0 / max(sim.shape[0] - 1, 1)).mean().item())


def compute_whitening_basis(Y_tr: torch.Tensor, max_rank: int = 128) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Computes train-only SVD whitening basis (V, eigvals, alpha_w) for ChB-CSLS."""
    n = Y_tr.shape[0]
    if n < 2:
        raise ValueError("Need at least 2 training perturbations to compute whitening basis.")
    Yc = Y_tr - Y_tr.mean(0, keepdim=True)
    r_max = min(n - 1, Yc.shape[1], max_rank)
    _, S, Vh = torch.linalg.svd(Yc, full_matrices=False)
    V = Vh[:r_max]
    eigvals = S[:r_max].square()
    s_j = eigvals / float(n)
    alpha_w = float(torch.median(s_j[: min(32, len(s_j))]).clamp_min(1e-6).item())
    return V, eigvals, alpha_w


def chb_csls_pds(
    pred: torch.Tensor,
    target: torch.Tensor,
    V: Optional[torch.Tensor],
    eigvals: Optional[torch.Tensor],
    n_train: int,
    alpha: float = 0.05,
    k: int = 10,
) -> float:
    """Channel-B ridge-whitened CSLS Perturbation Discrimination Score."""
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred={tuple(pred.shape)} vs target={tuple(target.shape)}")
    if pred.shape[0] < 3 or V is None or eigvals is None:
        return float("nan")
    s_j = eigvals / float(max(n_train, 1))
    scale = torch.sqrt(alpha / (s_j + alpha)) - 1.0

    def whiten(A: torch.Tensor) -> torch.Tensor:
        proj = A @ V.T
        return (A + (proj * scale[None, :]) @ V) / np.sqrt(alpha)

    pw = normalize(whiten(pred))
    yw = normalize(whiten(target))
    sw = pw @ yw.T
    kk = min(k, sw.shape[0] - 1)
    rp = sw.topk(kk, dim=1).values.mean(dim=1, keepdim=True)
    rt = sw.topk(kk, dim=0).values.mean(dim=0, keepdim=True)
    return pds_from_sim(2.0 * sw - rp - rt)


def unbiased_energy_distance_sq(X_real: torch.Tensor, X_pred: torch.Tensor) -> float:
    """Unbiased two-sample squared Euclidean Energy Distance between cell clouds."""
    if X_real.ndim != 2 or X_pred.ndim != 2 or X_real.shape[1] != X_pred.shape[1]:
        raise ValueError(f"Expected 2D arrays with equal gene dim, got {tuple(X_real.shape)} vs {tuple(X_pred.shape)}")
    n, m = X_real.shape[0], X_pred.shape[0]
    if n < 2 or m < 2:
        return float("nan")
    d_rp = torch.cdist(X_real, X_pred, p=2.0).mean()
    d_rr = torch.cdist(X_real, X_real, p=2.0)
    d_pp = torch.cdist(X_pred, X_pred, p=2.0)
    return float((2.0 * d_rp - d_rr.sum() / (n * (n - 1)) - d_pp.sum() / (m * (m - 1))).item())


def compute_vcbench_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    V: Optional[torch.Tensor] = None,
    eigvals: Optional[torch.Tensor] = None,
    n_train: int = 1,
    alpha_w: float = 0.05,
    de_score: Optional[np.ndarray] = None,
    de_k: int = 100,
    device: str = "cpu",
) -> dict[str, float]:
    """Perturbation delta evaluation (MSE, MAE, PDCorr, PDS_cos, ChB_CSLS, DEOver, LFC_Sp, DirAgr).

    Note:
      - DEOver is set overlap between top-|delta| genes (using |pred| or optional de_score).
      - LFC_Sp is full-gene Spearman correlation between predicted and true deltas.
      - Passing a separate de_score does not alter pred, so MSE/MAE/PDCorr stay unchanged.
    """
    pred = np.asarray(pred, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    if pred.ndim != 2 or target.ndim != 2 or pred.shape != target.shape:
        raise ValueError(f"Expected matching 2D (N, G) arrays, got pred={pred.shape}, target={target.shape}")
    if pred.shape[0] == 0 or pred.shape[1] == 0:
        raise ValueError("Empty pred/target matrix.")
    if de_score is not None:
        de_score = np.asarray(de_score, dtype=np.float32)
        if de_score.shape != target.shape:
            raise ValueError(f"de_score shape {de_score.shape} != target shape {target.shape}")
    if de_k < 1:
        raise ValueError("de_k must be >= 1.")

    P = _to_tensor(pred, device)
    Y = _to_tensor(target, device)
    mse = float((P - Y).square().mean().item())
    mae = float((P - Y).abs().mean().item())
    pdcorr = float(pearson_rows(P, Y).mean().item())
    pds_cos = pds_from_sim(normalize(P) @ normalize(Y).T) if len(Y) >= 3 else float("nan")
    csls = chb_csls_pds(P, Y, V, eigvals, n_train, alpha=alpha_w) if len(Y) >= 3 else float("nan")

    de_ov, dir_ag, sp_vals, sp_top_vals = [], [], [], []
    k_use = min(de_k, target.shape[1])
    for i in range(len(target)):
        yi = np.asarray(target[i], dtype=np.float64)
        pi = np.asarray(pred[i], dtype=np.float64)
        sc = np.abs(pi) if de_score is None else np.asarray(de_score[i], dtype=np.float64)
        top_y = np.argpartition(-np.abs(yi), k_use - 1)[:k_use]
        top_p = np.argpartition(-sc, k_use - 1)[:k_use]
        de_ov.append(len(set(top_y.tolist()) & set(top_p.tolist())) / float(k_use))
        dir_ag.append(float(np.mean(np.sign(pi[top_y]) == np.sign(yi[top_y]))))
        if np.std(yi) > 1e-12 and np.std(pi) > 1e-12:
            rv = spearmanr(pi, yi).statistic
            if np.isfinite(rv):
                sp_vals.append(float(rv))
        yt, pt = yi[top_y], pi[top_y]
        if len(yt) >= 2 and np.std(yt) > 1e-12 and np.std(pt) > 1e-12:
            rt = spearmanr(pt, yt).statistic
            if np.isfinite(rt):
                sp_top_vals.append(float(rt))
    return dict(
        MSE=mse,
        MAE=mae,
        PDCorr=pdcorr,
        PDS_cos=pds_cos,
        ChB_CSLS=csls,
        DEOver=float(np.mean(de_ov)),
        LFC_Sp=float(np.mean(sp_vals)) if sp_vals else float("nan"),
        Top100_LFC_Sp=float(np.mean(sp_top_vals)) if sp_top_vals else float("nan"),
        DirAgr=float(np.mean(dir_ag)),
    )


def center_and_l2_normalize(x_tr: torch.Tensor, x_te: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Train-only centering and L2 normalization; zero-rows remain strictly zero."""
    tr_nz = x_tr.norm(dim=1) > 1e-8
    mu = x_tr[tr_nz].mean(0) if tr_nz.any() else x_tr.mean(0)
    xo = torch.where(tr_nz[:, None], x_tr - mu[None, :], torch.zeros_like(x_tr))
    te_nz = x_te.norm(dim=1) > 1e-8
    qo = torch.where(te_nz[:, None], x_te - mu[None, :], torch.zeros_like(x_te))
    return normalize(xo, dim=1, eps=1e-8), normalize(qo, dim=1, eps=1e-8)


def centered_tanimoto_kernel(x_tr: torch.Tensor, x_te: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Binary Tanimoto kernel centered strictly using training statistics."""
    itr = x_tr @ x_tr.T
    st = x_tr.sum(1, keepdim=True)
    Kt_tr = itr / (st + st.T - itr).clamp_min(1e-8)
    ite = x_te @ x_tr.T
    sq = x_te.sum(1, keepdim=True)
    Kt_te = ite / (sq + st.T - ite).clamp_min(1e-8)
    mk = Kt_tr.mean(0, keepdim=True)
    ma = Kt_tr.mean()
    return Kt_tr - mk - mk.T + ma, Kt_te - mk - Kt_te.mean(1, keepdim=True) + ma


@dataclass
class DynWienerResult:
    pred_dw: torch.Tensor
    pred_r32: torch.Tensor
    loo_dw: torch.Tensor
    internal_loo_mse: float
    best_lam: float
    d_eff: float
    V: torch.Tensor
    eigvals: torch.Tensor
    alpha_w: float


class DynWienerBridge:
    """Closed-form Empirical-Bayes spectral Wiener bridge.

    Hyperparameter lambda is selected strictly on the training split using an
    approximate closed-form internal LOO score computed under the fixed training
    SVD basis (no validation or test labels are accessed).
    """

    def __init__(
        self,
        lam_grid: Iterable[float] = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0),
        max_rank: int = 192,
        ridge_rank: int = 32,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ) -> None:
        self.lam_grid = tuple(float(x) for x in lam_grid)
        if not self.lam_grid or any(x <= 0.0 for x in self.lam_grid):
            raise ValueError("lam_grid must be a non-empty sequence of positive floats.")
        if max_rank < 1 or ridge_rank < 1:
            raise ValueError("max_rank and ridge_rank must be >= 1.")
        self.max_rank = int(max_rank)
        self.ridge_rank = int(ridge_rank)
        self.device = device

    @torch.no_grad()
    def fit_predict(
        self,
        K_tr: torch.Tensor,
        K_te: torch.Tensor,
        Y_tr: torch.Tensor,
        select_mode: str = "dw",
    ) -> DynWienerResult:
        if select_mode not in ("dw", "r"):
            raise ValueError("select_mode must be 'dw' or 'r'.")
        K_tr = _to_tensor(K_tr, self.device)
        K_te = _to_tensor(K_te, self.device)
        Y_tr = _to_tensor(Y_tr, self.device)
        n = K_tr.shape[0]
        if n < 3:
            raise ValueError(f"DynWienerBridge requires n_train >= 3, got {n}.")
        if K_tr.shape != (n, n) or K_te.ndim != 2 or K_te.shape[1] != n or Y_tr.shape[0] != n:
            raise ValueError(f"Shape mismatch: K_tr={tuple(K_tr.shape)}, K_te={tuple(K_te.shape)}, Y_tr={tuple(Y_tr.shape)}")

        mu = Y_tr.mean(0, keepdim=True)
        Yc = Y_tr - mu
        r_max = min(n - 1, Yc.shape[1], self.max_rank)
        _, S, Vh = torch.linalg.svd(Yc, full_matrices=False)
        V = Vh[:r_max]
        eigvals = S[:r_max].square()
        C = Yc @ V.T
        s_j = eigvals / float(n)
        alpha_w = float(torch.median(s_j[: min(32, len(s_j))]).clamp_min(1e-6).item())

        best: Optional[tuple[float, DynWienerResult]] = None
        eye_n = torch.eye(n, device=self.device, dtype=torch.float32)
        for lam in self.lam_grid:
            Kr = K_tr.clone()
            Kr.diagonal().add_(lam)
            L_mat = torch.linalg.cholesky(Kr)
            w = torch.cholesky_solve(K_te.T, L_mat).T
            M = torch.cholesky_solve(eye_n, L_mat)
            m_diag = M.diagonal().clamp_min(1e-8)
            C_loo = C - (M @ C) / m_diag[:, None]

            g_raw = ((C_loo * C).sum(0) / (C_loo.square().sum(0) + 1e-12)).clamp(0.0, 1.0)
            clc = C_loo - C_loo.mean(0, keepdim=True)
            cc = C - C.mean(0, keepdim=True)
            r_j = ((clc * cc).sum(0) / (clc.norm(dim=0) * cc.norm(dim=0)).clamp_min(1e-12)).clamp(-0.999, 0.999)
            t2_j = (n - 2.0) * r_j.square() / (1.0 - r_j.square())
            g_eb = g_raw * (1.0 - 1.0 / t2_j.clamp_min(1e-8)).clamp(0.0, 1.0)

            C_hat = w @ C
            pred_dw = mu + (C_hat * g_eb[None, :]) @ V
            loo_dw = mu + (C_loo * g_eb[None, :]) @ V
            r_k = min(self.ridge_rank, r_max)
            pred_r32 = mu + C_hat[:, :r_k] @ V[:r_k]
            loo_r32 = mu + C_loo[:, :r_k] @ V[:r_k]

            score = float(((loo_dw if select_mode == "dw" else loo_r32) - Y_tr).square().mean().item())
            res = DynWienerResult(
                pred_dw=pred_dw,
                pred_r32=pred_r32,
                loo_dw=loo_dw,
                internal_loo_mse=score,
                best_lam=float(lam),
                d_eff=float(g_eb.sum().item()),
                V=V,
                eigvals=eigvals,
                alpha_w=alpha_w,
            )
            if best is None or score < best[0]:
                best = (score, res)
        assert best is not None
        return best[1]


class DecoupledDEHead:
    """Decoupled |delta_g| breadth ranker preventing L2 MSE-vs-DEOver collapse."""

    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu") -> None:
        self.device = device

    @torch.no_grad()
    def fit_predict(self, K_tr: torch.Tensor, K_te: torch.Tensor, Y_tr: torch.Tensor, lam: float) -> torch.Tensor:
        if lam <= 0.0:
            raise ValueError("lam must be > 0.")
        K_tr = _to_tensor(K_tr, self.device)
        K_te = _to_tensor(K_te, self.device)
        Ya = _to_tensor(Y_tr, self.device).abs()
        mu_a = Ya.mean(0, keepdim=True)
        Kr = K_tr.clone()
        Kr.diagonal().add_(lam)
        L_mat = torch.linalg.cholesky(Kr)
        w = torch.cholesky_solve(K_te.T, L_mat).T
        return mu_a + w @ (Ya - mu_a)


class ControlGatedTransport:
    """Zero-target-label lineage transport replacing flat PDC mean lookup."""

    def __init__(self, lam_grid: Iterable[float] = (0.1, 0.5, 1.0, 2.0, 5.0)) -> None:
        self.lam_grid = tuple(float(x) for x in lam_grid)
        if not self.lam_grid or any(x <= 0.0 for x in self.lam_grid):
            raise ValueError("lam_grid must contain positive floats.")

    def fit_predict(self, C_tr: np.ndarray, D_tr: np.ndarray, c_te: np.ndarray) -> np.ndarray:
        if C_tr.shape != D_tr.shape or C_tr.ndim != 2 or C_tr.shape[0] < 2:
            raise ValueError(f"Expected 2D (N>=2, G) matching C_tr and D_tr, got {C_tr.shape} vs {D_tr.shape}")
        if c_te.shape != (C_tr.shape[1],):
            raise ValueError(f"c_te shape {c_te.shape} != ({C_tr.shape[1]},)")

        c_mu = C_tr.mean(axis=0, keepdims=True)
        Ct = C_tr - c_mu
        cq = c_te - c_mu[0]
        K_c = Ct @ Ct.T
        scale_k = float(np.median(np.diag(K_c)) + 1e-8)
        K_c = K_c / scale_k
        kq = (Ct @ cq) / scale_k

        d_mu = D_tr.mean(axis=0)
        Dc = D_tr - d_mu[None, :]
        best_l = (1e18, 1.0)
        n = len(C_tr)
        for lam in self.lam_grid:
            inv = np.linalg.inv(K_c + lam * np.eye(n))
            loo_err = float(np.mean(((inv @ Dc) / np.diag(inv)[:, None]) ** 2))
            if loo_err < best_l[0]:
                best_l = (loo_err, lam)
        w = kq @ np.linalg.inv(K_c + best_l[1] * np.eye(n))
        return (d_mu + w @ Dc).astype(np.float32)


class StatePostHocCalibrator:
    """Non-destructive GeneAffine calibrator with strictly separated split-conformal CI."""

    def __init__(self, ridge: float = 1e-2) -> None:
        if ridge < 0.0:
            raise ValueError("ridge must be >= 0.")
        self.ridge = float(ridge)
        self.a_: Optional[np.ndarray] = None
        self.b_: Optional[np.ndarray] = None
        self.global_scale_: float = 1.0
        self.conformal_q_: Optional[np.ndarray] = None

    def fit_gene_affine(self, P_tr: np.ndarray, Y_tr: np.ndarray) -> "StatePostHocCalibrator":
        """Fits per-gene affine shrinkage Y ~ a_g * P + b_g toward global slope."""
        P_tr = np.asarray(P_tr, dtype=np.float32)
        Y_tr = np.asarray(Y_tr, dtype=np.float32)
        if P_tr.shape != Y_tr.shape or P_tr.ndim != 2 or P_tr.shape[0] < 2:
            raise ValueError(f"Invalid shapes for fit_gene_affine: {P_tr.shape}, {Y_tr.shape}")
        mu_p = P_tr.mean(axis=0)
        mu_y = Y_tr.mean(axis=0)
        Pc = P_tr - mu_p[None, :]
        Yc = Y_tr - mu_y[None, :]
        a_glob = float(np.clip((Pc * Yc).sum() / (np.square(Pc).sum() + 1e-12), 0.2, 1.5))
        self.global_scale_ = a_glob
        num = (Pc * Yc).sum(axis=0) + self.ridge * a_glob
        den = np.square(Pc).sum(axis=0) + self.ridge
        slope = np.where(den > 1e-12, num / np.maximum(den, 1e-12), a_glob)
        self.a_ = np.clip(slope, 0.2, 1.5).astype(np.float32)
        self.b_ = (mu_y - self.a_ * mu_p).astype(np.float32)
        self.conformal_q_ = None
        return self

    def calibrate_conformal(self, P_cal: np.ndarray, Y_cal: np.ndarray, alpha: float = 0.05) -> np.ndarray:
        """Computes exact finite-sample split-conformal half-widths on a held-out calibration set.

        Returns the exact k-th smallest residual per gene (1-indexed k = ceil((1 - alpha) * (n + 1))).
        """
        if self.a_ is None or self.b_ is None:
            raise RuntimeError("Call fit_gene_affine() on a separate proper training split first.")
        P_cal = np.asarray(P_cal, dtype=np.float32)
        Y_cal = np.asarray(Y_cal, dtype=np.float32)
        if P_cal.shape != Y_cal.shape or P_cal.ndim != 2 or P_cal.shape[0] < 1:
            raise ValueError(f"Invalid calibration shapes: {P_cal.shape}, {Y_cal.shape}")
        resid = np.abs(self.predict(P_cal) - Y_cal)
        n = resid.shape[0]
        k = int(np.ceil((1.0 - alpha) * (n + 1)))
        if k > n:
            q = np.full(resid.shape[1], np.inf, dtype=np.float32)
        else:
            q = np.partition(resid, k - 1, axis=0)[k - 1].astype(np.float32)
        self.conformal_q_ = q
        return q

    def fit_split_conformal(
        self,
        P_all: np.ndarray,
        Y_all: np.ndarray,
        cal_frac: float = 0.25,
        alpha: float = 0.05,
        seed: int = 42,
    ) -> "StatePostHocCalibrator":
        """Convenience wrapper splitting training data into disjoint proper-train and calibration sets."""
        n = len(P_all)
        n_cal = max(20, int(round(n * cal_frac)))
        if n_cal >= n - 2:
            raise ValueError(f"Need more samples for split conformal (n={n}, n_cal={n_cal}).")
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        cal_idx, fit_idx = perm[:n_cal], perm[n_cal:]
        self.fit_gene_affine(P_all[fit_idx], Y_all[fit_idx])
        self.calibrate_conformal(P_all[cal_idx], Y_all[cal_idx], alpha=alpha)
        return self

    def predict(self, P: np.ndarray) -> np.ndarray:
        if self.a_ is None or self.b_ is None:
            raise RuntimeError("Calibrator is not fitted.")
        return np.asarray(P, dtype=np.float32) * self.a_[None, :] + self.b_[None, :]


class DoubleLedgerQuarantine:
    """Strictly segregates verified wet-lab records from model-generated predictions."""

    def __init__(self) -> None:
        self.wet_ledger: dict[str, np.ndarray] = {}
        self.synthetic_ledger: dict[str, np.ndarray] = {}

    def record_wet_lab(self, pert_id: str, delta: np.ndarray) -> None:
        self.wet_ledger[str(pert_id)] = np.asarray(delta, dtype=np.float32).copy()

    def record_synthetic(self, pert_id: str, delta: np.ndarray) -> None:
        self.synthetic_ledger[str(pert_id)] = np.asarray(delta, dtype=np.float32).copy()

    def training_snapshot(self) -> tuple[list[str], np.ndarray]:
        """Returns ONLY verified wet-lab observations for model refitting."""
        if not self.wet_ledger:
            raise ValueError("Wet-lab ledger is empty; cannot construct training snapshot.")
        keys = sorted(self.wet_ledger.keys())
        return keys, np.stack([self.wet_ledger[k] for k in keys], axis=0)
