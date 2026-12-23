"""Drop-in zero-invasive VCBench model: CrystalFlowWhiteBox v1.2 (PerturbationModel).

Supports ALL 4 official VCBench benchmark tracks (Genetic, Chemical, Patient, Context):
  1. Per-covariate closed-form Empirical-Bayes spectral Wiener / Ridge-r estimation
     strictly on `datamodule.train_dataset` (zero `drop_last` sample loss, zero
     validation/test leakage).
  2. Automatic multi-modality support: `gene` (`gene_pt`), `drug` (`drug_pt` with
     padding-safe binary Tanimoto), and `env` (`env_pt`, e.g., Kang2018 IFN-beta).
  3. Unseen Cell-Line / Unseen Donor `ControlGatedTransport` (closed-form internal-LOO
     kernel ridge transport across training biological covariates' control centroids,
     supporting Kang2018 Patient & McFarland2020 Context tracks).
  4. Physical Zero-Inflated Hurdle Transport (`x_ctrl -> x_pred in [0, 14]`):
     preserves biological dropout zeros on small/moderate shifts while approximately
     preserving the expected expression shift (`mu_0 + delta`) under matched control
     statistics, fixed delta, uniform hash activation, and unclipped interior values,
     mitigating spurious Wilcoxon tie-break false positives under official `cell_eval` (`pdex`).
  5. Full official `PerturbationModel` contract (`forward`, `training_step`,
     `validation_step`, `predict`, bit-exact `on_save_checkpoint`/`on_load_checkpoint`).
"""
from __future__ import annotations

from typing import Any

import lightning as L
import numpy as np
import torch
import torch.nn as nn
from torch.nn.functional import normalize

try:
    from .base import PerturbationModel
except ImportError:  # pragma: no cover - allows standalone import when VCBench is on sys.path
    from VCBench.modelcore.models.base import PerturbationModel


def _fit_wiener_or_ridge(
    K_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    use_wiener: bool,
    spectral_rank: int,
    max_rank: int,
    lam_grid: tuple[float, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fits closed-form kernel weights via approximate internal LOO under fixed SVD basis."""
    dev = Y_tr.device
    n = K_tr.size(0)
    mu_y = Y_tr.mean(0, keepdim=True)
    if n < 3:
        return mu_y, torch.zeros((n, Y_tr.size(1)), device=dev, dtype=torch.float32)

    Yc = Y_tr - mu_y
    r_max = min(n - 1, Yc.size(1), max_rank)
    _, _, Vh = torch.linalg.svd(Yc, full_matrices=False)
    V = Vh[:r_max]
    C = Yc @ V.T
    eye_n = torch.eye(n, device=dev, dtype=torch.float32)

    best: tuple[float, torch.Tensor] | None = None
    for lam in lam_grid:
        Kr = K_tr.clone()
        Kr.diagonal().add_(lam)
        L_mat = torch.linalg.cholesky(Kr)
        M = torch.cholesky_solve(eye_n, L_mat)
        md = M.diagonal().clamp_min(1e-8)
        C_loo = C - (M @ C) / md[:, None]
        if use_wiener:
            g_raw = ((C_loo * C).sum(0) / (C_loo.square().sum(0) + 1e-12)).clamp(0.0, 1.0)
            clc = C_loo - C_loo.mean(0, keepdim=True)
            cc = C - C.mean(0, keepdim=True)
            rj = ((clc * cc).sum(0) / (clc.norm(dim=0) * cc.norm(dim=0)).clamp_min(1e-12)).clamp(-0.999, 0.999)
            t2 = (n - 2.0) * rj.square() / (1.0 - rj.square())
            g_w = g_raw * (1.0 - 1.0 / t2.clamp_min(1e-8)).clamp(0.0, 1.0)
            loo_p = mu_y + (C_loo * g_w[None, :]) @ V
        else:
            rk = min(spectral_rank, r_max)
            g_w = torch.zeros(r_max, device=dev, dtype=torch.float32)
            g_w[:rk] = 1.0
            loo_p = mu_y + C_loo[:, :rk] @ V[:rk]
        err = float((loo_p - Y_tr).square().mean().item())
        if best is None or err < best[0]:
            alpha_mat = torch.cholesky_solve(C * g_w[None, :], L_mat) @ V
            best = (err, alpha_mat)
    assert best is not None
    return mu_y, best[1]


def _fit_control_gated_transport(
    C_tr: np.ndarray,
    D_tr: np.ndarray,
    lam_grid: tuple[float, ...] = (0.25, 1.0, 2.5, 6.0, 15.0, 40.0),
) -> dict[str, torch.Tensor]:
    """Closed-form train-only LOO kernel ridge mapping control baseline -> perturbation delta."""
    n = C_tr.shape[0]
    c_mu = C_tr.mean(axis=0, keepdims=True).astype(np.float32)
    d_mu = D_tr.mean(axis=0).astype(np.float32)
    if n < 3:
        return {
            "c_mu": torch.tensor(c_mu[0], dtype=torch.float32),
            "d_mu": torch.tensor(d_mu, dtype=torch.float32),
            "Ct": torch.zeros((0, C_tr.shape[1]), dtype=torch.float32),
            "W_d": torch.zeros((0, D_tr.shape[1]), dtype=torch.float32),
            "scale_k": torch.tensor(1.0, dtype=torch.float32),
            "max_k_norm": torch.tensor(1.0, dtype=torch.float32),
        }

    Ct = (C_tr - c_mu).astype(np.float64)
    Dc = (D_tr - d_mu[None, :]).astype(np.float64)
    K_c = Ct @ Ct.T
    scale_k = float(np.median(np.diag(K_c)) + 1e-8)
    K_c = K_c / scale_k
    max_k_norm = float(np.max(np.linalg.norm(K_c, axis=1))) * 3.0 + 1e-6

    # Compare against flat-mean null (d_mu alone) so noisy small-N transport never hurts MSE!
    null_err = float(np.mean(Dc ** 2))
    best_err = null_err * 0.995
    best_W: np.ndarray | None = None
    eye_n = np.eye(n, dtype=np.float64)
    for lam in lam_grid:
        inv_k = np.linalg.inv(K_c + lam * eye_n)
        diag_inv = np.maximum(np.diag(inv_k), 1e-8)
        loo_resid = (inv_k @ Dc) / diag_inv[:, None]
        loo_err = float(np.mean(loo_resid ** 2))
        if loo_err < best_err:
            best_err = loo_err
            best_W = inv_k @ Dc

    if best_W is None:
        return {
            "c_mu": torch.tensor(c_mu[0], dtype=torch.float32),
            "d_mu": torch.tensor(d_mu, dtype=torch.float32),
            "Ct": torch.zeros((0, C_tr.shape[1]), dtype=torch.float32),
            "W_d": torch.zeros((0, D_tr.shape[1]), dtype=torch.float32),
            "scale_k": torch.tensor(scale_k, dtype=torch.float32),
            "max_k_norm": torch.tensor(max_k_norm, dtype=torch.float32),
        }
    return {
        "c_mu": torch.tensor(c_mu[0], dtype=torch.float32),
        "d_mu": torch.tensor(d_mu, dtype=torch.float32),
        "Ct": torch.tensor(Ct, dtype=torch.float32),
        "W_d": torch.tensor(best_W, dtype=torch.float32),
        "scale_k": torch.tensor(scale_k, dtype=torch.float32),
        "max_k_norm": torch.tensor(max_k_norm, dtype=torch.float32),
    }


def _vec_key(vec_np: np.ndarray) -> bytes:
    return np.round(vec_np.astype(np.float32), 4).tobytes()


class CrystalFlowWhiteBox(PerturbationModel):
    """Per-covariate & Control-Gated closed-form white-box perturbation model for VCBench."""

    def __init__(
        self,
        spectral_rank: int = 32,
        max_rank: int = 192,
        use_wiener: bool = True,
        use_tanimoto_for_drugs: bool = True,
        use_hurdle_transport: bool = True,
        hurdle_min_expr: float = 0.25,
        transport_mode: str = "auto",
        lam_grid: tuple[float, ...] = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0),
        use_mask: bool = False,
        use_control_mask: bool = False,
        use_cell_emb: bool = False,
        lr: float = 1e-3,
        wd: float = 0.0,
        datamodule: L.LightningDataModule | None = None,
        **kwargs,
    ) -> None:
        if use_cell_emb:
            raise NotImplementedError("CrystalFlowWhiteBox operates in expression space (use_cell_emb=False).")
        if use_mask:
            raise NotImplementedError("CrystalFlowWhiteBox does not support masked loss (use_mask=False).")
        if use_control_mask:
            raise NotImplementedError("CrystalFlowWhiteBox does not support control masking (use_control_mask=False).")
        if transport_mode not in ("auto", "per_cov", "cgt_unseen_context"):
            raise ValueError(f"Unsupported transport_mode={transport_mode!r}; expected 'auto', 'per_cov', or 'cgt_unseen_context'.")
        if datamodule is not None and getattr(datamodule, "sample_mode", "cell") != "cell":
            raise NotImplementedError("CrystalFlowWhiteBox requires sample_mode='cell'.")

        super().__init__(
            datamodule=datamodule,
            lr=lr,
            wd=wd,
            use_mask=use_mask,
            use_control_mask=use_control_mask,
            **kwargs,
        )
        self.spectral_rank = int(spectral_rank)
        self.max_rank = int(max_rank)
        self.use_wiener = bool(use_wiener)
        self.use_tanimoto_for_drugs = bool(use_tanimoto_for_drugs)
        self.use_hurdle_transport = bool(use_hurdle_transport)
        self.hurdle_min_expr = float(hurdle_min_expr)
        self.transport_mode_cfg = str(transport_mode)
        self.lam_grid = tuple(float(x) for x in lam_grid)
        self.use_cell_emb = bool(use_cell_emb)
        self.save_hyperparameters(ignore=["datamodule"])

        self._dm_ref = datamodule
        self._dummy = nn.Parameter(torch.zeros(1))
        self._fitted: bool = False
        self._cov_models: dict[str, dict[str, Any]] = {}
        self._cov_order: list[str] = []
        self._cov_ctrl_centroids: torch.Tensor | None = None
        self._cov_ctrl_stats: dict[str, dict[str, torch.Tensor]] = {}
        self._global_ctrl_stats: dict[str, torch.Tensor] | None = None
        self._active_cov_keys: list[str] = []
        self._cov_ref_vecs: torch.Tensor | None = None
        self._modality: str = "gene"
        self._default_cov: str = "__global__"
        self._transport_mode: str = "per_cov"  # "per_cov" or "cgt_unseen_context"
        self._cgt_models: dict[bytes, dict[str, torch.Tensor]] = {}
        self._cgt_global_fallback: dict[str, Any] | None = None
        self._env_ctrl_key: bytes | None = None

    def configure_optimizers(self):
        """Zero-validation-safe optimizer configuration (never requires val_loss)."""
        opt = torch.optim.SGD([self._dummy], lr=0.0)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1000, gamma=1.0)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "epoch"}}

    def _get_dataset(self):
        dm = getattr(self.trainer, "datamodule", None) if getattr(self, "_trainer", None) is not None else None
        if dm is None:
            dm = self._dm_ref
        if dm is None or not hasattr(dm, "train_dataset"):
            raise RuntimeError("CrystalFlowWhiteBox requires a setup PertDataModule with train_dataset.")
        return dm.train_dataset

    @staticmethod
    def _compute_ctrl_stats(X_ctrl: np.ndarray) -> dict[str, torch.Tensor]:
        X_pos = np.maximum(X_ctrl.astype(np.float32), 0.0)
        mu0 = X_pos.mean(axis=0)
        nz = X_pos > 0.0
        p_nz = nz.mean(axis=0).astype(np.float32)
        nz_sum = np.where(nz, X_pos, 0.0).sum(axis=0)
        nz_cnt = np.maximum(nz.sum(axis=0), 1.0)
        mu_nz = np.where(p_nz > 1e-4, nz_sum / nz_cnt, 1.0).astype(np.float32)
        return {
            "mu0": torch.tensor(mu0, dtype=torch.float32),
            "p_nz": torch.tensor(p_nz, dtype=torch.float32),
            "mu_nz": torch.tensor(mu_nz, dtype=torch.float32),
        }

    def _resolve_cov_labels(self, obs_df, cov_keys: list[str]) -> np.ndarray:
        if not cov_keys:
            return np.full(len(obs_df), "__global__", dtype=object)
        valid_keys = [k for k in cov_keys if k in obs_df.columns]
        if not valid_keys:
            return np.full(len(obs_df), "__global__", dtype=object)
        if valid_keys == ["split_category"]:
            for bio_col in ("cell_line", "cell_cluster", "celltype"):
                if bio_col in obs_df.columns:
                    return obs_df[bio_col].astype(str).to_numpy()
            return np.full(len(obs_df), "__global__", dtype=object)
        merged = obs_df[valid_keys[0]].astype(str)
        for k in valid_keys[1:]:
            merged = merged + "<>" + obs_df[k].astype(str)
        return merged.to_numpy()

    def _fit_one_covariate(
        self,
        X_pert: np.ndarray,
        ctrl_mean: np.ndarray,
        pert_strs: np.ndarray,
        emb_map: dict[str, Any],
        modality: str,
        comb_delim: str,
        dev: torch.device,
    ) -> dict[str, Any]:
        """Fits single-perturbation kernel + optional 2-pert epistasis on one covariate."""
        singles_delta: dict[str, np.ndarray] = {}
        combos_delta: dict[tuple[str, str], np.ndarray] = {}
        for p in sorted(np.unique(pert_strs)):
            if not p or p == "control" or p == "nan":
                continue
            m = pert_strs == p
            delta = X_pert[m].mean(axis=0) - ctrl_mean
            toks = tuple(sorted(t for t in str(p).split(comb_delim) if t and t != "ctrl"))
            if len(toks) == 1:
                singles_delta[toks[0]] = delta
            elif len(toks) == 2:
                combos_delta[toks] = delta

        single_names = [g for g in sorted(singles_delta.keys()) if g in emb_map]
        if not single_names:
            raise ValueError("No training perturbations matched the transform embedding map.")
        X_tr = torch.tensor(np.stack([np.asarray(emb_map[g], dtype=np.float32) for g in single_names]), device=dev)
        Y_tr = torch.tensor(np.stack([singles_delta[g] for g in single_names]), device=dev)

        use_tan = (
            (modality == "drug")
            and self.use_tanimoto_for_drugs
            and bool(((X_tr == 0) | (X_tr == 1)).all().item())
        )
        if use_tan:
            itr = X_tr @ X_tr.T
            st = X_tr.sum(1, keepdim=True)
            K_tr = itr / (st + st.T - itr).clamp_min(1e-8)
            mk, ma = K_tr.mean(0, keepdim=True), K_tr.mean()
            K_tr = K_tr - mk - mk.T + ma
            feat_ref = {"X_tr": X_tr, "st": st, "mk": mk, "ma": ma}
        else:
            mu_x = X_tr.mean(0, keepdim=True)
            Xn = normalize(X_tr - mu_x, dim=1, eps=1e-8)
            K_tr = Xn @ Xn.T
            feat_ref = {"Xn": Xn, "mu_x": mu_x}

        use_w = self.use_wiener and not (len(combos_delta) > 0 and len(single_names) < 100)
        mu_y, alpha_mat = _fit_wiener_or_ridge(
            K_tr, Y_tr, use_wiener=use_w, spectral_rank=self.spectral_rank, max_rank=self.max_rank, lam_grid=self.lam_grid
        )

        # Damped additive epistasis + separate unseen-partner calibration for 2-gene combinations (strictly train-only!)
        alpha_c = 1.0
        alpha_unseen = 1.0
        b_c = torch.zeros(Y_tr.size(1), device=dev, dtype=torch.float32)
        combo_lookup: dict[bytes, torch.Tensor] = {}
        if combos_delta:
            valid_c = [k for k in sorted(combos_delta.keys()) if k[0] in singles_delta and k[1] in singles_delta]
            if len(valid_c) >= 5:
                Yc = np.stack([combos_delta[k] for k in valid_c])
                Ac = np.stack([singles_delta[k[0]] + singles_delta[k[1]] for k in valid_c])
                alpha_c = float(np.clip((Ac * Yc).sum() / (np.square(Ac).sum() + 1e-12), 0.1, 1.5))
                b_c = torch.tensor((Yc - alpha_c * Ac).mean(0), device=dev, dtype=torch.float32)
                # Square-root damping heuristic for combo_seen1: when alpha_c < 1, soften damping on the
                # kernel-predicted unseen partner (which is already shrunk) without clipping when alpha_c >= 1.
                alpha_unseen = float(np.sqrt(alpha_c)) if alpha_c < 1.0 else float(alpha_c)
            for (g1, g2), d_vec in combos_delta.items():
                if g1 in emb_map and g2 in emb_map:
                    e_sum = np.asarray(emb_map[g1], dtype=np.float32) + np.asarray(emb_map[g2], dtype=np.float32)
                    combo_lookup[_vec_key(e_sum)] = torch.tensor(d_vec, device=dev, dtype=torch.float32)

        single_lookup = {
            _vec_key(np.asarray(emb_map[g], dtype=np.float32)): torch.tensor(singles_delta[g], device=dev, dtype=torch.float32)
            for g in single_names
        }
        return {
            "use_tan": use_tan,
            "feat_ref": feat_ref,
            "mu_y": mu_y,
            "alpha_mat": alpha_mat,
            "single_lookup": single_lookup,
            "combo_lookup": combo_lookup,
            "alpha_c": alpha_c,
            "alpha_unseen": alpha_unseen,
            "b_c": b_c,
        }

    @torch.no_grad()
    def fit_from_dataset(self) -> None:
        if self._fitted:
            return
        ds = self._get_dataset()
        dev = self._dummy.device
        tr = ds.transform
        comb_delim = getattr(tr, "comb_delim", "+")

        # Identify perturbation modality cleanly across gene / drug / env
        d_col = getattr(ds, "drug_key", "drug_pt")
        g_col = getattr(ds, "gene_key", "gene_pt")
        e_col = getattr(ds, "env_key", "env_pt")
        d_vals = ds.pert_obs[d_col].astype(str).to_numpy() if d_col and d_col in ds.pert_obs.columns else np.full(len(ds.pert_obs), "")
        g_vals = ds.pert_obs[g_col].astype(str).to_numpy() if g_col and g_col in ds.pert_obs.columns else np.full(len(ds.pert_obs), "")
        e_vals = ds.pert_obs[e_col].astype(str).to_numpy() if e_col and e_col in ds.pert_obs.columns else np.full(len(ds.pert_obs), "")

        def _count_active(vals):
            return int(np.sum((vals != "") & (vals != "nan") & (vals != "control")))

        n_drug, n_gene, n_env = _count_active(d_vals), _count_active(g_vals), _count_active(e_vals)
        active_mods = sum(int(x > 0) for x in (n_drug, n_gene, n_env))
        if active_mods > 1:
            raise NotImplementedError("Mixed multi-modality training datasets in one split are not yet supported.")

        self._env_ctrl_key = None
        if n_drug > 0:
            self._modality = "drug"
            pert_strs = d_vals
            emb_map = tr.drug_map
        elif n_env > 0:
            self._modality = "env"
            pert_strs = e_vals
            emb_map = {str(k): np.asarray(v, dtype=np.float32) for k, v in tr.env_map.items()}
            for ck in ("", "control", "ctrl"):
                if ck in emb_map:
                    self._env_ctrl_key = _vec_key(emb_map[ck])
                    break
        else:
            self._modality = "gene"
            pert_strs = g_vals
            emb_map = tr.gene_map

        if not np.isfinite(ds.X_pert).all() or not np.isfinite(ds.X_ctrl).all():
            raise ValueError("CrystalFlowWhiteBox requires finite expression matrices in train_dataset.")

        cov_keys = list(getattr(ds, "cov_keys", []) or [])
        pert_covs = self._resolve_cov_labels(ds.pert_obs, cov_keys)
        ctrl_covs = self._resolve_cov_labels(ds.control_obs, cov_keys)
        global_ctrl_mean = ds.X_ctrl.mean(axis=0).astype(np.float32)
        self._global_ctrl_stats = self._compute_ctrl_stats(ds.X_ctrl)

        uniq_perts = sorted(p for p in np.unique(pert_strs) if p and p != "control" and p != "nan")
        cov_list = sorted(np.unique(pert_covs))

        # Regime selection: explicit override via `transport_mode`, or train-only heuristic in `auto` mode.
        #   - Many biological covariates (e.g. McFarland 150 lines x 3 drugs) OR few perturbations across >=3 donors
        #     (e.g. Kang2018 3 donors x IFNB) -> ControlGatedTransport (Context/Patient tracks)
        #   - Few biological covariates with rich perturbation space (Norman, Replogle, SciPlex3) -> Per-Covariate Kernel
        if self.transport_mode_cfg == "auto":
            use_cgt_mode = (len(cov_list) >= 3) and ((len(cov_list) > 10) or (len(uniq_perts) < 5))
        else:
            use_cgt_mode = self.transport_mode_cfg == "cgt_unseen_context"

        self._cov_models = {}
        self._cov_order = []
        self._cov_ctrl_stats = {}
        self._cgt_models = {}
        self._cgt_global_fallback = None
        centroids = []

        if use_cgt_mode:
            self._transport_mode = "cgt_unseen_context"
            # Compute per-covariate control centroids
            cov_c_mean: dict[str, np.ndarray] = {}
            for cov in cov_list:
                m_c = ctrl_covs == cov
                cov_c_mean[str(cov)] = ds.X_ctrl[m_c].mean(axis=0).astype(np.float32) if m_c.any() else global_ctrl_mean
                self._cov_order.append(str(cov))
                centroids.append(cov_c_mean[str(cov)])
            self._cov_ctrl_centroids = torch.tensor(np.stack(centroids, axis=0), device=dev, dtype=torch.float32)

            # Fit ControlGatedTransport for each seen perturbation across all training covariates containing it
            for p in uniq_perts:
                if p not in emb_map:
                    continue
                c_list, d_list = [], []
                m_p_all = pert_strs == p
                for cov in cov_list:
                    m_cp = m_p_all & (pert_covs == cov)
                    if int(np.sum(m_cp)) < 2:
                        continue
                    c_mu_i = cov_c_mean[str(cov)]
                    c_list.append(c_mu_i)
                    d_list.append(ds.X_pert[m_cp].mean(axis=0).astype(np.float32) - c_mu_i)
                if c_list:
                    cgt = _fit_control_gated_transport(np.stack(c_list, axis=0), np.stack(d_list, axis=0))
                    self._cgt_models[_vec_key(np.asarray(emb_map[p], dtype=np.float32))] = {
                        k: v.to(dev) for k, v in cgt.items()
                    }
            # Global perturbation fallback in case an unseen perturbation ever appears in a multi-context test split
            if len(uniq_perts) >= 3 and any(p in emb_map for p in uniq_perts):
                self._cgt_global_fallback = self._fit_one_covariate(
                    ds.X_pert, global_ctrl_mean, pert_strs, emb_map, self._modality, comb_delim, dev
                )
        else:
            self._transport_mode = "per_cov"
            for cov in cov_list:
                m_p = pert_covs == cov
                m_c = ctrl_covs == cov
                c_sub = ds.X_ctrl[m_c] if m_c.any() else ds.X_ctrl
                c_mu = c_sub.mean(axis=0).astype(np.float32)
                self._cov_models[str(cov)] = self._fit_one_covariate(
                    ds.X_pert[m_p], c_mu, pert_strs[m_p], emb_map, self._modality, comb_delim, dev
                )
                self._cov_ctrl_stats[str(cov)] = {k: v.to(dev) for k, v in self._compute_ctrl_stats(c_sub).items()}
                self._cov_order.append(str(cov))
                centroids.append(c_mu)
            self._cov_ctrl_centroids = torch.tensor(np.stack(centroids, axis=0), device=dev, dtype=torch.float32)

        self._default_cov = self._cov_order[0]
        self._active_cov_keys = []
        self._cov_ref_vecs = None
        cov_maps = getattr(tr, "cov_maps", None)
        if cov_maps and cov_keys and cov_keys != ["split_category"] and all(k in cov_maps for k in cov_keys):
            ref_list = []
            ok_refs = True
            for cov_str in self._cov_order:
                parts = cov_str.split("<>")
                if len(parts) != len(cov_keys):
                    ok_refs = False
                    break
                vecs = []
                for k, pv in zip(cov_keys, parts):
                    if pv not in cov_maps[k]:
                        ok_refs = False
                        break
                    vecs.append(torch.as_tensor(cov_maps[k][pv], dtype=torch.float32))
                if not ok_refs:
                    break
                ref_list.append(torch.cat(vecs, dim=0))
            if ok_refs and len(ref_list) == len(self._cov_order):
                self._active_cov_keys = list(cov_keys)
                self._cov_ref_vecs = torch.stack(ref_list, dim=0).to(dev)
        self._fitted = True

    def on_fit_start(self) -> None:
        self.fit_from_dataset()

    def forward(self, batch):
        """Standard PerturbationModel forward pass (delegates to fitted predict when fitted)."""
        if self._fitted:
            return self.predict(batch)
        return batch["control_cell_counts"].float() + self._dummy * 0.0

    def training_step(self, batch, batch_idx: int):
        loss = (self._dummy * 0.0).sum()
        self.log("train_loss", loss, prog_bar=False, batch_size=batch["pert_cell_counts"].size(0))
        return loss

    def validation_step(self, data_tuple, batch_idx: int):
        batch, _ = data_tuple
        pred = self.predict(batch)
        obs = batch["pert_cell_counts"]
        val_loss = self.auto_mse(pred, obs, self._get_mask(batch))
        self.log("val_loss", val_loss, prog_bar=True, logger=True, batch_size=obs.size(0), on_step=True, on_epoch=True)
        return val_loss

    def _predict_single_vec(self, q_vec: torch.Tensor, cm: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (predicted_delta, is_seen_mask) for a batch of single-perturbation vectors."""
        dev = q_vec.device
        if cm["use_tan"]:
            fr = cm["feat_ref"]
            X_tr, st, mk, ma = fr["X_tr"].to(dev), fr["st"].to(dev), fr["mk"].to(dev), fr["ma"].to(dev)
            ite = q_vec @ X_tr.T
            sq = q_vec.sum(1, keepdim=True)
            K_te = ite / (sq + st.T - ite).clamp_min(1e-8)
            K_te = K_te - mk - K_te.mean(1, keepdim=True) + ma
        else:
            fr = cm["feat_ref"]
            Xn, mu_x = fr["Xn"].to(dev), fr["mu_x"].to(dev)
            qn = normalize(q_vec - mu_x, dim=1, eps=1e-8)
            K_te = qn @ Xn.T
        out = cm["mu_y"].to(dev) + K_te @ cm["alpha_mat"].to(dev)
        q_cpu = q_vec.detach().cpu().numpy()
        sl = cm["single_lookup"]
        seen = torch.zeros(q_vec.size(0), dtype=torch.bool, device=dev)
        for i in range(q_vec.size(0)):
            k = _vec_key(q_cpu[i])
            if k in sl:
                out[i] = sl[k].to(dev)
                seen[i] = True
        return out, seen

    def _apply_physical_hurdle(
        self,
        ctrl: torch.Tensor,
        delta: torch.Tensor,
        stats: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Physical Zero-Inflated Hurdle Transport (deterministic, single-cell independent, output in [0, 14]):
          - Preserves biological dropout zeros on down-regulation and small up-regulation shifts,
            mitigating spurious Wilcoxon rank-sum (`pdex`) false positives on tiny `+0.002` shifts.
          - Approximately preserves expected target mean `mu0 + delta` under matched training/inference
            control mean (`mu0 > 1e-6`), fixed shift `delta`, uniform hash activation, and unclipped
            interior values (`0 <= pred <= 14.0`). Note that extreme outputs are bounded to `[0, 14]`
            to satisfy log1p-normalized expression scale assumptions.
        """
        if not self.use_hurdle_transport:
            return torch.clamp(ctrl + delta, min=0.0)

        dev = ctrl.device
        mu0 = stats["mu0"].to(dev)[None, :]       # (1, G)

        ctrl_pos = torch.clamp(ctrl, min=0.0)
        mu1 = torch.clamp(mu0 + delta, min=0.0)
        is_nz = ctrl_pos > 0.0
        is_up = delta > 0.0

        # Down-regulation (delta <= 0): multiplicative shrinkage strictly on expressed cells (0 <= ratio <= 1).
        down_ratio = torch.where(mu0 > 1e-6, mu1 / mu0.clamp_min(1e-6), torch.zeros_like(mu1)).clamp(0.0, 1.0)
        pred_down = ctrl_pos * down_ratio

        # Up-regulation (delta > 0): Constant-Quantum Burst-Amplitude + Burst-Frequency Hurdle.
        #   - Expressed cells (ctrl > 0): additive shift `ctrl + delta` (no 1/p_nz variance blow-up).
        #   - Unexpressed cells (ctrl == 0): deterministic sparse activation with probability
        #     `q_on = clip(delta / v_on, 0, 1)` to a gene-independent activation quantum
        #     `v_on = max(hurdle_min_expr, delta)` (default 0.25). Keeping `v_on` independent of
        #     `mu_nz` eliminates cross-gene `expm1(mu_nz) / mu_nz` LFC distortion while keeping
        #     >99% exact zeros on tiny noise shifts (delta ~ 0.002 -> q_on ~ 0.008) and reducing
        #     small-sample Bernoulli variance on sparse genes!
        #   - Bounded log1p-clamped cell signature + non-zero gene offset prevents float32 overflow
        #     and all-zero gene_idx=0 degeneracy.
        v_on = torch.clamp(delta, min=self.hurdle_min_expr)
        q_on = torch.clamp(delta / v_on.clamp_min(1e-6), min=0.0, max=1.0)
        ctrl_sig_src = torch.clamp(ctrl_pos, min=0.0, max=14.0)
        cell_sig = (
            ctrl_sig_src.sum(dim=1, keepdim=True) * 12.9898
            + torch.log1p(ctrl_sig_src).square().sum(dim=1, keepdim=True) * 4.1414
            + 0.3713
        )
        gene_idx = torch.arange(1, ctrl.size(1) + 1, device=dev, dtype=torch.float32)[None, :]
        u = torch.frac(torch.sin(cell_sig + gene_idx * 78.233) * 43758.5453).abs()
        turn_on = (~is_nz) & is_up & (u < q_on)
        pred_up = torch.where(is_nz, ctrl_pos + delta, torch.where(turn_on, v_on, torch.zeros_like(ctrl_pos)))

        pred = torch.where(is_up, pred_up, pred_down)
        return torch.clamp(pred, min=0.0, max=14.0)

    @torch.no_grad()
    def predict(self, batch):
        if not self._fitted:
            raise RuntimeError("CrystalFlowWhiteBox is not fitted. Run trainer.fit() or load a fitted checkpoint.")
        ctrl = batch["control_cell_counts"].float()
        dev = ctrl.device
        B = ctrl.size(0)

        # Extract modality perturbation tensor & lengths
        if self._modality == "drug":
            p_raw = batch["drug_pert"].to(dev).float()
            p_len = batch.get("drug_pert_len")
        elif self._modality == "env":
            p_raw = batch["env_pert"].to(dev).float()
            p_len = batch.get("env_pert_len")
        else:
            p_raw = batch["gene_pert"].to(dev).float()
            p_len = batch.get("gene_pert_len")

        if p_raw.ndim == 2:
            p_raw = p_raw.unsqueeze(1)
        if p_len is None:
            if self._modality == "env" and self._env_ctrl_key is not None:
                p_cpu = p_raw[:, 0, :].detach().cpu().numpy()
                p_len = torch.tensor(
                    [0 if _vec_key(p_cpu[i]) == self._env_ctrl_key else 1 for i in range(B)],
                    dtype=torch.long,
                    device=dev,
                )
            else:
                p_len = (p_raw.abs().sum(dim=-1) > 0).sum(dim=-1).long()
        else:
            p_len = p_len.to(dev).long()
        if (p_len > 2).any():
            raise NotImplementedError("CrystalFlowWhiteBox supports at most 2-perturbation combinations (len <= 2).")

        delta = torch.zeros_like(ctrl)

        # --- MODE A: ControlGatedTransport for Unseen Cell Lines / Unseen Donors (Context & Patient Tracks!) ---
        if self._transport_mode == "cgt_unseen_context":
            if (p_len > 1).any():
                raise NotImplementedError(
                    "ControlGatedTransport ('cgt_unseen_context') supports single perturbations (p_len <= 1) only."
                )
            m1 = p_len == 1
            if m1.any():
                i1 = torch.where(m1)[0]
                q_vecs = p_raw[i1, 0, :]
                q_cpu = q_vecs.detach().cpu().numpy()
                # Group by unique perturbation key inside batch for fast vectorized CGT
                key_to_pos: dict[bytes, list[int]] = {}
                for pos, idx_val in enumerate(i1.tolist()):
                    k = _vec_key(q_cpu[pos])
                    key_to_pos.setdefault(k, []).append(idx_val)
                for k, row_idxs in key_to_pos.items():
                    r_t = torch.tensor(row_idxs, dtype=torch.long, device=dev)
                    if k in self._cgt_models:
                        cgt = self._cgt_models[k]
                        d_mu = cgt["d_mu"].to(dev)
                        Ct = cgt["Ct"].to(dev)
                        if Ct.size(0) > 0:
                            c_mu = cgt["c_mu"].to(dev)
                            W_d = cgt["W_d"].to(dev)
                            scale_k = float(cgt["scale_k"].item())
                            max_k_norm = float(cgt.get("max_k_norm", torch.tensor(1e6)).item())
                            # Single-cell baseline projection onto training centroid manifold (radius-bounded OOD safety!)
                            cq = ctrl[r_t] - c_mu[None, :]
                            kq = (cq @ Ct.T) / max(scale_k, 1e-8)
                            kq_norm = kq.norm(dim=1, keepdim=True).clamp_min(1e-8)
                            kq = kq * torch.clamp(max_k_norm / kq_norm, max=1.0)
                            # Mild shrinkage factor for single-cell noise vs centroid norm
                            delta[r_t] = d_mu[None, :] + 0.5 * (kq @ W_d)
                        else:
                            delta[r_t] = d_mu[None, :].expand(len(row_idxs), -1)
                    elif self._cgt_global_fallback is not None:
                        d_fb, _ = self._predict_single_vec(p_raw[r_t, 0, :], self._cgt_global_fallback)
                        delta[r_t] = d_fb
                    else:
                        raise NotImplementedError(
                            "Unseen perturbation queried in 'cgt_unseen_context' mode without a global perturbation fallback."
                        )
            assert self._global_ctrl_stats is not None
            return self._apply_physical_hurdle(ctrl, delta, self._global_ctrl_stats)

        # --- MODE B: Per-Covariate Closed-Form Spectral Wiener / Tanimoto (Genetic & Chemical Tracks!) ---
        # Always use compute_mode="donot_use_mm_for_euclid_dist" so Euclidean distances stay strictly
        # batch-size invariant across PyTorch's N=25 cdist algorithm threshold!
        if len(self._cov_order) == 1:
            cov_idx = torch.zeros(B, dtype=torch.long, device=dev)
        elif (
            self._cov_ref_vecs is not None
            and self._active_cov_keys
            and all(k in batch for k in self._active_cov_keys)
        ):
            cov_batch = torch.cat([batch[k].to(dev).float() for k in self._active_cov_keys], dim=1)
            cov_idx = torch.cdist(
                cov_batch, self._cov_ref_vecs.to(dev), p=2.0, compute_mode="donot_use_mm_for_euclid_dist"
            ).argmin(dim=1)
        else:
            assert self._cov_ctrl_centroids is not None
            dists = torch.cdist(
                ctrl, self._cov_ctrl_centroids.to(dev), p=2.0, compute_mode="donot_use_mm_for_euclid_dist"
            )
            cov_idx = dists.argmin(dim=1)

        out = ctrl.clone()
        for c_i, cov_name in enumerate(self._cov_order):
            mask = cov_idx == c_i
            if not mask.any():
                continue
            idxs = torch.where(mask)[0]
            cm = self._cov_models[cov_name]
            sub_p = p_raw[idxs]
            sub_l = p_len[idxs]
            sub_delta = torch.zeros_like(ctrl[idxs])

            m1 = sub_l == 1
            if m1.any():
                d1, _ = self._predict_single_vec(sub_p[m1, 0, :], cm)
                sub_delta[m1] = d1

            m2 = sub_l == 2
            if m2.any():
                v1, s1 = self._predict_single_vec(sub_p[m2, 0, :], cm)
                v2, s2 = self._predict_single_vec(sub_p[m2, 1, :], cm)
                a_seen = cm["alpha_c"]
                a_un = cm.get("alpha_unseen", a_seen)
                w1 = torch.where(s1, torch.full_like(s1, a_seen, dtype=torch.float32), torch.full_like(s1, a_un, dtype=torch.float32))[:, None]
                w2 = torch.where(s2, torch.full_like(s2, a_seen, dtype=torch.float32), torch.full_like(s2, a_un, dtype=torch.float32))[:, None]
                d2 = w1 * v1 + w2 * v2 + cm["b_c"].to(dev)[None, :]
                cl = cm["combo_lookup"]
                if cl:
                    sum_cpu = (sub_p[m2, 0, :] + sub_p[m2, 1, :]).detach().cpu().numpy()
                    for j in range(d2.size(0)):
                        k = _vec_key(sum_cpu[j])
                        if k in cl:
                            d2[j] = cl[k].to(dev)
                sub_delta[m2] = d2

            stats = self._cov_ctrl_stats.get(cov_name, self._global_ctrl_stats)
            assert stats is not None
            out[idxs] = self._apply_physical_hurdle(ctrl[idxs], sub_delta, stats)

        return out

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        def to_cpu(obj):
            if isinstance(obj, torch.Tensor):
                return obj.detach().cpu()
            if isinstance(obj, dict):
                return {k: to_cpu(v) for k, v in obj.items()}
            return obj

        checkpoint["crystalflow_state"] = {
            "fitted": self._fitted,
            "modality": self._modality,
            "transport_mode": self._transport_mode,
            "env_ctrl_key": self._env_ctrl_key,
            "cov_order": list(self._cov_order),
            "default_cov": self._default_cov,
            "active_cov_keys": list(self._active_cov_keys),
            "cov_ref_vecs": to_cpu(self._cov_ref_vecs),
            "cov_ctrl_centroids": to_cpu(self._cov_ctrl_centroids),
            "cov_ctrl_stats": to_cpu(self._cov_ctrl_stats),
            "global_ctrl_stats": to_cpu(self._global_ctrl_stats),
            "cov_models": to_cpu(self._cov_models),
            "cgt_models": to_cpu(self._cgt_models),
            "cgt_global_fallback": to_cpu(self._cgt_global_fallback),
        }

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        st = checkpoint.get("crystalflow_state")
        if not st:
            return
        self._fitted = bool(st["fitted"])
        self._modality = str(st["modality"])
        self._transport_mode = str(st.get("transport_mode", "per_cov"))
        self._env_ctrl_key = st.get("env_ctrl_key")
        self._cov_order = list(st["cov_order"])
        self._default_cov = str(st["default_cov"])
        self._active_cov_keys = list(st.get("active_cov_keys", []))
        self._cov_ref_vecs = st.get("cov_ref_vecs")
        self._cov_ctrl_centroids = st["cov_ctrl_centroids"]
        self._cov_ctrl_stats = st.get("cov_ctrl_stats", {})
        self._global_ctrl_stats = st.get("global_ctrl_stats")
        self._cov_models = st["cov_models"]
        self._cgt_models = st.get("cgt_models", {})
        self._cgt_global_fallback = st.get("cgt_global_fallback")
