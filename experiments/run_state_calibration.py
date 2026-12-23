"""Reproducible STATE (Cell 2026) x CrystalFlow 4-Cell-Line Calibration & Zero-Target LOCO Audit.

Fixes all audit findings:
  - Uses strictly separated split-conformal calibration (`fit_split_conformal`, finite-sample
    order statistic `method='higher'`) rather than in-sample residuals.
  - Reports BOTH unclipped and `clip >= 0` single-cell Energy Distance^2 (matching Fig. 3).
  - Computes train-only SVD whitening (`ChB_CSLS`) and explicit DepMap exclusion assertions.
  - Logs excluded perturbation counts and reports LOCO `g_scale` per held-out cell line.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import KFold
import torch

from crystalflow.whitebox_core import (
    DynWienerBridge,
    StatePostHocCalibrator,
    center_and_l2_normalize,
    compute_vcbench_metrics,
    compute_whitening_basis,
    unbiased_energy_distance_sq,
)

warnings.filterwarnings("ignore", category=UserWarning)

LINES = ["k562", "hepg2", "rpe1", "jurkat"]
DEPMAP_EXCLUDE = {"k562": "K562", "hepg2": "HEPG2", "rpe1": "RPE1", "jurkat": "JURKAT"}


def extract_centroids_and_cells(h5ad_path: Path):
    a = ad.read_h5ad(h5ad_path)
    X = a.X.tocsr() if sparse.issparse(a.X) else np.asarray(a.X, dtype=np.float32)
    pert_col = next(c for c in ["gene", "perturbation", "target_gene", "condition"] if c in a.obs.columns)
    perts = a.obs[pert_col].astype(str).to_numpy()
    ctrl_name = "non-targeting" if "non-targeting" in set(perts) else next(c for c in ["ctrl", "control", "NT", "DMSO"] if c in set(perts))
    ctrl_mean = np.asarray(X[perts == ctrl_name].mean(axis=0)).ravel().astype(np.float32)
    genes = a.var_names.astype(str).to_numpy()
    uniq = sorted(set(perts) - {ctrl_name})
    deltas = np.stack([np.asarray(X[perts == p].mean(axis=0)).ravel().astype(np.float32) - ctrl_mean for p in uniq], axis=0)
    return uniq, deltas, genes, X, perts, ctrl_mean


def load_depmap_excluding(depmap_npz: Path, model_csv: Path, substr: str):
    dm = np.load(depmap_npz, allow_pickle=True)
    genes = pd.Index(dm["genes"].astype(str))
    mids = pd.Index(dm["model_ids"].astype(str))
    raw = dm["raw_effect"]
    if raw.shape != (len(genes), len(mids)):
        raise ValueError(f"DepMap raw_effect shape {raw.shape} != ({len(genes)}, {len(mids)})")
    mdf = pd.read_csv(model_csv, usecols=["ModelID", "StrippedCellLineName"])
    excl = set(mdf.loc[mdf["StrippedCellLineName"].astype(str).str.upper().str.contains(substr.upper()), "ModelID"].astype(str))
    keep = np.array([m not in excl for m in mids], dtype=bool)
    n_ex = int((~keep).sum())
    if n_ex < 1:
        raise ValueError(f"Expected >= 1 excluded DepMap model matching '{substr}', found 0.")
    return genes, raw[:, keep].astype(np.float32), n_ex


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-eval-dir", type=Path, required=True)
    ap.add_argument("--esm2-parquet", type=Path, required=True)
    ap.add_argument("--depmap-npz", type=Path, required=True)
    ap.add_argument("--depmap-model-csv", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("./outputs"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    esm_df = pd.read_parquet(args.esm2_parquet)
    bridge = DynWienerBridge(device=device)

    line_store = {}
    summary_rows = []
    for ln in LINES:
        pdir = args.state_eval_dir / f"fewshot_{ln}"
        p_names, P_state, p_genes, X_pred_sc, p_perts, p_ctrl_mu = extract_centroids_and_cells(pdir / "adata_pred.h5ad")
        r_names, Y_real, r_genes, X_real_sc, r_perts, r_ctrl_mu = extract_centroids_and_cells(pdir / "adata_real.h5ad")
        if not np.array_equal(p_genes, r_genes):
            raise ValueError(f"Gene order mismatch between pred and real h5ad for {ln}.")
        shared_pr = sorted(set(p_names) & set(r_names))
        common = [g for g in shared_pr if g in esm_df.index]
        excluded_no_esm = len(shared_pr) - len(common)
        ctrl_diff_l2 = float(np.linalg.norm(p_ctrl_mu - r_ctrl_mu))

        p_map = {g: i for i, g in enumerate(p_names)}
        r_map = {g: i for i, g in enumerate(r_names)}
        P_s = np.stack([P_state[p_map[g]] for g in common], axis=0)
        Y_r = np.stack([Y_real[r_map[g]] for g in common], axis=0)
        Xe = esm_df.loc[common].to_numpy(dtype=np.float32)

        dm_genes, dm_raw, n_ex = load_depmap_excluding(args.depmap_npz, args.depmap_model_csv, DEPMAP_EXCLUDE[ln])
        dmap = {g: i for i, g in enumerate(dm_genes)}
        Xd = np.full((len(common), dm_raw.shape[1]), np.nan, dtype=np.float32)
        for i, g in enumerate(common):
            if g in dmap:
                Xd[i] = dm_raw[dmap[g]]
        print(f"[{ln.upper()}] aligned={len(common)} (excluded_no_esm={excluded_no_esm}) | DepMap excl={n_ex} | ctrl_diff_L2={ctrl_diff_l2:.5f}")

        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        P_rescal = np.zeros_like(P_s)
        P_fusion = np.zeros_like(P_s)
        ci_hits = []
        fold_csls = {"STATE": [], "STATE+CF-ResCal": [], "STATE+CF-MM(Fusion)": []}

        for fold_i, (tr_i, te_i) in enumerate(kf.split(np.arange(len(common)))):
            # Split-conformal calibration strictly inside training fold (disjoint fit & cal subsets)
            cal_sc = StatePostHocCalibrator(ridge=1e-2).fit_split_conformal(P_s[tr_i], Y_r[tr_i], cal_frac=0.25, alpha=0.05, seed=42 + fold_i)
            P_rc_te = cal_sc.predict(P_s[te_i])
            P_rescal[te_i] = P_rc_te
            assert cal_sc.conformal_q_ is not None
            ci_hits.append(float((np.abs(P_rc_te - Y_r[te_i]) <= cal_sc.conformal_q_[None, :]).mean()))

            # Full-train fit for Fusion residual branch
            cal_full = StatePostHocCalibrator(ridge=1e-2).fit_gene_affine(P_s[tr_i], Y_r[tr_i])
            xe_tr, xe_te = center_and_l2_normalize(torch.tensor(Xe[tr_i], device=device), torch.tensor(Xe[te_i], device=device))
            cmu = np.nanmean(Xd[tr_i], axis=0)
            cmu = np.where(np.isfinite(cmu), cmu, 0.0).astype(np.float32)

            def prep(m):
                an = np.all(~np.isfinite(m), axis=1)
                o = np.where(np.isfinite(m), m, cmu[None, :])
                o[an] = 0.0
                return o

            xd_tr, xd_te = center_and_l2_normalize(torch.tensor(prep(Xd[tr_i]), device=device), torch.tensor(prep(Xd[te_i]), device=device))
            K_tr = 0.4 * (xe_tr @ xe_tr.T) + 0.6 * (xd_tr @ xd_tr.T)
            K_te = 0.4 * (xe_te @ xe_tr.T) + 0.6 * (xd_te @ xd_tr.T)
            resid_tr = Y_r[tr_i] - cal_full.predict(P_s[tr_i])
            res_dw = bridge.fit_predict(K_tr, K_te, torch.tensor(resid_tr, device=device))
            P_fu_te = cal_full.predict(P_s[te_i]) + res_dw.pred_dw.cpu().numpy()
            P_fusion[te_i] = P_fu_te

            V_f, eig_f, aw_f = compute_whitening_basis(torch.tensor(Y_r[tr_i], device=device))
            for kname, mat_te in [("STATE", P_s[te_i]), ("STATE+CF-ResCal", P_rc_te), ("STATE+CF-MM(Fusion)", P_fu_te)]:
                fold_csls[kname].append(compute_vcbench_metrics(mat_te, Y_r[te_i], V_f, eig_f, len(tr_i), aw_f, device=device)["ChB_CSLS"])

        # Unbiased Single-Cell Energy Distance^2 (both unclipped & clip >= 0, accounting for control offset)
        rng = np.random.default_rng(42)
        s_idx = rng.choice(len(common), size=min(40, len(common)), replace=False)
        ctrl_offset = r_ctrl_mu - p_ctrl_mu
        eds_unclip = {k: [] for k in ["STATE", "STATE+CF-ResCal", "STATE+CF-MM(Fusion)"]}
        eds_clip0 = {k: [] for k in ["STATE", "STATE+CF-ResCal", "STATE+CF-MM(Fusion)"]}
        for idx in s_idx:
            g = common[idx]
            Xr_c = X_real_sc[r_perts == g]
            Xp_c = X_pred_sc[p_perts == g]
            Xr_c = Xr_c.toarray().astype(np.float32) if sparse.issparse(Xr_c) else np.asarray(Xr_c, dtype=np.float32)
            Xp_c = Xp_c.toarray().astype(np.float32) if sparse.issparse(Xp_c) else np.asarray(Xp_c, dtype=np.float32)
            if len(Xr_c) > 128:
                Xr_c = Xr_c[rng.choice(len(Xr_c), 128, replace=False)]
            if len(Xp_c) > 128:
                Xp_c = Xp_c[rng.choice(len(Xp_c), 128, replace=False)]
            Xr_t, Xp_t = torch.tensor(Xr_c, device=device), torch.tensor(Xp_c, device=device)
            sh_rc = torch.tensor(P_rescal[idx] - P_s[idx] + ctrl_offset, device=device)[None, :]
            sh_fu = torch.tensor(P_fusion[idx] - P_s[idx] + ctrl_offset, device=device)[None, :]
            for name, cloud in [("STATE", Xp_t), ("STATE+CF-ResCal", Xp_t + sh_rc), ("STATE+CF-MM(Fusion)", Xp_t + sh_fu)]:
                eds_unclip[name].append(unbiased_energy_distance_sq(Xr_t, cloud))
                eds_clip0[name].append(unbiased_energy_distance_sq(Xr_t, torch.clamp(cloud, min=0.0)))

        for name, mat in [("STATE", P_s), ("STATE+CF-ResCal", P_rescal), ("STATE+CF-MM(Fusion)", P_fusion)]:
            m = compute_vcbench_metrics(mat, Y_r, device=device)
            m["ChB_CSLS"] = float(np.mean(fold_csls[name]))
            m["ED2_unclip"] = float(np.nanmean(eds_unclip[name]))
            m["ED2_clip0"] = float(np.nanmean(eds_clip0[name]))
            m["SplitCI95"] = float(np.mean(ci_hits)) if name == "STATE+CF-ResCal" else float("nan")
            m["line"], m["model"] = ln.upper(), name
            summary_rows.append(m)

        line_store[ln] = (p_genes, P_s, Y_r)

    df_out = pd.DataFrame(summary_rows)
    print("\n=== 4-CELL-LINE STATE x CRYSTALFLOW CALIBRATION ===")
    print(df_out[["line", "model", "MSE", "PDCorr", "ChB_CSLS", "DEOver", "ED2_unclip", "ED2_clip0", "SplitCI95"]].round(5).to_string(index=False))
    df_out.to_csv(args.out_dir / "state_4lines_calibration.csv", index=False)

    # Zero-target-line LOCO (0 target labels!)
    shared_genes = sorted(set.intersection(*[set(line_store[ln][0]) for ln in LINES]))
    if len(shared_genes) >= 100:
        print(f"\n=== TRUE ZERO-TARGET-LINE LOCO ({len(shared_genes)} shared genes, 0 target labels) ===")
        loco_rows = []
        for held in LINES:
            tr_P, tr_Y = [], []
            for ln in LINES:
                if ln == held:
                    continue
                gs, Ps, Yr = line_store[ln]
                gidx = pd.Index(gs).get_indexer(shared_genes)
                tr_P.append(Ps[:, gidx])
                tr_Y.append(Yr[:, gidx])
            cal_loco = StatePostHocCalibrator(ridge=1e-1).fit_gene_affine(np.concatenate(tr_P), np.concatenate(tr_Y))
            gs_h, Ps_h, Yr_h = line_store[held]
            gh = pd.Index(gs_h).get_indexer(shared_genes)
            m_raw = compute_vcbench_metrics(Ps_h[:, gh], Yr_h[:, gh], device=device)
            m_fix = compute_vcbench_metrics(cal_loco.predict(Ps_h[:, gh]), Yr_h[:, gh], device=device)
            loco_rows.append(dict(
                line=held.upper(), g_scale=cal_loco.global_scale_,
                STATE_MSE=m_raw["MSE"], LOCO_GeneAffine_MSE=m_fix["MSE"],
                STATE_PDCorr=m_raw["PDCorr"], LOCO_GeneAffine_PDCorr=m_fix["PDCorr"],
            ))
        df_loco = pd.DataFrame(loco_rows)
        print(df_loco.round(5).to_string(index=False))
        df_loco.to_csv(args.out_dir / "state_loco_zero_target.csv", index=False)


if __name__ == "__main__":
    main()
