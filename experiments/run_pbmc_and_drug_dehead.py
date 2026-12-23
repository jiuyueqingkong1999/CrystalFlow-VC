"""Reproducible zero-leakage PBMC Cytokine (LOCO) & Single-Drug Decoupled DE-Head benchmark.

Supports running PBMC and/or SciPlex3 independently via optional CLI arguments.
Auto-detects raw integer counts vs pre-normalized PBMC matrices and checks SciPlex3 dose column.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from crystalflow.whitebox_core import (
    ControlGatedTransport,
    DecoupledDEHead,
    DynWienerBridge,
    centered_tanimoto_kernel,
    compute_vcbench_metrics,
    unbiased_energy_distance_sq,
)

warnings.filterwarnings("ignore", category=UserWarning)


def ensure_log1p_cp10k(X):
    X_csr = X.tocsr().astype(np.float32) if sp.issparse(X) else sp.csr_matrix(X, dtype=np.float32)
    sample = X_csr[: min(200, X_csr.shape[0])].toarray()
    is_raw_counts = bool(np.allclose(sample, np.round(sample)) and sample.max() > 20.0)
    if not is_raw_counts:
        print("  [PBMC] Detected pre-normalized expression matrix; skipping CP10k/log1p.")
        return X_csr
    print("  [PBMC] Detected raw integer UMI counts; applying CP10k + log1p.")
    rs = np.asarray(X_csr.sum(axis=1)).ravel()
    inv = np.where(rs > 0, 1e4 / np.maximum(rs, 1.0), 0.0).astype(np.float32)
    Xn = (sp.diags(inv) @ X_csr).tocsr()
    Xn.data = np.log1p(Xn.data)
    return Xn


def eval_pbmc_loco(pbmc_path: Path, device: str) -> pd.DataFrame:
    adata = ad.read_h5ad(pbmc_path)
    adata.obs_names_make_unique()
    Xn = ensure_log1p_cp10k(adata.X)
    ct_arr = adata.obs["cell_type"].astype(str).to_numpy()
    cd_arr = adata.obs["condition"].astype(str).to_numpy()
    cts = sorted(np.unique(ct_arr))

    ctrl_m, stim_m, deltas, ctrl_c, stim_c = {}, {}, {}, {}, {}
    for ct in cts:
        Xc = Xn[(ct_arr == ct) & (cd_arr == "control")].toarray()
        Xs = Xn[(ct_arr == ct) & (cd_arr == "stimulated")].toarray()
        ctrl_m[ct], stim_m[ct], deltas[ct] = Xc.mean(0), Xs.mean(0), Xs.mean(0) - Xc.mean(0)
        ctrl_c[ct], stim_c[ct] = Xc, Xs

    rng = np.random.default_rng(42)
    rows = {"PDC-MeanDelta": [], "CF-CtrlGate-Ridge": []}
    for held in cts:
        tr = [c for c in cts if c != held]
        tr_mat = np.concatenate([ctrl_m[c][None, :] for c in tr] + [stim_m[c][None, :] for c in tr], axis=0)
        n_hvg = min(2000, tr_mat.shape[1])
        hvg = np.arange(tr_mat.shape[1]) if n_hvg == tr_mat.shape[1] else np.argpartition(-tr_mat.var(axis=0), n_hvg - 1)[:n_hvg]
        C_tr = np.stack([ctrl_m[c][hvg] for c in tr])
        D_tr = np.stack([deltas[c][hvg] for c in tr])
        c_te, d_te = ctrl_m[held][hvg], deltas[held][hvg]

        p_pdc = D_tr.mean(0)
        p_cg = ControlGatedTransport().fit_predict(C_tr, D_tr, c_te)

        Xs_r, Xc_r = stim_c[held][:, hvg], ctrl_c[held][:, hvg]
        is_idx = rng.choice(len(Xs_r), size=min(200, len(Xs_r)), replace=False)
        ic_idx = rng.choice(len(Xc_r), size=len(is_idx), replace=True)
        Xr_t = torch.tensor(Xs_r[is_idx], device=device)
        Xc_t = torch.tensor(Xc_r[ic_idx], device=device)

        for name, pv in [("PDC-MeanDelta", p_pdc), ("CF-CtrlGate-Ridge", p_cg)]:
            m = compute_vcbench_metrics(pv[None, :], d_te[None, :], de_k=min(100, n_hvg), device=device)
            m["ED2"] = unbiased_energy_distance_sq(Xr_t, torch.clamp(Xc_t + torch.tensor(pv, device=device)[None, :], min=0.0))
            rows[name].append(m)

    return pd.DataFrame({k: pd.DataFrame(v).mean() for k, v in rows.items()}).T


def eval_sciplex_dehead(sciplex_path: Path, smiles_path: Path, device: str) -> pd.DataFrame:
    adata = ad.read_h5ad(sciplex_path)
    if "dose" in adata.obs.columns:
        treated_doses = sorted(set(adata.obs.loc[~adata.obs["control"].astype(bool), "dose"].astype(str)))
        print(f"  [SciPlex3] Verified treated dose values in obs['dose']: {treated_doses}")
    X = adata.X.toarray().astype(np.float32) if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
    cl = adata.obs["cell_line"].astype(str).to_numpy()
    sp_a = adata.obs["split"].astype(str).to_numpy()
    ct = adata.obs["control"].to_numpy().astype(bool)
    dp = adata.obs["drug_pt"].astype(str).to_numpy()
    rp = np.arange(len(cl))
    sm = torch.load(smiles_path, weights_only=False)

    bridge = DynWienerBridge(device=device)
    de_head = DecoupledDEHead(device=device)
    rows = {"Mean(PDC)": [], "Tan-DW": [], "Tan-DW+DE-Head": []}
    for ln in sorted(np.unique(cl)):
        ml = cl == ln
        mu_tr = X[rp[ml & (sp_a == "train") & ct]].mean(0)
        mu_te = X[rp[ml & (sp_a == "test") & ct]].mean(0)
        tr_p = rp[ml & (sp_a == "train") & (~ct)]
        te_p = rp[ml & (sp_a == "test") & (~ct)]
        tr_d = sorted(np.unique(dp[tr_p]))
        te_d = sorted(np.unique(dp[te_p]))
        Yt = np.stack([X[tr_p[dp[tr_p] == d]].mean(0) - mu_tr for d in tr_d])
        Yq = np.stack([X[te_p[dp[te_p] == d]].mean(0) - mu_te for d in te_d])
        xt = torch.tensor(np.stack([np.asarray(sm[d], dtype=np.float32) for d in tr_d]), device=device)
        xq = torch.tensor(np.stack([np.asarray(sm[d], dtype=np.float32) for d in te_d]), device=device)
        Kt_tr, Kt_te = centered_tanimoto_kernel(xt, xq)

        res = bridge.fit_predict(Kt_tr, Kt_te, torch.tensor(Yt, device=device))
        de_sc = de_head.fit_predict(Kt_tr, Kt_te, torch.tensor(Yt, device=device), lam=res.best_lam).cpu().numpy()
        pdw = res.pred_dw.cpu().numpy()
        pmean = np.broadcast_to(Yt.mean(0, keepdims=True), Yq.shape)

        rows["Mean(PDC)"].append(compute_vcbench_metrics(pmean, Yq, res.V, res.eigvals, len(tr_d), res.alpha_w, device=device))
        rows["Tan-DW"].append(compute_vcbench_metrics(pdw, Yq, res.V, res.eigvals, len(tr_d), res.alpha_w, device=device))
        rows["Tan-DW+DE-Head"].append(compute_vcbench_metrics(pdw, Yq, res.V, res.eigvals, len(tr_d), res.alpha_w, de_score=de_sc, device=device))

    return pd.DataFrame({k: pd.DataFrame(v).mean() for k, v in rows.items()}).T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pbmc-h5ad", type=Path, default=None)
    ap.add_argument("--sciplex-h5ad", type=Path, default=None)
    ap.add_argument("--smiles-pt", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("./outputs"))
    args = ap.parse_args()
    if args.pbmc_h5ad is None and args.sciplex_h5ad is None:
        raise SystemExit("Provide at least one of --pbmc-h5ad or --sciplex-h5ad (+ --smiles-pt).")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    if args.pbmc_h5ad is not None:
        df_p = eval_pbmc_loco(args.pbmc_h5ad, dev)
        print("\n=== PBMC IFN-beta 7-Cell-Type Strict LOCO ===")
        print(df_p.round(5).to_string())
        df_p.to_csv(args.out_dir / "pbmc_loco_results.csv")

    if args.sciplex_h5ad is not None:
        if args.smiles_pt is None:
            raise SystemExit("--smiles-pt is required when --sciplex-h5ad is provided.")
        df_s = eval_sciplex_dehead(args.sciplex_h5ad, args.smiles_pt, dev)
        print("\n=== SciPlex3 Macro (Unseen Drugs, Separate DE-Head) ===")
        print(df_s.round(5).to_string())
        df_s.to_csv(args.out_dir / "sciplex3_dehead_results.csv")


if __name__ == "__main__":
    main()
