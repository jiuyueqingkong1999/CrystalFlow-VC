"""Reproducible VCBench official-split head-to-head benchmark (Built-in NNs vs CrystalFlowWhiteBox).

Runs the ACTUAL `CrystalFlowWhiteBox` plugin (plus `Mean-Baseline` and optional `+DepMap[-K562]`)
side-by-side against VCBench's built-in neural models (`LinearAdditive`, `LatentAdditive`, `CPA`,
`BiolordStar`) under a uniform zero-validation-leakage protocol (`limit_val_batches=0`, fixed epochs,
paired cell subsampling for unbiased single-cell Energy Distance^2, and train-only whitening for ChB-CSLS).

Usage:
  python experiments/run_vcbench_head2head.py --vcbench-root /path/to/VCBench --epochs 12 --out-dir ./outputs
"""
from __future__ import annotations

import argparse
from functools import partial
import gc
import sys
import time
import warnings
from pathlib import Path

import anndata as ad
import lightning as L
from lightning.pytorch.utilities import move_data_to_device
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from crystalflow.whitebox_core import (
    compute_vcbench_metrics,
    compute_whitening_basis,
    unbiased_energy_distance_sq,
)

warnings.filterwarnings("ignore", category=UserWarning)
torch.set_float32_matmul_precision("high")


class _AttrDict(dict):
    """Compat wrapper for upstream VCBench LinearAdditive (`batch.control_cell_counts`)."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e


def run_benchmark(vcbench_root: Path, epochs: int, out_dir: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root / "vcbench_plugin"))
    sys.path.insert(0, str(vcbench_root / "src"))
    from VCBench.data.modules import PertDataModule
    from VCBench.data.transforms import MixPertTransform
    from VCBench.modelcore.models import BiolordStar, CPA, LatentAdditive, LinearAdditive
    from crystalflow_whitebox import CrystalFlowWhiteBox

    troot = vcbench_root / "tasks_data"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("Norman2019", troot / "unseen_perts/norman2019_comb_stack.h5ad", ["split_category"], "split_category", "gene_pt",
         troot / "model_related/ESM2_pert_features.pt", None),
        ("Replogle_K562", troot / "unseen_perts/ReplogleWeissman2022_K562_stack_hvg_split.h5ad", ["cell_line"], "cell_line", "gene_pt",
         troot / "model_related/ESM2_pert_features.pt", None),
        ("SciPlex3", troot / "unseen_perts/SrivatsanTrapnell2020_sciplex3_stack_hvg_split.h5ad", ["cell_line"], "cell_line", "drug_pt",
         None, troot / "model_related/SMILES_pert_features.pt"),
    ]

    all_dfs = []
    for ds_name, h5_path, cov_keys, group_col, pert_col, g_map, d_map in specs:
        print(f"\n=== {ds_name} ({epochs} epochs, limit_val_batches=0, paired ED^2) ===", flush=True)
        adata = ad.read_h5ad(h5_path)
        X_all = adata.X.toarray().astype(np.float32) if sp.issparse(adata.X) else np.asarray(adata.X, dtype=np.float32)
        obs = adata.obs.copy()
        sp_arr = obs["split"].astype(str).to_numpy()
        ct_arr = obs["control"].to_numpy().astype(bool)
        te_mask = (sp_arr == "test") & (~ct_arr)
        true_X = X_all[te_mask]
        true_obs = obs.iloc[np.where(te_mask)[0]].reset_index(drop=True)
        groups = sorted(true_obs[group_col].astype(str).unique())

        ctrl_m, ctrl_c, tr_ctrl_m = {}, {}, {}
        if group_col == "cell_line":
            for g in groups:
                ctrl_c[g] = X_all[(sp_arr == "test") & ct_arr & (obs[group_col].astype(str).to_numpy() == g)]
                ctrl_m[g] = ctrl_c[g].mean(0)
                tr_ctrl_m[g] = X_all[(sp_arr == "train") & ct_arr & (obs[group_col].astype(str).to_numpy() == g)].mean(0)
        else:
            c_te = X_all[(sp_arr == "test") & ct_arr]
            c_tr_mu = X_all[(sp_arr == "train") & ct_arr].mean(0)
            for g in sorted(obs[group_col].astype(str).unique()):
                ctrl_c[g], ctrl_m[g], tr_ctrl_m[g] = c_te, c_te.mean(0), c_tr_mu

        # Train-only whitening basis for ChB-CSLS (never touches test)
        tr_pos = np.where((sp_arr == "train") & (~ct_arr))[0]
        tr_g = obs[group_col].astype(str).to_numpy()[tr_pos]
        tr_p = obs[pert_col].astype(str).to_numpy()[tr_pos]
        tr_deltas = [X_all[tr_pos[(tr_g == g) & (tr_p == p)]].mean(0) - tr_ctrl_m[g] for g, p in sorted(set(zip(tr_g, tr_p)))]
        Y_tr_t = torch.tensor(np.stack(tr_deltas), device=device)
        V_ev, eig_ev, aw_ev = compute_whitening_basis(Y_tr_t)

        t_g = true_obs[group_col].astype(str).to_numpy()
        t_p = true_obs[pert_col].astype(str).to_numpy()
        keys = sorted(set(zip(t_g, t_p)))

        # Pre-fix paired cell subsamples for ED^2 so EVERY model is evaluated on the exact same real cells!
        rng_pair = np.random.default_rng(42)
        ed_key_indices = rng_pair.choice(len(keys), size=min(40, len(keys)), replace=False)
        paired_real_idx = {}
        for ki in ed_key_indices:
            g, p = keys[ki]
            ti = np.where((t_g == g) & (t_p == p))[0]
            if len(ti) > 128:
                ti = rng_pair.choice(ti, 128, replace=False)
            paired_real_idx[(g, p)] = ti

        # Mean-Baseline (per biological group on train)
        mean_by_g = {}
        for g in groups:
            if group_col == "cell_line":
                gs_tr = [X_all[tr_pos[(tr_g == g) & (tr_p == p)]].mean(0) - tr_ctrl_m[g] for p in np.unique(tr_p[tr_g == g])]
                mean_by_g[g] = np.mean(gs_tr, axis=0)
            else:
                mean_by_g[g] = Y_tr_t.mean(0).cpu().numpy()
        P_mu = np.stack([mean_by_g[g] for g, _ in keys])
        Y_gt = np.stack([true_X[(t_g == g) & (t_p == p)].mean(0) - ctrl_m[g] for g, p in keys])
        m_mu = compute_vcbench_metrics(P_mu, Y_gt, V_ev, eig_ev, len(Y_tr_t), aw_ev, device=device)
        eds_mu = []
        rng_c = np.random.default_rng(123)
        for (g, p), ti in paired_real_idx.items():
            cp = ctrl_c[g]
            c_sub = cp[rng_c.choice(len(cp), size=len(ti), replace=True)]
            eds_mu.append(unbiased_energy_distance_sq(torch.tensor(true_X[ti], device=device), torch.tensor(c_sub + mean_by_g[g][None, :], device=device)))
        m_mu["ED2"], m_mu["time_s"], m_mu["model"], m_mu["dataset"] = float(np.nanmean(eds_mu)), 0.1, "Mean-Baseline", ds_name
        rows = [m_mu]

        def make_dm(stable: bool):
            dm = PertDataModule(
                data_path=str(h5_path), train_batch_size=256, val_batch_size=256, test_batch_size=512,
                control_val="control", cov_keys=cov_keys, result_avg_keys=cov_keys,
                gene_key="gene_pt", drug_key="drug_pt", env_key="env_pt", crispr_key="CRISPR",
                perturbation_combination_delimiter="+", sample_mode="cell", embedding_key=None,
                train_num_workers=0, val_num_workers=0, test_num_workers=0, cache_data=True,
                transform=partial(
                    MixPertTransform, gene_key="gene_pt", drug_key="drug_pt", env_key="env_pt", crispr_key="CRISPR",
                    cov_keys=cov_keys, gene_map_path=str(g_map) if g_map else None,
                    drug_map_path=str(d_map) if d_map else None, stable_order=stable,
                    use_covs=False, use_cell_emb=False, comb_delim="+", max_gene_perts=2, max_drug_perts=2,
                ),
            )
            dm.setup("fit")
            dm.setup("test")
            return dm

        dm_std, dm_stb = make_dm(False), make_dm(True)
        model_list = [
            ("VCBench-LinearAdd", LinearAdditive, dict(lr=1e-3, wd=1e-5, use_mask=False, lr_scheduler_mode="onecycle"), dm_std, epochs, None),
            ("VCBench-LatentAdd", LatentAdditive, dict(lr=1e-3, wd=1e-5, use_mask=False, n_layers=3, encoder_width=128, latent_dim=160, lr_scheduler_mode="onecycle"), dm_std, epochs, None),
            ("VCBench-CPA", CPA, dict(lr=5e-4, wd=1e-6, use_mask=False, n_latent=128, hidden_dim=256, n_layers_encoder=3, adv_steps=2, lr_scheduler_mode="step"), dm_stb, epochs, None),
            ("VCBench-Biolord", BiolordStar, dict(lr=5e-4, wd=1e-5, use_mask=False, n_layers=3, encoder_width=256, latent_dim=32, control_steps=10, lr_scheduler_mode="step"), dm_stb, epochs, None),
            ("CrystalFlowWhiteBox", CrystalFlowWhiteBox, dict(), dm_std, 1, 1),
        ]

        for mname, mcls, mkw, dm, ep_use, lim_tr in model_list:
            L.seed_everything(42, workers=False)
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            kw = dict(mkw)
            if kw.get("lr_scheduler_mode") == "onecycle":
                kw["lr_scheduler_total_steps"] = len(dm.train_dataloader()) * ep_use
                kw["lr_scheduler_max_lr"] = kw["lr"]
            model = mcls(datamodule=dm, **kw)
            trainer_kw = dict(
                accelerator="gpu" if device == "cuda" else "cpu", devices=1,
                max_epochs=ep_use, min_epochs=ep_use, logger=False,
                enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
                limit_val_batches=0, num_sanity_val_steps=0,
            )
            if lim_tr is not None:
                trainer_kw["limit_train_batches"] = lim_tr
            trainer = L.Trainer(**trainer_kw)
            trainer.fit(model, train_dataloaders=dm.train_dataloader())
            model = model.to(device).eval()
            preds, obss = [], []
            ctx = torch.enable_grad() if isinstance(model, BiolordStar) else torch.no_grad()
            with ctx:
                for b, odf in dm.test_dataloader():
                    out = model.predict(_AttrDict(move_data_to_device(b, device)))
                    preds.append(out.detach().cpu().numpy().astype(np.float32))
                    obss.append(odf)
            if device == "cuda":
                torch.cuda.synchronize()
            sec = time.time() - t0
            pe = np.concatenate(preds, axis=0)
            po = pd.concat(obss, ignore_index=True)
            del model, trainer
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

            pg, pp = po[group_col].astype(str).to_numpy(), po[pert_col].astype(str).to_numpy()
            P_l = [pe[(pg == g) & (pp == p)].mean(0) - ctrl_m[g] for g, p in keys]
            m = compute_vcbench_metrics(np.stack(P_l), Y_gt, V_ev, eig_ev, len(Y_tr_t), aw_ev, device=device)

            rng_p = np.random.default_rng(123)
            eds = []
            for (g, p), ti in paired_real_idx.items():
                pi = np.where((pg == g) & (pp == p))[0]
                if len(pi) > 128:
                    pi = rng_p.choice(pi, 128, replace=False)
                eds.append(unbiased_energy_distance_sq(torch.tensor(true_X[ti], device=device), torch.tensor(pe[pi], device=device)))
            m["ED2"], m["time_s"], m["model"], m["dataset"] = float(np.nanmean(eds)), sec, mname, ds_name
            rows.append(m)
            print(f"  {mname:<22s} MSE={m['MSE']:.5f} CSLS={m['ChB_CSLS']:.3f} DEOver={m['DEOver']:.3f} ED2={m['ED2']:.3f} ({sec:.1f}s)", flush=True)

        del dm_std, dm_stb
        gc.collect()
        all_dfs.append(pd.DataFrame(rows))

    out_df = pd.concat(all_dfs, ignore_index=True)
    cols = ["model", "dataset", "MSE", "MAE", "PDCorr", "PDS_cos", "ChB_CSLS", "DEOver", "LFC_Sp", "DirAgr", "ED2", "time_s"]
    out_df[cols].to_csv(out_dir / "vcbench_head2head.csv", index=False)
    print(f"\nSaved: {out_dir / 'vcbench_head2head.csv'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vcbench-root", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--out-dir", type=Path, default=Path("./outputs"))
    args = ap.parse_args()
    run_benchmark(args.vcbench_root, args.epochs, args.out_dir)


if __name__ == "__main__":
    main()
