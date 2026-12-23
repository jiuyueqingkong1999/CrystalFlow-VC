"""Self-contained demonstration of Double-Ledger Quarantine vs. Recursive Self-Feeding Collapse.

Reproduces the core mechanism behind Fig. 6 (without requiring private datasets):
  - Quarantined arm: refits only on verified wet-lab observations in `DoubleLedgerQuarantine`,
    preserving valid ~95% split-conformal coverage across rounds.
  - Self-feeding arm: feeds synthetic model predictions back into the training pool across
    4 rounds, causing error drift and severe conformal under-coverage (overconfidence).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from crystalflow.whitebox_core import DoubleLedgerQuarantine, StatePostHocCalibrator


def run_simulation(n_seeds: int = 10, n_genes: int = 100, out_dir: Path | None = None) -> pd.DataFrame:
    rows = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(100 + seed)
        # Underlying true perturbation signal + realistic additive noise
        P_base = rng.standard_normal((260, n_genes)).astype(np.float32) * 0.12
        Y_true = P_base * 0.85 + rng.standard_normal((260, n_genes)).astype(np.float32) * 0.035

        # Fixed held-out test set (60 perturbations)
        P_te, Y_te = P_base[:60], Y_true[:60]
        # Initial 40 wet-lab observations (30 fit + 10 cal) + 160 unlabeled pool
        P_init, Y_init = P_base[60:100], Y_true[60:100]
        P_pool = P_base[100:]

        q = DoubleLedgerQuarantine()
        for i in range(len(Y_init)):
            q.record_wet_lab(f"wet_{i:03d}", Y_init[i])

        # 1. Quarantined arm (only wet-lab ledger enters training/calibration)
        cal_q = StatePostHocCalibrator(ridge=1e-2).fit_split_conformal(P_init, Y_init, cal_frac=0.35, alpha=0.05, seed=seed)
        pred_q = cal_q.predict(P_te)
        mse_q = float(np.mean((pred_q - Y_te) ** 2))
        cov_q = float((np.abs(pred_q - Y_te) <= cal_q.conformal_q_[None, :]).mean())

        # 2. Unquarantined self-feeding arm (4 rounds of feeding synthetic predictions back into fit+cal!)
        P_sf = P_init.copy()
        Y_sf = Y_init.copy()
        cal_sf = cal_q
        for r in range(4):
            batch_p = P_pool[r * 40 : (r + 1) * 40]
            synth_y = cal_sf.predict(batch_p)
            for j in range(len(synth_y)):
                q.record_synthetic(f"r{r}_{j:03d}", synth_y[j])
            P_sf = np.concatenate([P_sf, batch_p], axis=0)
            Y_sf = np.concatenate([Y_sf, synth_y], axis=0)
            cal_sf = StatePostHocCalibrator(ridge=1e-2).fit_split_conformal(P_sf, Y_sf, cal_frac=0.35, alpha=0.05, seed=seed + r)

        pred_sf = cal_sf.predict(P_te)
        mse_sf = float(np.mean((pred_sf - Y_te) ** 2))
        cov_sf = float((np.abs(pred_sf - Y_te) <= cal_sf.conformal_q_[None, :]).mean())
        rows.append(dict(seed=seed, quarantine_MSE=mse_q, quarantine_CI95=cov_q, selffeed_MSE=mse_sf, selffeed_CI95=cov_sf))

    df = pd.DataFrame(rows)
    print("=== Double-Ledger Quarantine vs. 4-Round Self-Feeding (10 Seeds) ===")
    print(df.mean(numeric_only=True).round(5).to_string())
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "quarantine_simulation.csv", index=False)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--out-dir", type=Path, default=Path("./outputs"))
    args = ap.parse_args()
    run_simulation(n_seeds=args.n_seeds, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
