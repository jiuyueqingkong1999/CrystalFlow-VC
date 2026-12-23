"""Reproducible Boltz-2 3D affinity gate audit across the 15-complex cross-target panel.

Uses `experiments/boltz2_panel_manifest.json` (which contains exact UniProt domain slices,
canonical SMILES, labels, seed, and Boltz-2 CLI flags) to verify `P(bind)`, `pIC50`,
`ligand_iptm`, `plddt`, `n_heavy_atoms`, `exceeds_56_heavy_atoms`, `passed_strict_gate`,
and `passed_pose_gate`.

Usage:
  python experiments/run_boltz2_3d_gate_audit.py \
    --manifest experiments/boltz2_panel_manifest.json \
    --pred-dirs /path/to/boltz_results_1/predictions /path/to/boltz_results_2/predictions \
    --out-dir ./outputs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from crystalflow.boltz2_gate import Boltz2AffinityGate


def find_pred_dir(name: str, roots: list[Path]) -> Path:
    for root in roots:
        p = root / name
        if (p / f"affinity_{name}.json").exists():
            return p
    raise FileNotFoundError(f"Missing Boltz-2 prediction for {name}")


def safe_auroc(y_true, y_score) -> float:
    y_t = np.asarray(y_true)
    y_s = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(y_t)) < 2 or not np.isfinite(y_s).all():
        return float("nan")
    return float(roc_auc_score(y_t, y_s))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("experiments/boltz2_panel_manifest.json"))
    ap.add_argument("--pred-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("./outputs"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    man = json.loads(args.manifest.read_text(encoding="utf-8"))
    complexes = man["complexes"] if isinstance(man, dict) else man
    gate = Boltz2AffinityGate()

    rows = []
    for m in complexes:
        nm = m["name"]
        pdir = find_pred_dir(nm, args.pred_dirs)
        dec = gate.evaluate_prediction_dir(pdir, nm, m["smiles"])
        conf = json.loads((pdir / f"confidence_{nm}_model_0.json").read_text(encoding="utf-8"))
        rows.append(dict(
            name=nm,
            target=m["target"],
            drug=m["drug"],
            label=int(m["label"]),
            P_bind=dec.p_bind,
            log10_IC50_uM=dec.log10_ic50_uM,
            pIC50=dec.pic50,
            IC50_nM=float((10.0 ** dec.log10_ic50_uM) * 1000.0),
            ligand_iptm=dec.ligand_iptm,
            confidence=float(conf.get("confidence_score", np.nan)),
            plddt=float(conf.get("complex_plddt", np.nan)),
            n_heavy_atoms=dec.n_heavy_atoms,
            exceeds_56_heavy_atoms=dec.exceeds_56_heavy_atoms,
            passed_strict_gate=dec.passed_strict_gate,
            passed_pose_gate=dec.passed_pose_gate,
        ))

    df = pd.DataFrame(rows)
    df["gate_score"] = df["P_bind"] * df["ligand_iptm"]
    print(df.sort_values(["target", "label", "P_bind"], ascending=[True, False, False]).to_string(index=False))
    for t in df["target"].unique():
        sub = df[df["target"] == t]
        print(f"  {t:<12s}: AUROC(P_bind)={safe_auroc(sub['label'], sub['P_bind']):.4f} | AUROC(lig_iptm)={safe_auroc(sub['label'], sub['ligand_iptm']):.4f}")
    tp = int(((df["label"] == 1) & df["passed_strict_gate"]).sum())
    fp = int(((df["label"] == 0) & df["passed_strict_gate"]).sum())
    fn = int(((df["label"] == 1) & (~df["passed_strict_gate"])).sum())
    tn = int(((df["label"] == 0) & (~df["passed_strict_gate"])).sum())
    print(f"  GLOBAL      : AUROC(P_bind)={safe_auroc(df['label'], df['P_bind']):.4f} | AUROC(P*iptm)={safe_auroc(df['label'], df['gate_score']):.4f} | StrictGate TP={tp}, FP={fp}, FN={fn}, TN={tn}")
    df.to_csv(args.out_dir / "boltz2_3d_gate_results.csv", index=False)


if __name__ == "__main__":
    main()
