"""Back-end Boltz-2 3D affinity gate with >56-atom OOD warning flag."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from rdkit import Chem


@dataclass
class GateDecision:
    name: str
    p_bind: float
    log10_ic50_uM: float
    pic50: float
    ligand_iptm: float
    n_heavy_atoms: int
    exceeds_56_heavy_atoms: bool
    passed_strict_gate: bool
    passed_pose_gate: bool


class Boltz2AffinityGate:
    """Dual-threshold (P_bind & ligand_iptm) 3D post-filter for Boltz-2 outputs.

    Contract & honest scope:
      - `passed_strict_gate`: P(bind) >= p_thresh AND ligand_iptm >= iptm_thresh.
      - `passed_pose_gate`: high 3D pose confidence only (ligand_iptm >= iptm_thresh).
        This flag measures pose confidence, NOT covalent chemistry or Cys528 bond formation.
      - `exceeds_56_heavy_atoms`: approximate RDKit heavy-atom guard flagging ligands above
        Boltz-2's 56-atom affinity training cap (note: upstream Boltz checks atom count after
        `Chem.RemoveHs`, which may retain explicit non-removable hydrogens).
    """

    def __init__(self, p_thresh: float = 0.50, iptm_thresh: float = 0.90, max_heavy_atoms: int = 56) -> None:
        self.p_thresh = float(p_thresh)
        self.iptm_thresh = float(iptm_thresh)
        self.max_heavy_atoms = int(max_heavy_atoms)

    @staticmethod
    def count_heavy_atoms(smiles: str) -> int:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smiles}")
        return int(mol.GetNumHeavyAtoms())

    @staticmethod
    def write_boltz2_yaml(
        out_path: Path,
        protein_chains: Sequence[tuple[str, str, str | None]],
        ligand_id: str,
        ligand_smiles: str,
    ) -> Path:
        """Writes a Boltz-2 YAML config enabling the native binding affinity property block."""
        if Chem.MolFromSmiles(ligand_smiles) is None:
            raise ValueError(f"Invalid SMILES: {ligand_smiles}")
        lines = ["version: 1", "sequences:"]
        for cid, seq, msa_path in protein_chains:
            lines += ["  - protein:", f"      id: {cid}", f"      sequence: {seq}"]
            if msa_path:
                lines.append(f"      msa: {msa_path}")
        lines += [
            "  - ligand:",
            f"      id: {ligand_id}",
            f"      smiles: '{ligand_smiles}'",
            "properties:",
            "  - affinity:",
            f"      binder: {ligand_id}",
        ]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out_path

    def evaluate_prediction_dir(self, pred_dir: Path, name: str, ligand_smiles: str) -> GateDecision:
        aff = json.loads((pred_dir / f"affinity_{name}.json").read_text(encoding="utf-8"))
        conf = json.loads((pred_dir / f"confidence_{name}_model_0.json").read_text(encoding="utf-8"))
        p_bind = float(aff["affinity_probability_binary"])
        val = float(aff["affinity_pred_value"])
        iptm = float(conf.get("ligand_iptm", 0.0))
        n_heavy = self.count_heavy_atoms(ligand_smiles)
        exceeds = n_heavy > self.max_heavy_atoms
        passed_pose = iptm >= self.iptm_thresh
        passed_strict = passed_pose and (p_bind >= self.p_thresh)
        return GateDecision(
            name=name,
            p_bind=p_bind,
            log10_ic50_uM=val,
            pic50=6.0 - val,
            ligand_iptm=iptm,
            n_heavy_atoms=n_heavy,
            exceeds_56_heavy_atoms=exceeds,
            passed_strict_gate=passed_strict,
            passed_pose_gate=passed_pose,
        )
