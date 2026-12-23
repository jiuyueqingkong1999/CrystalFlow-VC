"""Unit and adversarial contract tests for CrystalFlowWhiteBox v1.2 (runs via python or pytest without external data)."""
from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def _load_plugin_module():
    """Loads vcbench_plugin/crystalflow_whitebox.py with a minimal PerturbationModel stub if VCBench is absent."""
    repo_root = Path(__file__).resolve().parents[1]
    plugin_path = repo_root / "vcbench_plugin" / "crystalflow_whitebox.py"

    if "VCBench.modelcore.models.base" not in sys.modules:
        import lightning as L

        vc_pkg = types.ModuleType("VCBench")
        mc_pkg = types.ModuleType("VCBench.modelcore")
        md_pkg = types.ModuleType("VCBench.modelcore.models")
        base_mod = types.ModuleType("VCBench.modelcore.models.base")

        class _StubPerturbationModel(L.LightningModule):
            def __init__(self, datamodule=None, lr=1e-3, wd=0.0, use_mask=False, use_control_mask=False, **kwargs):
                super().__init__()
                self.datamodule = datamodule
                self.lr = lr
                self.wd = wd
                self.use_mask = use_mask
                self.use_control_mask = use_control_mask

            def _get_mask(self, batch):
                return None

            def auto_mse(self, pred, obs, mask=None):
                return (pred - obs).square().mean()

        base_mod.PerturbationModel = _StubPerturbationModel
        sys.modules["VCBench"] = vc_pkg
        sys.modules["VCBench.modelcore"] = mc_pkg
        sys.modules["VCBench.modelcore.models"] = md_pkg
        sys.modules["VCBench.modelcore.models.base"] = base_mod

    spec = importlib.util.spec_from_file_location("crystalflow_whitebox_tested", str(plugin_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load_plugin_module()
CrystalFlowWhiteBox = MOD.CrystalFlowWhiteBox


def _make_synthetic_dm(n_covs: int = 2, n_perts: int = 8, n_genes: int = 32, modality: str = "gene"):
    rng = np.random.default_rng(42)
    pert_rows, ctrl_rows = [], []
    X_pert_list, X_ctrl_list = [], []
    emb_map = {}

    if modality == "gene":
        pert_names = [f"G{i}" for i in range(n_perts)]
        for name in pert_names:
            emb_map[name] = rng.normal(size=16).astype(np.float32)
    elif modality == "env":
        pert_names = ["IFNB"]
        emb_map = {"": np.array([1.0, 0.0], dtype=np.float32), "IFNB": np.array([0.0, 1.0], dtype=np.float32)}
    else:
        pert_names = [f"D{i}" for i in range(n_perts)]
        for name in pert_names:
            emb_map[name] = (rng.random(32) > 0.7).astype(np.float32)

    for c in range(n_covs):
        cov_name = f"cov_{c}"
        base = np.maximum(rng.normal(loc=1.5 + 0.5 * c, scale=0.3, size=n_genes), 0.0).astype(np.float32)
        for _ in range(12):
            x = np.maximum(base + rng.normal(scale=0.1, size=n_genes), 0.0).astype(np.float32)
            x[rng.random(n_genes) < 0.3] = 0.0
            X_ctrl_list.append(x)
            ctrl_rows.append({"cell_cluster": cov_name})
        for p in pert_names:
            shift = rng.normal(scale=0.4, size=n_genes).astype(np.float32)
            for _ in range(6):
                x = np.maximum(base + shift + rng.normal(scale=0.1, size=n_genes), 0.0).astype(np.float32)
                X_pert_list.append(x)
                row = {"cell_cluster": cov_name, "gene_pt": "", "drug_pt": "", "env_pt": ""}
                if modality == "gene":
                    row["gene_pt"] = p
                elif modality == "env":
                    row["env_pt"] = p
                else:
                    row["drug_pt"] = p
                pert_rows.append(row)

    tr = types.SimpleNamespace(
        comb_delim="+",
        gene_map=emb_map if modality == "gene" else {},
        drug_map=emb_map if modality == "drug" else {},
        env_map=emb_map if modality == "env" else {},
        cov_maps=None,
    )
    ds = types.SimpleNamespace(
        transform=tr,
        gene_key="gene_pt",
        drug_key="drug_pt",
        env_key="env_pt",
        cov_keys=["cell_cluster"],
        pert_obs=pd.DataFrame(pert_rows),
        control_obs=pd.DataFrame(ctrl_rows),
        X_pert=np.stack(X_pert_list, axis=0),
        X_ctrl=np.stack(X_ctrl_list, axis=0),
    )
    return types.SimpleNamespace(train_dataset=ds, sample_mode="cell"), emb_map


class TestCrystalFlowWhiteBoxPlugin(unittest.TestCase):
    def test_cdist_batch_size_and_permutation_invariance(self):
        """Regression test for PyTorch cdist N=25 algorithm switch (batch size 1 vs 26 vs 64)."""
        dm, emb_map = _make_synthetic_dm(n_covs=2, n_perts=6, n_genes=64, modality="gene")
        model = CrystalFlowWhiteBox(datamodule=dm)
        model.fit_from_dataset()

        q = torch.full((1, 64), 5.0)
        model._cov_ctrl_centroids = torch.cat([q + 1e-5, q.clone()], dim=0)
        g_emb = torch.tensor(emb_map["G0"], dtype=torch.float32)[None, None, :]

        def _batch(n: int):
            return {
                "control_cell_counts": q.repeat(n, 1),
                "gene_pert": g_emb.repeat(n, 1, 1),
                "gene_pert_len": torch.ones(n, dtype=torch.long),
            }

        p1 = model.predict(_batch(1))
        p26 = model.predict(_batch(26))
        p64 = model.predict(_batch(64))
        p256 = model.predict(_batch(256))
        self.assertTrue(torch.allclose(p1[0], p26[0], atol=1e-6))
        self.assertTrue(torch.allclose(p1[0], p64[0], atol=1e-6))
        self.assertTrue(torch.allclose(p1[0], p256[0], atol=1e-6))

        rng = torch.Generator().manual_seed(0)
        ctrl_mix = torch.rand((32, 64), generator=rng) * 3.0
        b_orig = {
            "control_cell_counts": ctrl_mix,
            "gene_pert": g_emb.repeat(32, 1, 1),
            "gene_pert_len": torch.ones(32, dtype=torch.long),
        }
        perm = torch.randperm(32, generator=rng)
        inv = perm.argsort()
        b_perm = {k: v[perm] for k, v in b_orig.items()}
        self.assertTrue(torch.allclose(model.predict(b_perm)[inv], model.predict(b_orig), atol=1e-6))

    def test_hurdle_overflow_and_allzero_hash_safety(self):
        """Verify extreme finite inputs never suppress q_on=1 induction and all-zero gene 0 does not force u=0."""
        dm, _ = _make_synthetic_dm(n_covs=1, n_perts=5, n_genes=4, modality="gene")
        model = CrystalFlowWhiteBox(datamodule=dm)
        stats = {
            "mu0": torch.tensor([1.0, 0.0, 0.5, 0.0]),
            "p_nz": torch.tensor([1.0, 0.0, 0.5, 0.0]),
            "mu_nz": torch.tensor([1.0, 1.0, 1.0, 1.0]),
        }
        x_huge = torch.tensor([[1e20, 0.0, 1.0, 0.0]])
        d_huge = torch.tensor([[0.0, 2.0, -0.2, 0.0]])
        out_huge = model._apply_physical_hurdle(x_huge, d_huge, stats)
        self.assertTrue(bool(torch.isfinite(out_huge).all()))
        self.assertAlmostEqual(out_huge[0, 0].item(), 14.0, places=5)
        self.assertAlmostEqual(out_huge[0, 1].item(), 2.0, places=5)

        x_zero = torch.zeros((10, 4))
        d_tiny = torch.full((10, 4), 0.002)
        out_zero = model._apply_physical_hurdle(x_zero, d_tiny, stats)
        self.assertLess(out_zero[:, 0].mean().item(), 0.05)

    def test_cgt_contracts_and_ood_norm_bounding(self):
        """Verify CGT rejects unsupported combos/unseen perts cleanly and bounds extreme OOD queries."""
        dm, emb_map = _make_synthetic_dm(n_covs=4, n_perts=1, n_genes=16, modality="env")
        model = CrystalFlowWhiteBox(datamodule=dm)
        model.fit_from_dataset()
        self.assertEqual(model._transport_mode, "cgt_unseen_context")

        bad_combo = {
            "control_cell_counts": torch.zeros((2, 16)),
            "env_pert": torch.ones((2, 2, 2)),
            "env_pert_len": torch.tensor([2, 2]),
        }
        with self.assertRaises(NotImplementedError):
            model.predict(bad_combo)

        bad_unseen = {
            "control_cell_counts": torch.zeros((2, 16)),
            "env_pert": torch.tensor([[[9.0, 9.0]], [[9.0, 9.0]]]),
            "env_pert_len": torch.tensor([1, 1]),
        }
        with self.assertRaises(NotImplementedError):
            model.predict(bad_unseen)

        ood_batch = {
            "control_cell_counts": torch.full((2, 16), 1e6),
            "env_pert": torch.from_numpy(np.stack([emb_map["IFNB"], emb_map["IFNB"]], axis=0))[:, None, :],
            "env_pert_len": torch.tensor([1, 1]),
        }
        out_ood = model.predict(ood_batch)
        self.assertTrue(bool(torch.isfinite(out_ood).all()))
        self.assertGreaterEqual(float(out_ood.min()), 0.0)
        self.assertLessEqual(float(out_ood.max()), 14.0)

        # Directly verify active CGT correction obeys max_k_norm bound (unclipped by hurdle)
        m_unclipped = CrystalFlowWhiteBox(datamodule=dm, use_hurdle_transport=False)
        m_unclipped.fit_from_dataset()
        k_ifnb = MOD._vec_key(emb_map["IFNB"])
        m_unclipped._cgt_models[k_ifnb] = {
            "c_mu": torch.zeros(16),
            "d_mu": torch.zeros(16),
            "Ct": torch.eye(4, 16),
            "W_d": torch.ones((4, 16)),
            "scale_k": torch.tensor(1.0),
            "max_k_norm": torch.tensor(2.0),
        }
        x_far = torch.full((1, 16), 1e5)
        b_far = {
            "control_cell_counts": x_far,
            "env_pert": torch.from_numpy(emb_map["IFNB"])[None, None, :],
            "env_pert_len": torch.tensor([1]),
        }
        # Max possible |0.5 * kq @ W_d| when ||kq|| <= 2.0 and ||W_d[:, j]|| = 2.0 is 0.5 * 2.0 * 2.0 = 2.0
        delta_obs = m_unclipped.predict(b_far) - x_far
        self.assertLessEqual(float(delta_obs.abs().max()), 2.05)

    def test_unsupported_flags_and_checkpoint_roundtrip(self):
        """Verify unsupported masks/modes raise cleanly and custom checkpoint hooks round-trip bit-exactly."""
        with self.assertRaises(NotImplementedError):
            CrystalFlowWhiteBox(use_mask=True)
        with self.assertRaises(NotImplementedError):
            CrystalFlowWhiteBox(use_control_mask=True)
        with self.assertRaises(NotImplementedError):
            CrystalFlowWhiteBox(use_cell_emb=True)
        with self.assertRaises(ValueError):
            CrystalFlowWhiteBox(transport_mode="invalid")

        dm, emb_map = _make_synthetic_dm(n_covs=2, n_perts=6, n_genes=16, modality="drug")
        m1 = CrystalFlowWhiteBox(datamodule=dm)
        m1.fit_from_dataset()
        ckpt = {}
        m1.on_save_checkpoint(ckpt)

        m2 = CrystalFlowWhiteBox(datamodule=dm)
        m2.on_load_checkpoint(ckpt)

        batch = {
            "control_cell_counts": torch.rand((8, 16)),
            "drug_pert": torch.tensor(emb_map["D0"], dtype=torch.float32)[None, None, :].repeat(8, 1, 1),
            "drug_pert_len": torch.ones(8, dtype=torch.long),
        }
        self.assertTrue(torch.equal(m1.predict(batch), m2.predict(batch)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
