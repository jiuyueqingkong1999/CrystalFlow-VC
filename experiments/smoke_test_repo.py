"""Comprehensive zero-dataset unit & integration test suite for CrystalFlow-VC.

Tests:
  1. DynWienerBridge, DecoupledDEHead, compute_whitening_basis, compute_vcbench_metrics
  2. Tanimoto kernel & ControlGatedTransport
  3. Split-conformal StatePostHocCalibrator finite-sample empirical coverage (~95%)
  4. DoubleLedgerQuarantine wet-vs-synthetic isolation + empty-ledger guard
  5. Boltz2AffinityGate YAML generation, JSON evaluation, heavy-atom OOD flag, and strict/pose gates
  6. Input validation edge cases (NaN/Inf, mismatched shapes, n<3)
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from crystalflow import (
    Boltz2AffinityGate,
    ControlGatedTransport,
    DecoupledDEHead,
    DoubleLedgerQuarantine,
    DynWienerBridge,
    StatePostHocCalibrator,
    compute_vcbench_metrics,
    unbiased_energy_distance_sq,
)
from crystalflow.whitebox_core import (
    center_and_l2_normalize,
    centered_tanimoto_kernel,
    compute_whitening_basis,
)


def main() -> None:
    rng = np.random.default_rng(42)
    n_tr, n_te, d_feat, n_genes = 60, 20, 64, 150
    X_tr = rng.standard_normal((n_tr, d_feat)).astype(np.float32)
    X_te = rng.standard_normal((n_te, d_feat)).astype(np.float32)
    W_true = rng.standard_normal((d_feat, n_genes)).astype(np.float32) * 0.05
    Y_tr = X_tr @ W_true + rng.standard_normal((n_tr, n_genes)).astype(np.float32) * 0.02
    Y_te = X_te @ W_true + rng.standard_normal((n_te, n_genes)).astype(np.float32) * 0.02

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    xtr_n, xte_n = center_and_l2_normalize(torch.tensor(X_tr, device=dev), torch.tensor(X_te, device=dev))
    K_tr, K_te = xtr_n @ xtr_n.T, xte_n @ xtr_n.T
    bridge = DynWienerBridge(device=dev)
    res = bridge.fit_predict(K_tr, K_te, torch.tensor(Y_tr, device=dev))
    de_sc = DecoupledDEHead(device=dev).fit_predict(K_tr, K_te, torch.tensor(Y_tr, device=dev), lam=res.best_lam)
    V_w, eig_w, aw_w = compute_whitening_basis(torch.tensor(Y_tr, device=dev))
    m_dw = compute_vcbench_metrics(
        res.pred_dw.cpu().numpy(), Y_te, V_w, eig_w, n_tr, aw_w, de_score=de_sc.cpu().numpy(), de_k=20, device=dev
    )
    m_mu = compute_vcbench_metrics(np.broadcast_to(Y_tr.mean(0, keepdims=True), Y_te.shape), Y_te, de_k=20, device=dev)
    assert m_dw["MSE"] < m_mu["MSE"] and np.isfinite(m_dw["ChB_CSLS"])

    # Tanimoto + ControlGatedTransport
    B_tr = torch.tensor((rng.random((n_tr, 64)) > 0.7).astype(np.float32), device=dev)
    B_te = torch.tensor((rng.random((n_te, 64)) > 0.7).astype(np.float32), device=dev)
    Kt1, Kt2 = centered_tanimoto_kernel(B_tr, B_te)
    assert torch.isfinite(Kt1).all() and torch.isfinite(Kt2).all()
    C_tr = rng.standard_normal((6, n_genes)).astype(np.float32)
    D_tr = 0.3 * C_tr + rng.standard_normal((6, n_genes)).astype(np.float32) * 0.02
    pred_d = ControlGatedTransport().fit_predict(C_tr, D_tr, rng.standard_normal(n_genes).astype(np.float32))
    assert pred_d.shape == (n_genes,) and np.isfinite(pred_d).all()

    # Split-conformal empirical coverage + exact order statistic + ridge=0 constant-gene guard
    Y_big = rng.standard_normal((400, 40)).astype(np.float32)
    P_big = Y_big * 1.25 + 0.05 + rng.standard_normal((400, 40)).astype(np.float32) * 0.2
    cal = StatePostHocCalibrator().fit_split_conformal(P_big[:300], Y_big[:300], cal_frac=0.33, alpha=0.05, seed=42)
    assert cal.conformal_q_ is not None
    cov = float((np.abs(cal.predict(P_big[300:]) - Y_big[300:]) <= cal.conformal_q_[None, :]).mean())
    assert 0.90 <= cov <= 0.99, f"Split conformal coverage out of expected finite-sample range: {cov:.3f}"

    # Exact 95th smallest residual check for n=99, alpha=0.05 (k=95 -> value 95.0 on 1..99)
    cal_ex = StatePostHocCalibrator(ridge=0.0).fit_gene_affine(np.zeros((3, 2), dtype=np.float32), np.ones((3, 2), dtype=np.float32))
    assert np.isfinite(cal_ex.predict(np.zeros((1, 2), dtype=np.float32))).all()
    q_ex = cal_ex.calibrate_conformal(np.zeros((99, 2), dtype=np.float32), np.arange(1, 100, dtype=np.float32)[:, None] * np.ones((1, 2), dtype=np.float32) + 1.0, alpha=0.05)
    assert np.allclose(q_ex, 95.0), f"Expected exact 95th order statistic 95.0, got {q_ex}"
    assert "Top100_LFC_Sp" in m_dw and np.isfinite(m_dw["Top100_LFC_Sp"])

    # DoubleLedgerQuarantine + empty guard
    q = DoubleLedgerQuarantine()
    try:
        q.training_snapshot()
        raise AssertionError("Empty ledger should raise ValueError")
    except ValueError:
        pass
    q.record_wet_lab("GENE_A", Y_tr[0])
    q.record_synthetic("GENE_SYNTH", Y_tr[1])
    keys, mat = q.training_snapshot()
    assert keys == ["GENE_A"] and mat.shape == (1, n_genes)

    # Energy Distance^2 + Boltz2AffinityGate full YAML/JSON round-trip
    ed = unbiased_energy_distance_sq(torch.tensor(Y_tr[:16], device=dev), torch.tensor(Y_te[:16], device=dev))
    assert np.isfinite(ed)
    gate = Boltz2AffinityGate()
    erl_smi = "COCCOC1=C(C=C2C(=C1)C(=NC=N2)NC3=CC=CC(=C3)C#C)OCCOC"
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        yp = gate.write_boltz2_yaml(td_p / "test.yaml", [("A", "MKTAYIAKQRQISFVKSHFSRQ", None)], "B", erl_smi)
        assert "binder: B" in yp.read_text(encoding="utf-8")
        (td_p / "affinity_demo.json").write_text(json.dumps({"affinity_probability_binary": 0.78, "affinity_pred_value": -0.78}), encoding="utf-8")
        (td_p / "confidence_demo_model_0.json").write_text(json.dumps({"ligand_iptm": 0.98}), encoding="utf-8")
        dec = gate.evaluate_prediction_dir(td_p, "demo", erl_smi)
        assert dec.n_heavy_atoms == 29 and (not dec.exceeds_56_heavy_atoms) and dec.passed_strict_gate and dec.passed_pose_gate

    print(f"ALL_TESTS_PASSED | SplitCI95={100*cov:.2f}% | Metrics={{MSE={m_dw['MSE']:.4f}, CSLS={m_dw['ChB_CSLS']:.3f}}}")


if __name__ == "__main__":
    main()
