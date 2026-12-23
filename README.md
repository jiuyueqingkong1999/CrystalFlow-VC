# CrystalFlow-VC (`v1.2.0`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25552858.svg)](https://doi.org/10.5281/zenodo.25552858)
[![CI](https://github.com/jiuyueqingkong1999/CrystalFlow-VC/actions/workflows/ci.yml/badge.svg)](https://github.com/jiuyueqingkong1999/CrystalFlow-VC/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Calibrated White-Box Virtual Cell Verification, 4-Track `VCBench` Plugin, Foundation-Model Post-Hoc Calibration, and Back-End 3D Physical Affinity Gating**

> *A lightweight, zero-pretraining, zero-validation-leakage white-box perturbation modeling & verification framework providing (1) `CrystalFlowWhiteBox v1.2` — a drop-in `maoxinjie/VCBench` plugin verified across **all 4 official tracks** (`Genetic`, `Chemical`, `Patient`, `Context`) and **all 5 official data packages** using unmodified vendored `VCBench._vendor.cell_eval` (`0.6.6`, `pdex==0.1.28`), (2) non-destructive post-hoc calibration for virtual cell foundation models (`STATE`), (3) control-gated cytokine transport (`PBMC`) and a decoupled `DE-Head`, (4) Double-Ledger Quarantine against recursive self-feeding collapse, and (5) a back-end `Boltz-2` 3D physical affinity gate.*

---

## 1. `CrystalFlowWhiteBox v1.2` — Official `VCBench._vendor.cell_eval` Verification (All 4 Tracks, 5 Official Datasets)

**Architecture (`vcbench_plugin/crystalflow_whitebox.py`):**
- **Per-Covariate Closed-Form Empirical-Bayes Spectral Wiener / Binary Tanimoto** (`Genetic` & `Chemical` tracks): fits strictly on `datamodule.train_dataset` in `on_fit_start()` (zero validation/test label leakage, zero `drop_last` sample loss), with padding-safe binary Tanimoto for drugs and damped additive epistasis for 2-gene combinations.
- **Radius-Bounded `ControlGatedTransport` (`CGT`)** (`Patient` & `Context` tracks): closed-form train-only LOO kernel ridge mapping training control centroids to perturbation deltas, with training-calibrated 3× kernel-norm OOD bounding and explicit rejection of unsupported multi-perturbation / no-fallback queries.
- **Constant-Quantum Burst-Amplitude + Burst-Frequency Physical Hurdle**: shifts expressed cells additively (`ctrl + delta`), scales down-regulated expressed cells multiplicatively (`0 <= ratio <= 1`), and deterministically activates sparse zero-expression cells at rate `q_on = clip(delta / v_on, 0, 1)` to a gene-independent activation quantum `v_on = max(hurdle_min_expr, delta)` (`hurdle_min_expr = 0.25`, outputs bounded to `[0, 14]`), eliminating cross-gene `expm1(mu_nz)/mu_nz` LFC distortion while keeping tiny noise shifts (`delta ~ 0.002`) sparse (`q_on ~ 0.008`, >99% zeros in expectation under approximately uniform hash activation across distinct cells) and approximately preserving expected shifts under matched control statistics, fixed shift `delta`, uniform hash activation, and unclipped interior values.
- **Verified Contracts**: strictly single-cell batch-size invariant (`compute_mode="donot_use_mm_for_euclid_dist"`; verified at `B=1/26/64/256` in `tests/test_vcbench_plugin.py` and across all 5 live datasets, `max_abs_diff < 1e-5`), row-permutation invariant, bit-exact `.ckpt` save/reload (`max_abs_diff = 0.0`), and end-to-end compatible with unmodified `src/VCBench/modelcore/train.py` (`callbacks=default`, `RobustModelCheckpoint(monitor="val_loss_epoch")`).

### Official `cell_eval` (`0.6.6`, `pdex==0.1.28` Wilcoxon) Results ([`results/vcbench_official_cell_eval.csv`](results/vcbench_official_cell_eval.csv))

> **Protocol Provenance & Honest Scope Caveats (Read Before Comparing):**
> 1. **Official Scorer, Single-Seed Default Splits**: Every row below was generated via unmodified `maoxinjie/VCBench` (`2026-12-16` upstream, `PertDataModule` + `VCBench._vendor.cell_eval 0.6.6` + `pdex==0.1.28`, single `seed=42`, RTX 5060 Laptop GPU) on the 5 official Google Drive `.h5ad` packages. This is **not** a reproduction of the 3-seed multi-split scFM-guided W&B sweep reported in `maoxinjie/VCBench-demo`.
> 2. **`Kang2018` Split Manifest**: The official `Kang2018_CD4Tcells_stack_split.h5ad` package contains **3 training donors** (`patient_1244, patient_1256, patient_1488`) and **5 disjoint unseen test donors** (`patient_101, patient_1015, patient_1016, patient_1039, patient_107`), whereas `VCBench-demo` Fig. 2f reports a 6-train / 2-test split; direct cross-split comparisons require matched baselines on the same split.
> 3. **`Norman2019` `combo_unseen0` Stratum**: In `norman2019_comb_stack.h5ad`, `combo_unseen0` contains 69 combinations whose exact combination labels also appear in `train` (held-out cells of seen combos; `CrystalFlowWhiteBox` uses exact training lookup when present). True unseen-combination generalization is measured by **`combo_unseen1`** (1 unseen gene), **`combo_unseen2`** (2 unseen genes — zero-shot double combo), and **`single_unseen1`**.
> 4. **Dataset-Dependent Trade-Offs**: Performance is strongest on combinatorial `Norman2019` (`DE ov@50`, `PDCorr`, `Pert. cos`), `Replogle K562` (`DE ov@50 = 0.167`, `DE ov@200 = 0.192`, `de_nsig = 332 vs 392`), `Kang2018` (`DE dir = 0.995`, `DE-LFC = 0.970`), and `McFarland2020` (`Pert. cos = 0.975`, `DE dir = 0.870`), while remaining modest on `SciPlex3` (`DE ov@50 = 0.068`, `DE dir = 0.622`, `de_nsig` overprediction `171.4 vs 56.3`) and `DE-LFC` across `Norman` combination strata (`0.463–0.614`).

| Track | Official Dataset & Stratum | Mode | MSE ↓ | PDCorr ↑ | DE ov@50 ↑ | DE ov@200 ↑ | DE dir. ↑ | DE-LFC ↑ | Pert. cos ↑ | `de_nsig` (Pred / Real) | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Genetic** | **Norman2019** `combo_unseen2` *(0/2 genes seen)* | `per_cov` | 0.00831 | **0.623** | **0.182** | **0.207** | 0.777 | 0.614 | **0.799** | 429.2 / 223.3 | 134.3 |
| **Genetic** | **Norman2019** `combo_unseen1` *(1/2 genes seen)* | `per_cov` | 0.00631 | 0.707 | **0.196** | 0.160 | 0.785 | 0.537 | 0.856 | 468.5 / 225.4 | 134.3 |
| **Genetic** | **Norman2019** `combo_unseen0` *(seen combos)* | `per_cov` | 0.00134 | 0.889 | **0.232** | **0.302** | 0.792 | 0.463 | **0.991** | 223.7 / 124.5 | 134.3 |
| **Genetic** | **Norman2019** `single_unseen1` *(unseen singles)* | `per_cov` | 0.00461 | 0.315 | 0.069 | 0.065 | 0.669 | 0.387 | 0.598 | 528.6 / 187.7 | 134.3 |
| **Genetic** | **Replogle K562** *(100 unseen single genes)* | `per_cov` | 0.00869 | 0.390 | **0.167** | **0.192** | 0.735 | 0.457 | 0.641 | 332.1 / 392.1 | 115.5 |
| **Chemical** | **SciPlex3** *(3-line avg: A549/K562/MCF7)* | `per_cov` | 0.00200 | 0.299 | 0.068 | 0.066 | 0.622 | 0.399 | 0.582 | 171.4 / 56.3 | 97.3 |
| **Patient** | **Kang2018** *(5 unseen donors, IFN-β `env_pt`)* | `cgt` | **0.00100** | **0.947** | **0.792** | **0.678** | **0.995** | **0.970** | N/A *(1 pert)* | 128.8 / 78.8 | 34.4 |
| **Context** | **McFarland2020** *(20 unseen lines, 3 drugs)* | `cgt` | 0.02703 | 0.497 | 0.088 | 0.124 | **0.870** | 0.377 | **0.975** | 127.0 / 81.6 | 135.7 |

*(Full 17-row table including per-line `SciPlex3` A549/K562/MCF7 and per-donor `Kang2018` breakdowns is committed in [`results/vcbench_official_cell_eval.csv`](results/vcbench_official_cell_eval.csv); official `train.py` commands for all 5 datasets are in [`vcbench_plugin/official_run_commands.md`](vcbench_plugin/official_run_commands.md).)*

---

## 2. Summary of All Repository Modules & Artifacts

| Component | Committed CSV / Manifest | Runnable Script | Headline Verified Result |
|---|---|---|---|
| **A. `CrystalFlowWhiteBox v1.2` Official `VCBench` Plugin** (5 datasets, 4 tracks) | [`results/vcbench_official_cell_eval.csv`](results/vcbench_official_cell_eval.csv) | [`vcbench_plugin/crystalflow_whitebox.py`](vcbench_plugin/crystalflow_whitebox.py) + [`tests/test_vcbench_plugin.py`](tests/test_vcbench_plugin.py) | Verified via unmodified official `VCBench._vendor.cell_eval` (`0.6.6`, `pdex==0.1.28`) & official `train.py` Hydra CLI; `Norman2019` `combo_unseen2` `PDCorr 0.623 / DE ov@50 0.182 / Pert. cos 0.799`; `Replogle` `DE ov@50 0.167`; `Kang2018` `DE dir 0.995 / DE-LFC 0.970`; `McFarland2020` `DE dir 0.870 / Pert. cos 0.975` |
| **B. Historical 12-Epoch Zero-Val Custom Head-to-Head (`v1.0 ctrl+delta`)** | [`results/vcbench_neural_head2head.csv`](results/vcbench_neural_head2head.csv) & [`results/vcbench_plugin_verified.csv`](results/vcbench_plugin_verified.csv) | [`experiments/run_vcbench_head2head.py`](experiments/run_vcbench_head2head.py) | Legacy `v1.0` (`ctrl + delta`, custom pseudobulk `DEOver`, not official Wilcoxon `cell_eval`): beats 12-ep zero-val built-in NNs on `Norman2019` (`MSE 0.00296`) & `SciPlex3` (`MSE 0.00186`), slashes single-cell `ED²` by `-94.5%` to `-96.8%` |
| **C. *Cell* 2026 `STATE` Calibration & Zero-Target `LOCO`** (`K562`, `HepG2`, `RPE1`, `Jurkat`) | Pre-generated figures ([Fig. 2](assets/fig2_state_4lines_family.png), [Fig. 3](assets/fig3_state_singlecell_loco.png)) | [`experiments/run_state_calibration.py`](experiments/run_state_calibration.py) | `STATE + CF-MM (Fusion)` reduces single-cell `ED²` by **-21.1% to -28.4%** (`clip >= 0`, Fig. 3; **-24.9% to -32.1%** unclipped); zero-target `LOCO GeneAffine` fixes `STATE` amplitude overshoot (`4/4` MSE & `PDCorr`) |
| **D. Cytokine `LOCO` (`PBMC`) & Single-Drug `DE-Head`** (`SciPlex3`) | Pre-generated figure ([Fig. 4](assets/fig4_pbmc_and_dehead.png)) | [`experiments/run_pbmc_and_drug_dehead.py`](experiments/run_pbmc_and_drug_dehead.py) | `CF-CtrlGate` cuts Kang 2018 IFN-β `PBMC` 7-lineage `LOCO` MSE by **-68.2%** (`0.0394 → 0.0125`) & `ED²` by **-62.5%** vs. flat `PDC` mean lookup; separate `DE-Head` lifts `SciPlex3` custom `DEOver@100` (`0.550 → 0.616`) |
| **E. Back-End `Boltz-2` 3D Affinity Gate** (15 real `Tahoe-100M` complexes) | [`results/boltz2_3d_gate_results.csv`](results/boltz2_3d_gate_results.csv) + [`experiments/boltz2_panel_manifest.json`](experiments/boltz2_panel_manifest.json) | [`experiments/run_boltz2_3d_gate_audit.py`](experiments/run_boltz2_3d_gate_audit.py) | Global `AUROC(P_bind) = 0.9815`, `AUROC(P*iptm) = 0.9815` (`FKBP12+FRB = 1.000`, `EGFR = 1.000`, `XPO1 P_bind = 0.667`, `XPO1 lig_iptm = 1.000`); descriptive strict gate (`P>=0.50 & iptm>=0.90`): `TP=5, FP=0, FN=1, TN=9` |
| **F. Double-Ledger Quarantine** | Pre-generated figure ([Fig. 6](assets/fig6_quarantine_active_loop.png)) | [`experiments/run_quarantine_demo.py`](experiments/run_quarantine_demo.py) | Segregating wet-lab vs. synthetic predictions prevents recursive split-conformal coverage collapse |

---

## 3. Historical `v1.0` (`ctrl + delta`) Custom 12-Epoch Zero-Val Head-to-Head

> **Separation Notice:** The table below preserves our earlier **v1.0 (`ctrl + delta`, without physical hurdle)** head-to-head against built-in `VCBench` neural models trained under a fixed **12-epoch zero-validation protocol** (`limit_val_batches=0`, seed 42, custom pseudobulk `DEOver` based on top-`k` `|delta|` rather than official Wilcoxon `cell_eval` DEG overlap). For current `v1.2` official `cell_eval` numbers, refer to **Section 1** above.

| Dataset | Model | MSE ↓ | MAE ↓ | PDCorr ↑ | ChB-CSLS ↑ | Custom `DEOver@100` ↑ | Single-Cell ED² ↓ | Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Norman2019** (151 conds) | `VCBench-LinearAdd` (best 12-ep NN) | 0.00323 | 0.01768 | 0.700 | 0.917 | 0.657 | 1.760 | 70.6 |
| | `VCBench-LatentAdd` / `Biolord` / `CPA` | 0.00351 / 0.00417 / 0.00702 | 0.0314 / 0.0177 / 0.0219 | 0.698 / 0.628 / 0.350 | 0.914 / 0.816 / 0.513 | 0.654 / 0.604 / 0.491 | 5.272 / 5.439 / 5.528 | 71.6 / 76.4 / 85.1 |
| | `CrystalFlowWhiteBox v1.0` (`ctrl+delta`) | **0.00296** | **0.01492** | **0.712** | **0.919** | **0.663** | **0.563** | **19.6** |
| **Replogle K562** (100 unseen) | `VCBench-LatentAdd` (best 12-ep NN) | 0.00793 | 0.05667 | 0.469 | 0.685 | 0.311 | 11.488 | 151.5 |
| | `CrystalFlowWhiteBox v1.0` (`ctrl+delta`) | 0.00875 | 0.06344 | 0.375 | 0.699 | 0.274 | **0.369 (-96.8%)** | **19.9** |
| **SciPlex3** (3 lines × 38 drugs) | `VCBench-LatentAdd` (best 12-ep NN) | 0.00233 | 0.02724 | 0.350 | 0.850 | 0.400 | 4.120 | 136.9 |
| | `CrystalFlowWhiteBox v1.0` (`ctrl+delta`) | **0.00186** | **0.01229** | 0.288 | 0.756 | **0.516** | **0.227 (-94.5%)** | **11.7** |

![VCBench Head-to-Head](assets/fig1_vcbench_head2head.png)

---

## 4. Plug-In Calibration on Official *Cell* 2026 `STATE`, Cytokine `LOCO`, `Boltz-2` 3D Gate & Quarantine

- **Plug-in `STATE` Calibration (4 Cell Lines)**: `STATE + CF-MM (Fusion)` shifts `STATE`'s single-cell clouds non-destructively using train-only `GeneAffine` calibration + orthogonal `ESM-2`/`DepMap(-target)` priors, cutting single-cell `ED²` by **-21.1% to -28.4%** (`clip >= 0`, Fig. 3) and fixing `STATE` overshoot in zero-target `LOCO` (`4/4` MSE & `PDCorr`).
- **Control-Gated Transport (`PBMC` IFN-β 7-Lineage `LOCO`)**: cuts MSE by **-68.2%** (`0.0394 → 0.0125`) and `ED²` by **-62.5%** (`7/7` cell types).
- **Back-End `Boltz-2` 3D Affinity Gate** ([`results/boltz2_3d_gate_results.csv`](results/boltz2_3d_gate_results.csv)): evaluated descriptively on 15 selected `Tahoe-100M` complexes (`Boltz 2.2.1`, `seed=42`). Global `AUROC(P_bind) = 0.9815`, `AUROC(P*iptm) = 0.9815`; strict dual threshold (`P(bind) >= 0.50 & ligand_iptm >= 0.90`) yields `TP=5, FP=0, FN=1, TN=9` (single FN is reversible covalent `Selinexor` on `XPO1 Cys528`; ligands >56 heavy atoms are flagged).
- **Double-Ledger Quarantine**: strictly separates wet-lab observations from synthetic predictions ([`experiments/run_quarantine_demo.py`](experiments/run_quarantine_demo.py)), preventing recursive calibration collapse.

![STATE 4-Line Family Calibration](assets/fig2_state_4lines_family.png)

![STATE Single-Cell ED2 and LOCO](assets/fig3_state_singlecell_loco.png)

![PBMC Cytokine LOCO and Single-Drug DE-Head](assets/fig4_pbmc_and_dehead.png)

![Boltz-2 3D Physical Affinity Gate](assets/fig5_boltz2_3d_gate.png)

![Double-Ledger Quarantine Active Loop](assets/fig6_quarantine_active_loop.png)

---

## 5. Honest Negative Results & Scope Limitations

| Tested Module | Ruling | Diagnosis |
|---|---|---|
| `CollecTRI` static TF regulon kernel | `PRUNED_NO_GAIN` | Auto-weighted to `0.0` across 5/5 folds |
| `DepMap` fusion at small `n` (`Norman` `n=68` singles) | `PRUNED_NO_GAIN` | Small-sample variance hurts unseen strata; disable `DepMap` when `n < 200` |
| Cross-cell-line drug averaging (`SciPlex3`) | `PRUNED_NO_GAIN` | Erases cell-line potency scaling; replaced by per-covariate modeling |
| Cross-lineage perturbation-specific residuals (`STATE LOCO`) | `PRUNED_NO_GAIN` | Does not transfer across cell lines; only systematic `GeneAffine` transfers |
| Multiplicative-in-`log1p` up-regulation hurdle (`v1.1` draft) | `PRUNED_NO_GAIN` | Exponentially inflated `exp(X)-1` raw LFC on high-expression genes; replaced by Burst-Amplitude + Burst-Frequency hurdle |
| SGD neural plug-in (`CF-NeuralPlugin` MLP on `VCBench`) | `PRUNED_NO_GAIN` (2/3 MSE) | Outperformed by closed-form `CrystalFlowWhiteBox` on `Norman`/`Replogle` |

**Explicit Scope Limitations:**
1. CrystalFlow is a **zero-pretraining white-box baseline, calibration layer, and 3D-filtering gate** — complementary to, not a replacement for, cluster-scale pretrained foundation models (`SCALE`, `STATE`).
2. `DynWienerBridge` selects `λ` via an **approximate closed-form internal LOO score** computed under a fixed training SVD basis (not nested re-SVD CV; zero validation/test labels are accessed).
3. `CrystalFlowWhiteBox` assumes `log1p`-normalized non-negative expression (`[0, 14]`), `sample_mode='cell'`, `use_mask=False`, `use_control_mask=False`, and single-endpoint perturbations (`p_len <= 2` in `per_cov`, `p_len <= 1` in `cgt_unseen_context`). Note that upstream `VCBench` `sharing_controls=true` can include controls shared across splits inside `train_dataset`.
4. The `vcbench_plugin/` directory is distributed as source files for drop-in registration into `maoxinjie/VCBench` (not installed inside the `crystalflow` Python wheel); see [`vcbench_plugin/PR_NOTES.md`](vcbench_plugin/PR_NOTES.md) and [`vcbench_plugin/official_run_commands.md`](vcbench_plugin/official_run_commands.md).

---

## 6. Installation & Quickstart

```bash
# Editable install for core library
pip install -e .

# 1. CrystalFlowWhiteBox v1.2 adversarial & contract tests (no external VCBench data needed)
python tests/test_vcbench_plugin.py

# 2. Core white-box & split-conformal smoke test (2 seconds)
python experiments/smoke_test_repo.py

# 3. Self-contained 10-seed Double-Ledger Quarantine simulation (2 seconds)
python experiments/run_quarantine_demo.py --out-dir ./outputs
```

For full official `VCBench` 5-dataset execution via `src/VCBench/modelcore/train.py`, see [`vcbench_plugin/official_run_commands.md`](vcbench_plugin/official_run_commands.md) and [`vcbench_plugin/PR_NOTES.md`](vcbench_plugin/PR_NOTES.md).

## Citation & License
See [`CITATION.cff`](CITATION.cff) and [`LICENSE`](LICENSE) (MIT License).

## Acknowledgments
Developed with AI-assisted research, implementation, and blind auditing via Antigravity (Google DeepMind) and OpenAI Codex.

## Contact
For questions, benchmark discussions, or collaboration, please open an issue or contact '2680XH20015@m.fudan.edu.cn'.