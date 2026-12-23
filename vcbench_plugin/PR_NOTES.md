# Pull Request Notes for `maoxinjie/VCBench`

## Title
`feat(models): add CrystalFlowWhiteBox v1.2 closed-form white-box baseline across Genetic, Chemical, Patient, and Context tracks`

## Files Changed in Upstream `VCBench`
1. `src/VCBench/modelcore/models/crystalflow_whitebox.py` (copied from `vcbench_plugin/crystalflow_whitebox.py`)
2. `src/VCBench/configs/model/crystalflow_whitebox.yaml` (copied from `vcbench_plugin/crystalflow_whitebox.yaml`)
3. `src/VCBench/modelcore/models/__init__.py` — add registration line:
   ```python
   from .crystalflow_whitebox import CrystalFlowWhiteBox
   ```

## Model Summary & Upstream Contract Compliance
- **Zero-Pretraining, Zero-Leakage White-Box Baseline**: inherits from `PerturbationModel`, fits strictly on `datamodule.train_dataset` inside `on_fit_start()` (no `drop_last` sample loss, zero access to `val_dataset`/`test_dataset` labels), and runs in ~35–135s per dataset on a single GPU/CPU.
- **Full 4-Track Support**:
  - `Genetic` & `Chemical` (`per_cov`): per-covariate Empirical-Bayes spectral Wiener / padding-safe binary Tanimoto kernel with damped additive epistasis for 2-perturbation combinations (`p_len <= 2`).
  - `Patient` & `Context` (`cgt_unseen_context`): radius-bounded closed-form `ControlGatedTransport` mapping training covariate control centroids to perturbation deltas (`p_len <= 1`, explicit `NotImplementedError` on unsupported requests), supporting `gene_pt`, `drug_pt`, and `env_pt` (including `Kang2018` IFN-β).
  - Explicit `transport_mode: "auto" | "per_cov" | "cgt_unseen_context"` override.
- **Constant-Quantum Burst-Amplitude + Burst-Frequency Physical Hurdle**: shifts expressed cells additively (`ctrl + delta`), scales down-regulated expressed cells multiplicatively (`0 <= ratio <= 1`), and deterministically activates sparse zero-expression cells at rate `q_on = clip(delta / v_on, 0, 1)` to a gene-independent activation quantum `v_on = max(hurdle_min_expr, delta)` (`hurdle_min_expr = 0.25`, bounded to `[0, 14]`), eliminating cross-gene `expm1(mu_nz)/mu_nz` LFC distortion while mitigating spurious Wilcoxon tie-break false positives under official `cell_eval` (`pdex`).
- **Strict Numerical & Lightning Guarantees**:
  - Uses `torch.cdist(..., compute_mode="donot_use_mm_for_euclid_dist")` for strict batch-size invariance across PyTorch's `N=25` threshold (verified `B=1` vs `B=26` vs `B=256`, `max_abs_diff < 1e-5`).
  - Implements `forward()`, `training_step()`, `validation_step()` (`self.log("val_loss", ..., on_step=True, on_epoch=True)` for `RobustModelCheckpoint(monitor="val_loss_epoch")`), `predict()`, `configure_optimizers()`, and bit-exact `on_save_checkpoint()`/`on_load_checkpoint()` (`max_abs_diff = 0.0`).
  - Live-verified end-to-end through unmodified `src/VCBench/modelcore/train.py` with `callbacks=default` (`best.ckpt` save/reload + official `cell_eval` exit code 0).

## Official Vendored `VCBench._vendor.cell_eval` (`0.6.6`, `pdex==0.1.28`) Results
Evaluated on all 5 official Google Drive `.h5ad` packages using unmodified `PertDataModule`, `lightning.Trainer`, and `VCBench._vendor.cell_eval` (`0.6.6`, `pdex==0.1.28` Wilcoxon, single `seed=42`, single RTX 5060 Laptop GPU). Machine-readable table: [`results/vcbench_official_cell_eval.csv`](../results/vcbench_official_cell_eval.csv).

| Track | Dataset & Stratum | Mode | MSE ↓ | PDCorr ↑ | DE ov@50 ↑ | DE ov@200 ↑ | DE dir. ↑ | DE-LFC ↑ | Pert. cos ↑ | `de_nsig` (Pred / Real) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Genetic** | `Norman2019` `combo_unseen2` *(0/2 seen)* | `per_cov` | 0.00831 | 0.623 | 0.182 | 0.207 | 0.777 | 0.614 | 0.799 | 429.2 / 223.3 |
| **Genetic** | `Norman2019` `combo_unseen1` *(1/2 seen)* | `per_cov` | 0.00631 | 0.707 | 0.196 | 0.160 | 0.785 | 0.537 | 0.856 | 468.5 / 225.4 |
| **Genetic** | `Norman2019` `combo_unseen0` *(seen combos)* | `per_cov` | 0.00134 | 0.889 | 0.232 | 0.302 | 0.792 | 0.463 | 0.991 | 223.7 / 124.5 |
| **Genetic** | `Norman2019` `single_unseen1` | `per_cov` | 0.00461 | 0.315 | 0.069 | 0.065 | 0.669 | 0.387 | 0.598 | 528.6 / 187.7 |
| **Genetic** | `Replogle K562` *(100 unseen)* | `per_cov` | 0.00869 | 0.390 | 0.167 | 0.192 | 0.735 | 0.457 | 0.641 | 332.1 / 392.1 |
| **Chemical** | `SciPlex3` *(3-line avg)* | `per_cov` | 0.00200 | 0.299 | 0.068 | 0.066 | 0.622 | 0.399 | 0.582 | 171.4 / 56.3 |
| **Patient** | `Kang2018` *(3 train / 5 unseen test donors)* | `cgt` | 0.00100 | 0.947 | 0.792 | 0.678 | 0.995 | 0.970 | N/A | 128.8 / 78.8 |
| **Context** | `McFarland2020` *(150 train / 20 unseen lines)* | `cgt` | 0.02703 | 0.497 | 0.088 | 0.124 | 0.870 | 0.377 | 0.975 | 127.0 / 81.6 |

> **Protocol Notes for Reviewers**:
> - These are single-seed (`seed=42`) runs on the default splits inside the 5 released `.h5ad` files (not the 3-seed multi-split scFM-guided W&B sweep in `VCBench-demo`).
> - `Kang2018_CD4Tcells_stack_split.h5ad` contains 3 train donors (`patient_1244, patient_1256, patient_1488`) and 5 test donors (`patient_101, patient_1015, patient_1016, patient_1039, patient_107`), differing from the 6/2 split shown in `VCBench-demo` Fig. 2f.
> - `Norman2019` `combo_unseen0` contains held-out cells of combinations also present in `train`; unseen-combination generalization is evaluated by `combo_unseen1` and `combo_unseen2`.
> - `CrystalFlowWhiteBox` expects `use_mask=False`, `use_control_mask=False`, `use_cell_emb=False`, and `sample_mode="cell"` (unsupported options raise explicit `NotImplementedError`).

## Minimal Verified Run Command (via `train.py`)
```bash
python src/VCBench/modelcore/train.py \
  data=mix_pert \
  model=crystalflow_whitebox \
  logger=csv \
  data.data_path=./tasks_data/unseen_cells/Kang2018_CD4Tcells_stack_split.h5ad \
  'data.cov_keys=[cell_cluster]' \
  'data.result_avg_keys=[cell_cluster]' \
  trainer.max_epochs=1 trainer.min_epochs=1 +trainer.limit_train_batches=1 \
  seed=42 train=true test=true
```
See [`official_run_commands.md`](official_run_commands.md) for all 5 datasets.

## Minor Upstream Bug Note
When calling `LinearAdditive.predict(batch)` directly on batches from `inference_collate` (which returns `collections.defaultdict`), `_get_control_expression` in `src/VCBench/modelcore/models/linear_additive.py` accesses `batch.control_cell_counts` via attribute notation instead of `batch["control_cell_counts"]`, raising `AttributeError`.
