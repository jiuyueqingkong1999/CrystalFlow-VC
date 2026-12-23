# Official `maoxinjie/VCBench` Run Commands (`CrystalFlowWhiteBox v1.2`)

After copying `vcbench_plugin/crystalflow_whitebox.py` into `src/VCBench/modelcore/models/crystalflow_whitebox.py`, copying `vcbench_plugin/crystalflow_whitebox.yaml` into `src/VCBench/configs/model/crystalflow_whitebox.yaml`, and adding `from .crystalflow_whitebox import CrystalFlowWhiteBox` to `src/VCBench/modelcore/models/__init__.py`, run any of the 5 official VCBench datasets across all 4 tracks with the unmodified `src/VCBench/modelcore/train.py` entry point and official vendored `cell_eval` (`pdex==0.1.28`):

## 1. Genetic Track — Norman2019 (Combinatorial CRISPRa)
```bash
python src/VCBench/modelcore/train.py \
  data=mix_pert \
  model=crystalflow_whitebox \
  logger=csv \
  data.data_path=./tasks_data/unseen_perts/norman2019_comb_stack.h5ad \
  data.transform.gene_map_path=./tasks_data/model_related/ESM2_pert_features.pt \
  'data.cov_keys=[split_category]' \
  'data.result_avg_keys=[split_category]' \
  trainer.max_epochs=1 trainer.min_epochs=1 +trainer.limit_train_batches=1 \
  seed=42 train=true test=true
```

## 2. Genetic Track — Replogle K562 (Single-Gene CRISPRi)
```bash
python src/VCBench/modelcore/train.py \
  data=mix_pert \
  model=crystalflow_whitebox \
  logger=csv \
  data.data_path=./tasks_data/unseen_perts/ReplogleWeissman2022_K562_stack_hvg_split.h5ad \
  data.transform.gene_map_path=./tasks_data/model_related/ESM2_pert_features.pt \
  'data.cov_keys=[cell_line]' \
  'data.result_avg_keys=[cell_line]' \
  trainer.max_epochs=1 trainer.min_epochs=1 +trainer.limit_train_batches=1 \
  seed=42 train=true test=true
```

## 3. Chemical Track — SciPlex3 (3 Cancer Cell Lines × Unseen Drugs)
```bash
python src/VCBench/modelcore/train.py \
  data=mix_pert \
  model=crystalflow_whitebox \
  logger=csv \
  data.data_path=./tasks_data/unseen_perts/SrivatsanTrapnell2020_sciplex3_stack_hvg_split.h5ad \
  data.transform.drug_map_path=./tasks_data/model_related/SMILES_pert_features.pt \
  'data.cov_keys=[cell_line]' \
  'data.result_avg_keys=[cell_line]' \
  trainer.max_epochs=1 trainer.min_epochs=1 +trainer.limit_train_batches=1 \
  seed=42 train=true test=true
```

## 4. Patient Track — Kang2018 (Unseen Donors, IFN-β `env_pt`)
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

## 5. Context Track — McFarland2020 (20 Unseen Cancer Cell Lines, 3 Drugs)
```bash
python src/VCBench/modelcore/train.py \
  data=mix_pert \
  model=crystalflow_whitebox \
  logger=csv \
  data.data_path=./tasks_data/unseen_cells/McFarlandTsherniak2020_filtered_stack_dose01time24.h5ad \
  data.transform.drug_map_path=./tasks_data/model_related/SMILES_pert_features.pt \
  'data.cov_keys=[cell_cluster]' \
  'data.result_avg_keys=[cell_cluster]' \
  trainer.max_epochs=1 trainer.min_epochs=1 +trainer.limit_train_batches=1 \
  seed=42 train=true test=true
```

> **Windows / Minimal-Env Tip**: If `hydra-colorlog` is not installed in your environment, append `hydra/job_logging=default hydra/hydra_logging=default`. On Windows, also set `data.train_num_workers=0 data.val_num_workers=0 data.test_num_workers=0 data.evaluation.cell_eval.num_threads=4`.
