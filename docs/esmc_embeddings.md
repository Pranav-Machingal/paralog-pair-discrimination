# ESM-C 600M Embeddings for Swiss-Prot-Only Paralog Classification

This document describes the setup, model storage convention, embedding extraction, and linear SVM evaluation for **ESM-C 600M** (`EvolutionaryScale/esmc-600m-2024-12`) on the 24-pair, 39-family Swiss-Prot-only species-disjoint benchmark.

## Why a Separate Conda Environment?

- The main project environment **`afs`** runs **Python 3.9.19** with `scikit-learn`, `jax`, and `numpy`, and does **not** include PyTorch or `esm`.
- The official EvolutionaryScale **`esm`** package requires **Python >= 3.10** (latest releases require **Python >= 3.12**), so it cannot be installed into `afs` (or into the pre-existing Python 3.9 `esmc_env`).
- We therefore keep `afs` untouched and use a dedicated **Python 3.12** conda environment named **`esmc`** solely for GPU embedding extraction. Linear SVM training still runs inside **`afs`** using the exact same `train_linear_svm_grid_search` pipeline (`StandardScaler` + two-stage `(C, alpha)` grid search) as AAC, DPC, 2-OAAC, TPC, and 3-OAAC.

## Model Storage & Symlink Convention

Large weights are stored outside the repository under `/home/pmac/models/` and symlinked into the repo:

```bash
mkdir -p /home/pmac/models/esmc-600m-2024-12
# Weights downloaded from EvolutionaryScale/esmc-600m-2024-12 (~2.3 GB)
ln -sfn /home/pmac/models/esmc-600m-2024-12 models/esmc-600m-2024-12
```

All large artifacts are excluded from Git via [`.gitignore`](../.gitignore):
- `models/` (symlinked pretrained model checkpoints)
- `saved_embeddings/` (extracted `.npz` embedding matrices and index CSVs)
- `saved_classifiers_esmc_swissprot/` (trained linear SVM pickles)
- `*.pt`, `*.pth`, `*.safetensors`, `*.npz`

## Environment Creation

```bash
conda create -n esmc python=3.12 pip -y
/home/pmac/anaconda3/envs/esmc/bin/pip install --no-cache-dir esm pandas numpy
```

## Running the Pipeline

### 1. Extract mean-pooled ESM-C 600M embeddings (`esmc` env)

Deduplicates all unique sequences across `datasets/swissprot_splits/*_folds.csv` (3,499 unique sequences), sorts by length, extracts final-layer token embeddings excluding BOS/EOS tokens on GPU (`bfloat16`), mean-pools over residue positions to a `1152`-dim vector per sequence, and saves to `saved_embeddings/esmc_600m_swissprot.npz` + `esmc_600m_swissprot_index.csv`:

```bash
/home/pmac/anaconda3/envs/esmc/bin/python scripts/extract_esmc_embeddings.py
```

### 2. Train linear SVMs (`afs` env)

Evaluates 5-fold strict species-disjoint linear SVMs with the exact same `StandardScaler` + two-stage `(C, alpha)` grid search pipeline as `scripts/train_swissprot_models.py`, saving metrics to `saved_results/results_esmc_swissprot_only.csv`:

```bash
python3 scripts/train_esmc_svm.py
```

## Notes

- **Model source:** `EvolutionaryScale/esmc-600m-2024-12` (public, ungated; weights file `data/weights/esmc_600m_2024_12_v0.pth`, 2.30 GB).
- **Compatibility note (`esm>=3.5`):** `esm 3.5.1` wraps `EsmcForMaskedLM` with renamed layer keys (`esmc.*`, `layernorm_qkv.layer_norm_*`, `ffn.fc1_weight`/`fc2_weight`, `lm_head.*`). `scripts/extract_esmc_embeddings.py` applies an exact 368/368 `strict=True` remap to load the local `.pth` file directly without re-downloading `biohub/ESMC-600M`. Verified against the official `ESMC.encode` + `ESMC.logits` API (`cos = 0.999982`, `max_abs_diff = 0.0011` in `bfloat16`).
- **Pooling:** Mean pooling over sequence residue tokens only (excluding BOS and EOS special tokens); hidden dimension `1152`.
- **Precision:** Extracted in `bfloat16` on GPU (16.7 s for all 3,499 unique sequences on RTX 4090) and stored as `float32` (`14.91 MB`).
- **Isolation:** Results are written to `saved_results/results_esmc_swissprot_only.csv` so `saved_results/results_swissprot_only.csv` remains unmodified.

## Swiss-Prot-Only Benchmark Results (24 Pairs, 5-Fold Species-Disjoint)

| Feature | Mean AM | s.d. | Min | $\ge 0.85$ | $\ge 0.90$ | $\ge 0.95$ | $=1.00$ | Wilcoxon $p$ vs. ESM-C |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Profile HMM | 0.9264 | 0.1110 | 0.5690 | 22/24 | 20/24 | 13/24 | 4/24 | 0.0064 |
| AAC | 0.8902 | 0.0743 | 0.7023 | 18/24 | 11/24 | 6/24 | 1/24 | 0.0006 |
| DPC | 0.9347 | 0.0818 | 0.6400 | 20/24 | 19/24 | 15/24 | 4/24 | 0.0537 |
| 2-OAAC | 0.9477 | 0.0495 | 0.8167 | 23/24 | 20/24 | 15/24 | 2/24 | 0.0386 |
| TPC | 0.9395 | 0.0887 | 0.6000 | 23/24 | 18/24 | 15/24 | 8/24 | 0.2065 |
| 3-OAAC | 0.9599 | 0.0370 | 0.8663 | 24/24 | 22/24 | 17/24 | 4/24 | 0.0671 |
| **ESM-C 600M** | **0.9640** | **0.0626** | **0.7500** | **22/24** | **21/24** | **19/24** | **10/24** | — |

Head-to-head: ESM-C 600M beats `3-OAAC` on 15/24 pairs (5 ties, 4 losses; not significant at $\alpha = 0.05$, $p = 0.0671$), excelling on divergent families (`GPCR Glutamate vs. Secretin`: `1.000` vs. `0.906`; `LDH vs. MDH`: `0.993` vs. `0.907`), while `3-OAAC` avoids ESM-C's worst-case drops on `CDK1 vs. CDK2` (`0.967` vs. `0.750`) and `Trypsin vs. Chymotrypsin` (`0.981` vs. `0.838`).
