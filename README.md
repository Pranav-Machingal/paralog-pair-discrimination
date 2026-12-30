# Alignment-Free Sequence Composition Features Can Distinguish Paralogous Proteins

Code, preprocessed splits, final result tables, and plotting/structure assets for reproducing the experiments in:

> **Alignment-free sequence composition based features can distinguish paralogous proteins**  
> Pranav Machingal, Rakesh Busi, Nandyala Hemachandra, and Petety V Balaji (IIT Bombay)

## Benchmark Overview
- **24 paralog pairs** spanning **39 protein families** retrieved from UniProtKB (`2026_04`, 4 November 2026; Swiss-Prot-anchored $3\sigma$ length bounds + exact connected-components MMseqs2 redundancy filtering).
- **Primary benchmark (Swiss-Prot only, MMseqs2@0.95):** `9,119` pair-rows across 24 pairs under **5-fold strict species-disjoint CV** (`datasets_v2/sp_mm95_splits/`).
- **Supplementary scaling check (Full UniProtKB = Swiss-Prot + TrEMBL, MMseqs2@0.90):** `83,328` pair-rows across 24 pairs under 5-fold strict species-disjoint CV (`datasets_v2/species_splits/`).
- **Metric:** Balanced accuracy (AM score, arithmetic mean of class-wise recall) reported across the 5 outer folds.
- **Representations:** Order-free `AAC` (20d), contiguous `DPC` (400d) and `TPC` (8,000d), non-contiguous `2-OAAC` (400d) and `3-OAAC` (8,000d), and frozen mean-pooled `ESM-C 600M` embeddings (1,152d), benchmarked against leak-free inner-CV-tuned Profile HMMs (`--max`) and non-linear kernel SVMs (`RBF`, `Poly-2`, `Poly-3`, and inner-CV `Best NL*`).

## Repository Layout
```text
src/                                  # Core package (config, splitting, features, SVMs, HMM, JAX MCI)
scripts/                              # 17 scripts reproducing main & supplementary results/figures
tests/                                # Unit tests
docs/                                 # Technical documentation & Supplementary_File_1.pdf
datasets_v2/
  dataset_info_v2.csv                 # Pair/family summary metadata
  uniprot_release.json                # UniProtKB release metadata (2026_04)
  sp_mm95_splits/                     # Primary Swiss-Prot-only 5-fold species-disjoint splits (24 pairs)
  species_splits/                     # Supplementary Full UniProtKB 5-fold species-disjoint splits (24 pairs)
saved_classifiers_v2_sp_mm95_gram/    # 24 AAC linear Gram SVM splits (for AFS signs & Table 5)
saved_results/
  v2_sp_mm95_gram/                    # Self-contained primary Swiss-Prot-only outputs
    results_linear_svm.csv            # 5 composition linear Gram SVMs (Table 2, Table 3)
    results_esmc.csv                  # ESM-C 600M linear Gram SVM (Table 2, Table 3)
    results_hmm.csv                   # Clean inner-CV Profile HMM baseline (Table 2, Table 3)
    clean_hmm_v2_sp_mm95.csv          # Per-fold HMM tuned hyperparameters (theta, gamma, mode)
    results_nonlinear_svm.csv         # RBF, Poly-2, Poly-3 summaries (Table S6, Table S7)
    results_nonlinear_svm_folds.csv   # Per-fold non-linear metrics & inner-CV Best NL*
    feature_importance_scores.csv     # Per-fold JAX MCI & Shapley scores (Figs. 6-7)
    topk_mci_results.csv              # Top-k MCI classification results (Table 4, Table S5)
    identity/                         # Swiss-Prot-only MMseqs2 identity summary & Figure 1
    validation/                       # Table 5 PDB contact counts + 74,400 tuned top-k vs. random/bottom CSVs
    figures/                          # Regenerated main-text PNG figures
  v2_species/
    results_linear_svm.csv            # Full UniProtKB composition linear SVMs (Table S4)
    results_esmc.csv                  # Full UniProtKB ESM-C 600M linear SVM (Table S4)
    identity/                         # Full UniProtKB MMseqs2 identity summary & Figure S1
structures/                           # 6 PDB mmCIF files used in Table 5 (3JAR, 5N5N, 1AOI, 3KWQ, 1A3N, 2QSS)
assets/                               # Globin alignment & 3D render inputs for Figure 8
environment.yml                       # Conda environment specification (env name: afs)
```

## Setup
```bash
conda env create -f environment.yml
conda activate afs
```

> **External dependencies for full recomputation:** Recomputing `ESM-C 600M` embeddings requires downloading `EvolutionaryScale/esmc-600m-2024-12` weights locally (`models/esmc-600m-2024-12/`). Re-downloading sequences from scratch queries the live UniProtKB REST API (results may drift across future UniProtKB releases).

## Reproducing Paper Tables & Figures from Included Splits/Results

### 1. Regenerate Table 5 & Figures (fast, CPU-only)
```bash
python3 scripts/compute_raw_contact_counts.py
python3 scripts/plot_section31_figures.py --sp-dir saved_results/v2_sp_mm95_gram --skip-dumbbell
python3 scripts/plot_nonlinear_comparison.py --sp-dir saved_results/v2_sp_mm95_gram
python3 scripts/plot_topk_vs_random.py \
  --val-dir saved_results/v2_sp_mm95_gram/validation \
  --out-fig saved_results/v2_sp_mm95_gram/figures/swissprot_topk_vs_random.png
python3 scripts/plot_section32_figures.py \
  --fi-file saved_results/v2_sp_mm95_gram/feature_importance_scores.csv \
  --models-dir saved_classifiers_v2_sp_mm95_gram \
  --out-dir saved_results/v2_sp_mm95_gram/figures
python3 scripts/plot_globins_options.py
```

### 2. Recompute Primary Swiss-Prot-Only Experiments (`datasets_v2/sp_mm95_splits/`)
```bash
# Exhaustive MMseqs2 pairwise identity (Figure 1)
python3 scripts/compute_mmseqs_identity.py \
  --dataset-mode swissprot \
  --splits-dir datasets_v2/sp_mm95_splits \
  --out-dir saved_results/v2_sp_mm95_gram/identity

# Extract frozen ESM-C 600M embeddings (GPU required)
python3 scripts/extract_esmc_embeddings.py \
  --splits-dir datasets_v2/sp_mm95_splits \
  --out-dir saved_embeddings \
  --tag v2_sp_mm95

# Clean inner-CV Profile HMM baseline (HMMER3 + Clustal Omega)
python3 scripts/rerun_clean_hmm.py \
  --dataset swissprot \
  --splits-dir datasets_v2/sp_mm95_splits \
  --results-file saved_results/v2_sp_mm95_gram/results_hmm.csv \
  --audit-csv saved_results/v2_sp_mm95_gram/clean_hmm_v2_sp_mm95.csv \
  --fold-workers 5 --threads 6 --use-max

# Per-fold JAX MCI & Shapley scores (GPU recommended)
python3 scripts/compute_feature_scores.py \
  --dataset-mode swissprot --per-fold \
  --splits-dir datasets_v2/sp_mm95_splits \
  --out-file saved_results/v2_sp_mm95_gram/feature_importance_scores.csv \
  --features aac 2oaac dpc 3oaac tpc --backend jax --permutations 500 --seed 42

# Precomputed-Gram linear SVMs (5 composition + ESM-C 600M), top-k MCI, and 74,400 tuned ablation grid searches
python3 scripts/run_sp_gram_pipeline.py

# Non-linear kernel SVMs (RBF, Poly-2, Poly-3; identical precomputed-Gram SVC solver)
python3 scripts/train_nonlinear_svm_swissprot.py \
  --splits-dir datasets_v2/sp_mm95_splits \
  --emb-tag v2_sp_mm95 \
  --out-summary saved_results/v2_sp_mm95_gram/results_nonlinear_svm.csv \
  --out-folds saved_results/v2_sp_mm95_gram/results_nonlinear_svm_folds.csv
```

### 3. Supplementary Full UniProtKB Scaling Check (`datasets_v2/species_splits/`, Table S4)
```bash
python3 scripts/train_models.py --cv --device auto --seed 42
python3 scripts/extract_esmc_embeddings.py \
  --splits-dir datasets_v2/species_splits \
  --out-dir saved_embeddings \
  --tag v2_species
python3 scripts/train_esmc_svm.py \
  --emb-tag v2_species \
  --splits-dir datasets_v2/species_splits \
  --out-csv saved_results/v2_species/results_esmc.csv
```

### 4. Re-downloading & Re-splitting from UniProtKB (optional)
See [`docs/data_download_and_preprocessing.md`](docs/data_download_and_preprocessing.md) and:
- `scripts/download_datasets.py` (`--out-dir datasets_v2 --redundancy-method mmseqs --redundancy-id 0.90` for Full UniProtKB; `0.95` for Swiss-Prot-only)
- `scripts/create_species_splits.py` and `scripts/create_swissprot_species_splits.py`
