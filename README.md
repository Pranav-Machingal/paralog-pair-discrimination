# Sequence Composition Based Features Can Distinguish Paralogous Proteins

This repository contains the codebase and data pipeline for differentiating highly homologous paralogous proteins using minimal sequence composition features (such as amino acid composition (AAC) and 2-ordered amino acid composition (2-OAAC)). 

Instead of relying on traditional homology-based sequence alignment, this project frames the problem as a machine learning classification task using linear support vector machines (SVMs). We use marginal contribution feature importance (MCI) to discover the specific amino acids driving this functional divergence. By mapping these discriminative features onto 3D protein structures, we can computationally identify critical functional loci (such as oligomerisation interfaces), thereby providing a scalable method to guide future site-directed mutagenesis experiments.

## Repository Structure

### Core Package (`src/`)
* **`src/config.py`**: Centralized definitions for 21 paralog pairs, family groupings, and directory paths.
* **`src/features/`**: Feature extraction routines:
  * `composition.py`: AAC, 4-group, 6-group, Dayhoff, Conjoint Triad, Taylor, and Multilabel composition.
  * `oaac.py`: $k$-ordered amino acid composition ($k$-OAAC, e.g. 2-OAAC 400d, 3-OAAC 8000d).
  * `peptide.py`: Dipeptide Composition (DPC, 400d) and Tripeptide Composition (TPC, 8000d).
  * `composite.py`: Concatenated composition features (e.g. DPC + 2-OAAC, 800d).
* **`src/data/`**:
  * `split.py`: Protocol A strict species-disjoint splitting ($S_{\text{train}} \cap S_{\text{test}} = \emptyset$) and joint MMseqs2 cluster splitting.
* **`src/models/`**:
  * `svm.py`: LinearSVC supporting both `cuml` (GPU) and `sklearn` (CPU) with adaptive hardware dispatch, standardized feature pipelines, parameterized class loss weights $\{0: \alpha, 1: 1-\alpha\}$, and 2-stage coarse-to-fine $(C, \alpha)$ grid search.
  * `hmm.py`: Profile HMM baseline generation, decision hyperparameter tuning ($\theta, \gamma$, score type), and competitive log-odds evaluation using Clustal Omega and HMMER3.
* **`src/scoring/`**:
  * `jax_scorer.py`: GPU-batched L-BFGS optimizer via `jaxopt` for instant MCI and Shapley Value (SVEA) feature importance across 20 amino acids (spans 400d dipeptide space for 2-OAAC and DPC).
  * `gurobi_scorer.py`: CPU Gurobi dual-simplex fallback.
  * `lcss.py`: Numba-accelerated pairwise Longest Common Subsequence Score (LCSS) computation.
* **`src/visualization/`**: Specialized plotting and metric visualization functions.

### Execution Scripts (`scripts/`)
* **`scripts/create_species_splits.py`**: Generates 5-fold strict species-disjoint cross-validation splits (Protocol A, $S_{\text{train}} \cap S_{\text{test}} = \emptyset$) with co-occurring species balanced across folds.
* **`scripts/run_cluster_splits.py`**: Generates legacy 5-fold MMseqs2 cluster-aware cross-validation splits.
* **`scripts/train_models.py`**: Trains SVM classifiers across 5-fold CV (default: Protocol A species-disjoint) with $(C, \alpha)$ coarse-to-fine tuning.
* **`scripts/compute_feature_scores.py`**: Computes MCI and Shapley Values using GPU-batched JAXopt for AAC, 2-OAAC, and DPC.
* **`scripts/train_topk.py`**: Trains linear SVMs on top-$k$ ($k \in \{3, 5, 7, 10\}$) discriminative features for AAC, 2-OAAC ($k^2$ features), and DPC ($k^2$ features).
* **`scripts/run_hmm.py`**: Profile HMM baseline evaluation across 5-fold CV (default: Protocol A species-disjoint) with Tier-1 decision tuning.
* **`scripts/compute_lcss.py`**: LCSS similarity matrix computation.

### Notebooks & Documentation
* **`notebooks/results_visualisation.ipynb`**: Metric visualisations and comparison figures.
* **`notebooks/Structure_analysis.ipynb`**: Structural localization of top-ranked amino acids mapped onto 3D structures.
* **`saved_results/`**: All output CSVs reporting mean and standard deviations for Accuracy, Balanced Accuracy, and Macro F1 across Train, Val, Test, and Species-Matched Test sets.

## Setup & Installation

1. Create a conda environment using the provided environment file:
   ```bash
   conda env create -f environment.yml
   conda activate afs
   ```

2. Download and prepare the datasets:
   ```bash
   python scripts/download_datasets.py
   python scripts/run_cluster_splits.py
   ```

## Running the Pipeline

The complete benchmark pipeline can be run with the single root orchestration script:
```bash
./run_pipeline.sh
```

Or individual stages:

1. **Train baseline classifiers (Protocol A default)**:
   ```bash
   python scripts/train_models.py --cv
   ```

2. **Compute Feature Importances (MCI/SV) with GPU JAX (AAC, 2-OAAC, DPC)**:
   ```bash
   python scripts/compute_feature_scores.py --features aac 2oaac dpc --backend jax --permutations 500
   ```

3. **Train Top-K Classifiers ($k \in \{3, 5, 7, 10\}$ for AAC, 2-OAAC, DPC)**:
   ```bash
   python scripts/train_topk.py --features aac 2oaac dpc --k 3 5 7 10 --metric mci
   python scripts/train_topk.py --features aac 2oaac dpc --k 3 5 7 10 --metric sv
   ```

4. **Run Profile HMM Baseline (Protocol A default)**:
   ```bash
   python scripts/run_hmm.py --cv --threads 16
   ```
