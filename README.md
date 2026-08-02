# Sequence Composition Based Features Can Distinguish Paralogous Proteins

This repository contains the codebase and data pipeline for differentiating highly homologous paralogous proteins using minimal sequence composition features (such as amino acid composition (AAC) and 2-ordered amino acid composition (2-OAAC)). 

Instead of relying on traditional homology-based sequence alignment, this project frames the problem as a machine learning classification task using linear support vector machines (SVMs). We use marginal contribution feature importance (MCI) to discover the specific amino acids driving this functional divergence. By mapping these discriminative features onto 3D protein structures, we can computationally identify critical functional loci (such as oligomerisation interfaces), thereby providing a scalable method to guide future site-directed mutagenesis experiments.

## Repository Structure

### Data & Feature Extraction
* **`download_datasets.py`**: Downloads and prepares the 20 paralog pair datasets (e.g., Globins, Tubulins, GPCRs, Histones, etc.).
* **`datasets/`**: Directory where the raw and split (train/test) sequence data is stored as CSV files.
* **`feature_utils.py`**: Contains the core logic to extract various sequence-composition features from protein primary sequences (AAC, 2-OAAC, Dayhoff, Taylor, 4-group, 6-group, conjoint triad).
* **`compute_lcss.py` & `lcss_utils.py`**: Utilities to compute the Longest Common Subsequence Score (LCSS) to quantify and visualise inter-class and within-class sequence similarities.

### Model Training & Evaluation
* **`train_classifiers.py`**: Trains the baseline linear SVM classifiers (with 10-fold Cross-Validation) on the full feature spaces across all paralog pairs.
* **`compute_mci_sv.py` & `feature_scoring_utils.py`**: Computes the Marginal Contribution Importance (MCI) and Shapley Values (SV) to rank the discriminative power of individual amino acid features.
* **`train_topk_classifiers.py`**: Trains linear SVM classifiers using *only* the top-$k$ MCI-ranked amino acids to validate that classification performance is preserved and acts as a regularizer.
* **`train_randomk_classifiers.py`**: A baseline ablation script that randomly selects $k$ amino acids and evaluates classification over $N$ samples to robustly compare against the top-$k$ MCI approach.
* **`saved_results/`**: Directory containing all `.csv` outputs and performance metrics (e.g., Balanced Accuracy, F1 Scores) from the classification tasks.

### Analysis & Visualization
* **`visualisation_utils.py`**: Contains specialized plotting functions for the paper (e.g., dense classification result grids, LCSS distributions, MCI score bar plots).
* **`results_visualisation.ipynb`**: Jupyter notebook for generating and viewing the paper's main algorithmic and predictive figures.
* **`Structure_analysis.ipynb`**: Jupyter notebook analyzing the physical structural locations of the top MCI-ranked amino acids (e.g., verifying if they map to known oligomerization interfaces or active sites in PyMOL/RCSB).


## Setup & Installation

1. Create a conda environment using the provided environment file:
   ```bash
   conda env create -f environment.yml
   conda activate afs
   ```

2. Generate the datasets (if not already downloaded):
   ```bash
   python download_datasets.py
   ```

## Running the Pipeline

All the results reported in the paper can be reproduced by running:
```bash
chmod +x run_scripts.sh
./run_scripts.sh
```
  

A typical execution flow to reproduce specific results:

1. **Extract features and train baseline classifiers**:
   ```bash
   python train_classifiers.py --features aac 2oaac dayhoff
   ```

2. **Compute Feature Importances (MCI/SV)**:
   ```bash
   python compute_mci_sv.py
   ```

3. **Train and evaluate Top-K Classifiers**:
   ```bash
   python train_topk_classifiers.py --features aac --k 10 --metric mci
   ```

4. **Compare against the Random-K baseline**:
   ```bash
   python train_randomk_classifiers.py --features aac --k 10 --samples 100
   ```
