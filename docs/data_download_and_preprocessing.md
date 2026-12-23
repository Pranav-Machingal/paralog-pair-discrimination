# Data Download and Preprocessing Pipeline

This document summarizes the end-to-end data acquisition, sequence filtering, redundancy reduction, and cross-validation splitting pipeline used across all 24 paralog classification pairs (covering both Full UniProtKB Swiss-Prot + TrEMBL and Swiss-Prot-only benchmarks).

## 1. UniProtKB Sequence Acquisition

Sequence retrieval is implemented in [`scripts/download_datasets.py`](../scripts/download_datasets.py) against the UniProtKB REST streaming endpoint (`/uniprotkb/stream?format=tsv&fields=accession,sequence,organism_name,ft_chain`).

For every paralog family:

1. **Reviewed vs. Unreviewed Separation**: Each family query is executed separately for manually curated **Swiss-Prot** entries (`(query) AND (reviewed:true)`) and unreviewed **TrEMBL** entries (`(query) AND (reviewed:false)`), tagging records with `Source = 'SwissProt'` or `'TrEMBL'`.
2. **Quality Filters in Queries**: Queries exclude sequence fragments (`fragment:false`), and where specified exclude low-confidence protein existence (`NOT (existence:4) NOT (existence:5)`) and low annotation scores (`NOT (annotation_score:1) NOT (annotation_score:2)`), with newer domain-matched/enzyme queries also filtering `active:true`.
3. **Explicit Paralog Disambiguation**: Families with closely related subtypes or overlapping annotations enforce mutual exclusions (`AND NOT ...`) via EC numbers, gene symbols, InterPro/Pfam accessions, or protein names (for example, `adenylate_cyclase` [`PF00211`, `ec:4.6.1.1`, `NOT ec:4.6.1.2`] vs. `guanylate_cyclase` [`PF00211`, `ec:4.6.1.2`, `NOT ec:4.6.1.1`]).
4. **Full Precursor Sequences Retained**: Mature chain cleavage is disabled (`extract_mature_sequence` removed), preserving full precursor sequences uniformly across all families without subsequence slicing.

## 2. Length Outlier Filtering (`mean +/- 3 * effective_std`)

To remove truncated artifacts, polyprotein fusions, or misannotated entries without relying on noisy TrEMBL annotations:

1. Mean sequence length (`mean_len`) and standard deviation (`std_len`) are computed **strictly on the Swiss-Prot sequences** (`reviewed:true`) for that family.
2. To prevent overly narrow windows on near-uniform protein families, the effective spread is floored:
   `effective_std = max(std_len, 0.02 * mean_len, 5.0)`.
3. After concatenating Swiss-Prot (`df_sp`) and TrEMBL (`df_tr`) with Swiss-Prot placed first, sequences outside `[mean_len - 3 * effective_std, mean_len + 3 * effective_std]` are removed.

## 3. Exact Deduplication & 95% LCSS Connected-Components Filtering

To eliminate duplicate submissions and near-identical TrEMBL/isoform redundancy while preserving the highest-curation representatives:

1. **Exact Sequence Deduplication**: `drop_duplicates(subset=['Sequence'])` keeps the first occurrence; since `df_sp` precedes `df_tr`, reviewed Swiss-Prot sequences always take precedence over identical TrEMBL sequences.
2. **95% LCSS Connected Components (`cutoff = 0.95`)**: Pairwise similarity is defined via exact Longest Common Subsequence normalized by maximum length:
   `LCSS(s_i, s_j) = LCS(s_i, s_j) / max(|s_i|, |s_j|)`.
   Sequences with `LCSS >= 0.95` are grouped into connected components, keeping one canonical representative per cluster (the lowest row index, prioritizing Swiss-Prot).
3. **Exact Upper-Bound Pruning (`src/scoring/lcss.py`)**: For large families (`N > 3000`), `find_redundant_components_95` sorts sequences by length ascending and runs Union-Find with two lossless exact bounds before evaluating `compute_lcs`:
   - Length-ratio early termination: breaks once `|s_u| < (cutoff - 1e-6) * |s_v|`.
   - 27-bucket amino acid histogram intersection check (`A-Z` plus `other`): skips if `sum_c min(hist_u[c], hist_v[c]) < (cutoff - 1e-6) * |s_v|`.
   - Transitive component skipping: skips pairs already sharing the same Union-Find root.

Filtered family datasets are persisted as `{group}/{family}_train.csv` and `{group}/{family}_test.csv` under `datasets/`, alongside summary statistics in `datasets/dataset_info.csv`.

## 4. Strict Species-Disjoint Cross-Validation (Protocol A)

To prevent taxonomic or compositional leakage from orthologous/paralogs of the same species appearing in both training and evaluation sets, all downstream classifiers and feature scorers use **5-fold strict species-disjoint cross-validation** implemented in [`src/data/split.py`](../src/data/split.py):

1. **Species Normalization**: `clean_species` strips parenthetical annotations and extracts normalized binomial names (`Genus species`).
2. **Partitioning Guarantee**: Co-occurring (shared) species harboring both paralogs are distributed greedily across the 5 folds to balance total sequence counts, followed by orphan (single-paralog) species to balance per-class fold counts.
3. **Leakage Assertion**: For every fold `k in 0..4`, `S_train(k) ∩ S_test(k) = ∅` (excluding `'Unknown'`).

This produces two benchmark split suites across all 24 pairs:

- **Full Dataset (`SwissProt + TrEMBL`)**: Generated via [`scripts/create_species_splits.py`](../scripts/create_species_splits.py) into `datasets/species_splits/{pair}_folds.csv` (`datasets/species_splits/species_split_summary.csv`).
- **Swiss-Prot-Only Dataset**: Extracted strictly from `Source == 'SwissProt'` and re-partitioned via [`scripts/create_swissprot_splits.py`](../scripts/create_swissprot_splits.py) into `datasets/swissprot_splits/{pair}_folds.csv` (`datasets/swissprot_splits/swissprot_species_split_summary.csv`).
