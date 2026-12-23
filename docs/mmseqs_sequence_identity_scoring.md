# MMseqs2 Exhaustive Pairwise Sequence Identity Scoring

This document details the technical implementation, alignment configuration, and statistical safeguards used to compute pairwise within-class and inter-class sequence identity distributions across all 24 paralog pairs (`39` unique families) for both **Full UniProtKB (`Swiss-Prot + TrEMBL`)** and **Swiss-Prot-only** partitions.

---

## 1. Motivation: Replacing LCSS & Eliminating `easy-search` Prefilter Bias

### Why LCSS Was Replaced for Pairwise Similarity Distributions (`Figure 1`)
Previously, global pairwise sequence similarity in `Figure 1` used length-normalized Longest Common Subsequence (`LCSS(s_1, s_2) = LCS(s_1, s_2) / max(|s_1|, |s_2|)` in [`src/scoring/lcss.py`](../src/scoring/lcss.py)):

1. **Zero Internal Gap Penalty**: Inside `compute_lcs`, skipping mismatched residues carries zero gap-open or gap-extend cost, so non-contiguous accidental matches are linked across arbitrary gaps.
2. **Unpenalised Mutual Gaps**: The denominator is fixed at `max(|s_1|, |s_2|)` rather than total aligned span (`matches + mismatches + gaps_1 + gaps_2`), penalising only net length difference rather than gaps inserted on both sequences.
3. **Inflated Baseline Floor**: Empirically, random uniform 400-aa protein sequences yield `LCSS = 0.3484 ± 0.0080` and unrelated real families (`trypsin` vs. `lysozyme_c`) average `LCSS = 0.2715`, sitting artificially inside the evolutionary twilight zone (`20–35%` identity).

### Why Standard `mmseqs easy-search` Fails for Divergent Paralog Pairs
Although MMseqs2 (`v13.45111`) provides fast SIMD Smith–Waterman alignment, its default `easy-search` workflow runs a k-mer prefilter stage that silently drops distant pairs before alignment. On a live `50 x 50` test between `histone_h2a` and `histone_h2b`:

- **`mmseqs easy-search -s 7.5 -e 1e9 --comp-bias-corr 0 --mask 0`** returned only **`395 / 2,500` (`15.8%`)** pairs, inflating median identity to **`0.152`** (`mean = 0.137`).
- **Exhaustive `mmseqs align` bypassing prefiltering** scored all **`2,500 / 2,500` (`100%`)** pairs in `0.15s`, yielding the true unbiased median **`0.080`** (`mean = 0.084 ± 0.030`).

---

## 2. Prefilter-Free Exhaustive MMseqs2 Pipeline ([`src/scoring/identity.py`](../src/scoring/identity.py))

All alignment logic is encapsulated in `compute_mmseqs_pairwise_identity(seqs1, seqs2=None, seq_id_mode=2, threads=16)`:

1. **FASTA Serialization & Database Creation (`mmseqs createdb`)**:
   - Sequences are written to temporary FASTA file(s) with positional identifiers `>seq_{0}`, `>seq_{1}`, ..., `>seq_{N-1}` and compiled via `mmseqs createdb`.
2. **Synthetic All-Pairs Prefilter Index (`_write_prefilter_tsv` $\to$ `mmseqs tsv2db`)**:
   - Rather than invoking `mmseqs prefilter`, `_write_prefilter_tsv` enumerates every desired `(i, j, 0)` pair and imports it as a prefilter database (`mmseqs tsv2db --output-dbtype 7`):
     - **Within-class** (`seqs2 is None`): upper triangle `0 <= i < j < N_1` (`N_1 * (N_1 - 1) // 2` pairs, excluding self-alignments).
     - **Inter-class** (`seqs2 is not None`): full Cartesian matrix `0 <= i < N_1`, `0 <= j < N_2` (`N_1 * N_2` pairs).
3. **Handling `mmseqs createdb` Internal Key Permutation**:
   - `mmseqs createdb` internally shuffles/reorders numeric database keys relative to input FASTA order (for example mapping DB key `1 -> seq_32`, `2 -> seq_1`). Consequently, enumerating `(db_i, db_j)` with `db_i < db_j` in `pref.tsv` emits unordered FASTA pairs where `fasta_i > fasta_j` in ~50% of within-class hits.
   - Because `createdb` establishes a bijection between DB IDs and FASTA IDs, `compute_mmseqs_pairwise_identity` canonicalizes within-class output indices parsed from `convertalis` (`if i == j: continue`; `if i > j: i, j = j, i`) and maps to the triangular offset `i * n1 - i * (i + 1) // 2 + (j - i - 1)`. This preserves exact 1-to-1 coverage of all `N_1 * (N_1 - 1) // 2` unordered pairs with zero dropped hits.
4. **Smith–Waterman Alignment Parameters (`mmseqs align`)**:
   - `mmseqs align qdb tdb prefdb alndb -e 1e9 --alignment-mode 3 --seq-id-mode 2 --threads <T>`:
     - `--alignment-mode 3`: runs full local Smith–Waterman alignment with backtrace (`traceback` required for exact `nident` identity counts; BLOSUM62 substitution matrix, gap open `11`, gap extend `1`).
     - `-e 1e9`: retains weak evolutionary hits across divergent paralog families (e.g., `GPCR` classes and `Histone H2A/H2B`).
     - `--seq-id-mode 2`: computes sequence identity normalized by the **longer sequence length**, `fident = nident / max(|s_q|, |s_t|)`, preventing tiny local motif alignments from inflating full-protein identity while penalising domain-length mismatches consistently with full-length classification.
5. **Tabular Extraction & Fallback (`mmseqs convertalis`)**:
   - Extracts `query,target,fident` via `mmseqs convertalis`, aggregates the maximum `fident` if multiple alignments occur for a pair, preallocates a `np.float32` output buffer initialized to `0.0` (assigning `0.0` only when two sequences share zero reportable alignment under `-e 1e9`), and clips values to `[0.0, 1.0]`.

---

## 3. Dataset Partitions, Subsampling & CLI Workflow ([`scripts/compute_mmseqs_identity.py`](../scripts/compute_mmseqs_identity.py))

1. **Input Partitions Across All 24 Canonical Pairs (`get_all_pairs()`)**:
   - `--dataset-mode full`: loads deduplicated Full UniProtKB sequences per family from `datasets/species_splits/{pair}_folds.csv` (falling back to `{group}/{family}_{train,test}.csv`).
   - `--dataset-mode swissprot`: loads curated Swiss-Prot sequences from `datasets/swissprot_splits/{pair}_folds.csv`.
2. **Deterministic Subsampling (`subsample_sequences`)**:
   - Large TrEMBL-dominated families (e.g., `gale`: `13,531` vs. `rmlb`: `12,465`, which would otherwise require `168.7M` inter-class alignments) are deterministically capped per family via `np.random.default_rng(seed=42)` (`replace=False`, preserving index order) at `--max-seqs 500`, bounding each comparison to at most `250,000` inter-class and `124,750` within-class pairs.
   - Families with `<= 500` sequences (38 of 39 families on Swiss-Prot; `gpcr_rhodopsin_like` capped at `500 / 1,658`) are evaluated without subsampling.
3. **Reproducible Execution**:
   ```bash
   /home/pmac/anaconda3/envs/afs/bin/python scripts/compute_mmseqs_identity.py --dataset-mode full --max-seqs 500 --seq-id-mode 2 --threads 16 --redo
   /home/pmac/anaconda3/envs/afs/bin/python scripts/compute_mmseqs_identity.py --dataset-mode swissprot --max-seqs 500 --seq-id-mode 2 --threads 16 --redo
   ```
   Supported CLI arguments: `--dataset-mode {full,swissprot}`, `--max-seqs` (default `500`, `0` disables capping), `--seq-id-mode {0,1,2}` (default `2`), `--seed` (default `42`), `--threads` (default `16`), `--pair`, and `--redo`.

---

## 4. Output Files & Summary Schema (`saved_results/identity/`)

For each `mode in {full, swissprot}` across all **24 pairs** (`39` unique families):

- `saved_results/identity/within_class_{mode}.pkl`: dictionary mapping each family name (`39` keys) to its 1D `np.float32` array of upper-triangle pairwise `fident` values.
- `saved_results/identity/inter_class_{mode}.pkl`: dictionary mapping each `{fam1}_vs_{fam2}` pair (`24` keys) to its 1D `np.float32` array of inter-class `fident` values.
- `saved_results/identity/identity_summary_{mode}.csv`: `72`-row table (`24 pairs x 3 comparisons`: `Within_Fam1`, `Inter_Class`, `Within_Fam2`) with columns:
  `Pair, Group, Fam1, Fam2, Comparison, Fam1_Total_Seqs, Fam2_Total_Seqs, Fam1_Sampled_Seqs, Fam2_Sampled_Seqs, Num_Pairs, Median, Q25, Q75, Mean, Std, Min, Max`.

---

## 5. Visualization & Verification

- **Plotting ([`src/visualization/plots.py`](../src/visualization/plots.py))**:
  - `plot_identity_pair_distributions(dataset_mode='full', ..., as_percent=True, save_path=...)` renders 24-panel within-class vs. inter-class sequence identity boxplots (`0–100%` scale, outliers hidden) via shared helper `_plot_pair_similarity_grid`.
  - `_resolve_repo_path` resolves default `saved_results/` paths relative to `BASE_DIR`, ensuring cells in [`notebooks/results_visualisation.ipynb`](../notebooks/results_visualisation.ipynb) (Cells 3 and 4) execute identically from `notebooks/` or repo root, exporting [`inter_class_identity_full.png`](../saved_results/identity/inter_class_identity_full.png) and [`inter_class_identity_swissprot.png`](../saved_results/identity/inter_class_identity_swissprot.png).
- **Automated Verification ([`tests/test_identity_pipeline.py`](../tests/test_identity_pipeline.py))**:
  - Verifies module imports, deterministic `subsample_sequences` behavior, exact within-class (`N(N-1)/2`) and inter-class (`N1 * N2`) cardinalities, non-zero exhaustiveness across `createdb` ID permutations on Swiss-Prot `tubulin_alpha` (`42` sequences, `861` pairs, `0` dropped pairs, `min > 0.30`), and full suite pass alongside [`tests/test_swissprot_pipeline.py`](../tests/test_swissprot_pipeline.py) (`12/12 OK`).
