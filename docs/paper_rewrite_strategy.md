# Strategy to Rewrite the Paralog Classification Paper (20 Pairs -> 24 Pairs)

> **Status**: Finalized, verified **24-pair** manuscript blueprint built atop [`docs/paralog-paper/review_commons/paper.tex`](paralog-paper/review_commons/paper.tex) and [`docs/data_download_and_preprocessing.md`](data_download_and_preprocessing.md). Every metric below reflects the canonical non-sliced 24-pair CSVs in [`saved_results/`](../saved_results/) (`20` baseline pairs + `nsat`, `sdr`, `nucleotidyl_cyclase`, `gh13`).

---

## 1. Strategic Reframing: Profile HMMs vs. Sequence-Order Linear SVMs Under Curated Species-Disjoint Generalization

In [`review_commons/paper.tex`](paralog-paper/review_commons/paper.tex), the original narrative argues that composition-based Linear SVMs (`AAC`, `2-OAAC`, physicochemical groupings) can distinguish 20 paralog pairs on random 80:20 Full-UniProtKB splits, using AAC MCI to identify functional determinants.

To integrate all updated experimental results coherently into a high-impact revision, **re-anchor the central thesis around a direct head-to-head comparison between alignment/generative Profile HMMs and discriminative compositional / sequence-order Linear SVMs across curation regimes**:

1. **Thesis Sentence**: On Full UniProtKB (`SwissProt + TrEMBL`), Profile HMMs achieve near-ceiling performance (**0.9779** mean balanced accuracy across 24 pairs), largely aided by automated InterPro/Pfam profile-HMM propagation underlying unreviewed TrEMBL annotations. When evaluated strictly on manually curated **SwissProt-only** entries under leakage-free **Protocol A species-disjoint splits**, Profile HMMs suffer by far the sharpest mean degradation (**$-5.68$ pp**, dropping to **0.9212 ± 0.1159** and collapsing drastically on divergent paralogs such as `trypsin_vs_chymotrypsin` [$-41.0$ pp to `0.5690`] and `cdk1_vs_cdk2` [$-37.1$ pp to `0.6000`]), whereas **every sequence-order Linear SVM representation outperforms Profile HMMs on SwissProt-only** (**`3-OAAC`: `0.9512 ± 0.0549` [$-1.72$ pp drop]**, **`2-OAAC`: `0.9398 ± 0.0600` [$-2.38$ pp drop]**, **`TPC`: `0.9388 ± 0.0895`**, **`DPC`: `0.9340 ± 0.0827`**) while identifying experimentally/structurally meaningful residue determinants via fold-isolated **MCI** Top-`K` (`3, 5, 10`) subsets.
2. **Cohesive Three-Act Narrative**:
   - **Act I (Full Dataset, 24 Pairs)**: Contrast Profile HMM (`0.9779`) head-to-head against Linear SVMs (`TPC`: `0.9798`, `DPC`: `0.9779`, `3-OAAC`: `0.9684`, `2-OAAC`: `0.9636`, `AAC`: `0.9156`), motivating why TrEMBL HMM-derived labels necessitate a curated SwissProt evaluation.
   - **Act II (SwissProt-Only Reality Check, 24 Pairs)**: Quantify Full $\to$ SwissProt-only drops (`Profile HMM` $-5.68$ pp mean & $\sigma=11.59\%$ vs. `3-OAAC` $-1.72$ pp & $\sigma=5.49\%$), examining pairwise failure modes where MSAs/HMMs fail under scarce curated sequences while $k$-mer / ordered-tuple SVMs maintain $>93\%$ average separation.
   - **Act III (SwissProt Interpretability: Per-Fold `MCI` & Top-`K`, 24 Pairs)**: Show that restricting to just Top-10 `MCI`-ranked amino acids matches or beats full high-dimensional feature sets (`TPC` Top-10: **`95.1%`** vs. full `93.9%`) while mapping top determinants to catalytic pockets and oligomerization interfaces.

---

## 2. Dataset Expansion Plan (20 Pairs -> 24 Pairs)

Upgrade Table 1 (`tab:datasets` in `review_commons/paper.tex`) from **20 paralog pairs (31 families)** to **24 paralog pairs** across **16 enzyme/receptor groups**, documenting the four added paralog systems:

| Pair # | Group | Paralog Pair | Protocol A Full Seqs (Shared Sp) | SwissProt Seqs (`n1 / n2`, Shared Sp) | Scientific Benchmark Role |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **1–20** | Baseline 12 groups | Existing 20 pairs (`Lysozyme-like`, `Trypsin/Chymotrypsin`, `Tubulins`, `IL-1`, `Histones`, `CYP3/51`, `3 Globins`, `6 GPCRs`, `LDH/MDH`, `LDH-A/B`, `Gα s/i`, `CDK1/2`, `α-Crystallin/sHSP`) | Existing Full Protocol A splits | Existing SP Protocol A splits | Core continuity with `review_commons/paper.tex`, upgraded to 5-fold Protocol A; includes `trypsin_vs_chymotrypsin` and `cdk1_vs_cdk2` HMM failure cases. |
| **21** | `nsat` | `c3_nsat_vs_c4_nsat` (DegT/DnrJ/EryC1 sugar aminotransferases, `PF01041`) | 4,294 (151) | 39 (`7 / 32`, 0) | Extreme SwissProt imbalance; Profile HMM drops $-7.91$ pp to `0.9000` while `3-OAAC` hits `0.9214`. |
| **22** | `sdr` | `gale_vs_rmlb` (SDR Rossmann-fold epimerase/dehydratase) | 25,996 (6,362) | 42 (`23 / 19`, 6) | Largest TrEMBL scale; `TPC` reaches `1.0000` vs Profile HMM `0.9417` ($-5.51$ pp drop) on SP. |
| **23** | `nucleotidyl_cyclase` | `adenylate_cyclase_vs_guanylate_cyclase` (Class III cyclases, `PF00211`) | 15,054 (767) | 125 (`53 / 72`, 7) | Nucleotide specificity paralogs; `TPC` achieves `0.9989` (Full) and `0.9833` (SP), beating HMM (`0.9980` / `0.9742`). |
| **24** | `gh13` | `alpha_amylase_vs_alpha_glucosidase` (GH13 hydrolases, `PF00128`) | 728 (3) | 80 (`66 / 14`, 3) | `DPC` achieves `0.9978` (Full) / `0.9555` (SP), beating `profile_hmm` (`0.9778` Full / `0.9370` SP). |

**Reporting Schema for Updated Table 1**: Report **Full Count (`SP + TrEMBL`, shared species)**, **SwissProt Count (`n1 / n2`, shared species)**, and **Mean ± Std Sequence Length (aa)** (replacing the single 80:20 random Train/Test table).

---

## 3. Section-by-Section Rewrite Strategy

### Section 1: Introduction (Replacing Lines 58–82 of `paper.tex`)
- **Keep**: Motivation on exponential sequence growth vs. sparse manual curation (`~0.57%` reviewed), paralog homology twilight zone (upgraded to MMseqs2 sequence identity overlap in `Figure 1` [`inter_class_identity_full.png`]), and site-directed mutagenesis targeting.
- **Add / Pivot**:
  1. Acknowledge classical composition–function studies (`\cite{nishikawa1982,AAC_nakashima1986folding,aac_to_activity_2025}`) and MSA-based specificity-determining position predictors (`SDPpred`, `\cite{kalinina2004sdppred}`), positioning alignment-free sequence-order SVMs + fold-isolated MCI as complementary when MSAs/HMMs degrade.
  2. Introduce **Profile HMMs** (`\cite{pHMM_eddy1998}`) directly alongside order 1–3 linear SVMs (`AAC, DPC, TPC, 2-OAAC, 3-OAAC`) rather than relying solely on Figure 1 global identity cutoffs.
  3. Motivate both **TrEMBL profile-HMM circularity** (`\cite{uniprot2021uniprot,mistry2021pfam}`) and **taxonomic/ortholog leakage** (mitigated via 5-fold strict species-disjoint Protocol A splits across **24 pairs / 39 families**).
  4. Highlight headline **Full vs. SwissProt-only** results (`Profile HMM` `~98% -> 92.1%` vs. `3-OAAC` `95.1%`) and **fold-isolated `MCI` Top-10** (`TPC` `93.9% -> 95.1%`).

### Section 2: Methodology — Preprocessing, Splits, Training & Feature Scoring

#### 2.1 Data Preprocessing (`->` Ref. [`data_download_and_preprocessing.md`](data_download_and_preprocessing.md))
- Dual UniProtKB acquisition (`reviewed:true` SwissProt vs. `reviewed:false` TrEMBL) excluding fragments (`fragment:false`) with strict mutual exclusions across EC/gene tags, retaining full precursor sequences.
- **SwissProt-anchored $3\sigma$ outlier filter**: compute $\mu_{\text{SP}}, \sigma_{\text{SP}}$ strictly on reviewed entries (`effective_std = max(σ_SP, 0.02·μ_SP, 5.0)`), then filter `SwissProt + TrEMBL`.
- **Redundancy elimination**: exact sequence deduplication prioritizing SwissProt representatives, followed by **95% LCSS connected-components deduplication** ($\text{LCS}(s_i, s_j)/\max(|s_i|, |s_j|) \ge 0.95$) accelerated losslessly via length-bounds and 27-AA histogram overlap pruning (`find_redundant_components_95`).

#### 2.2 Protocol A Strict Species-Disjoint Cross-Validation
- Replace `paper.tex:154` ("randomly split 80:20"):
  - Normalize binomial organism names (`clean_species`); greedily balance co-occurring shared species across 5 folds, then distribute orphan species to balance class proportions.
  - Strictly guarantee $S_{\text{train}}^{(k)} \cap S_{\text{test}}^{(k)} = \emptyset \;\forall k \in \{0..4\}$ across both **Full** (`datasets/species_splits/`) and **SwissProt-only** (`datasets/swissprot_splits/`) benchmarks, logging secondary `Species_Matched_Test_Balanced_Accuracy` on shared-species subsets.

#### 2.3 Feature Representations, SVM Training & Profile HMM Baseline
- **Hierarchical Sequence Features**:
  - `AAC` ($20\text{d}$), `2-OAAC` ($400\text{d}$, non-contiguous ordered 2-tuples $1 \le j_1 < j_2 \le L$ — *correcting `paper.tex:177`'s index typo*), `DPC` ($400\text{d}$, contiguous dipeptides), `3-OAAC` ($8,000\text{d}$, non-contiguous ordered 3-tuples), and `TPC` ($8,000\text{d}$, contiguous tripeptides).
  - *(Place physicochemical groupings [`4group, 6group, Dayhoff, Conjoint Triad, Taylor, Multilabel`] evaluated on Full into Supplementary Table S2 for clean main-text comparison.)*
- **Coarse-to-Fine `(C, alpha)` Linear SVM Hyperparameter Tuning**:
  - Within each outer training fold (`Fold != k`), run 5-fold stratified inner CV (`effective_splits = max(2, min(5, min_samples))`), standardizing features inside each inner split (`StandardScaler`).
  - Optimize **class-weighted hinge loss** (`LinearSVC`) over a **2-stage coarse-to-fine grid**: coarse logarithmic scan in regularization $C \in [10^{-4}, 10^{3}]$ × class weight $\alpha \in \{0.1, 0.3, 0.5, 0.7, 0.9\}$, followed by a 5×5 fine local grid maximizing validation **AM score (Balanced Accuracy)**.
- **Profile HMM (`Clustal Omega` + `HMMER3`)**:
  - Align class-1 and class-2 training sets independently with `clustalo`, build HMMs with `hmmbuild`, score via `hmmsearch`, and tune scoring mode (`full` vs `dom`), pseudocount/null blend `gamma`, and decision threshold `theta` on training/inner validation sequences before evaluating held-out fold $k$.

#### 2.4 SwissProt-Only Per-Fold Feature Importance (`MCI`) & Top-`K`
- Evaluated strictly on **SwissProt-only** outer training folds (`Fold != k`, $k=0..4$) via GPU-accelerated JAX Monte Carlo sampling (`500` permutations, $\alpha = 0.5$), computing fold-isolated **Marginal Contribution Feature Importance (`MCI`)**.
- Amino-acid-wise grouping maps $400\text{d}$ (`2-OAAC, DPC`) to $k^2$ subspaces and $8,000\text{d}$ (`3-OAAC, TPC`) to $k^3$ subspaces for $S \subseteq \mathcal{A}$.
- Output decoupled per-fold tables (`Mean ± Std` across 5 folds + `Fold0..4` rankings), ensuring **zero test-fold leakage** when retraining Top-`K` ($K \in \{3, 5, 10\}$) classifiers using strictly fold $k$'s own ranked amino acids.

---

## 4. Verified 24-Pair Empirical Results Summary

### Act I vs. Act II — Full vs. SwissProt-Only Comparison (Test Balanced Accuracy Across Canonical 24 Pairs)

| Model / Feature | Full Mean ± Std | SwissProt Mean ± Std | Mean Drop (`Full − SP`) | Median Drop | Narrative Insight |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Profile HMM`** | 0.9779 ± 0.0601 | **0.9212 ± 0.1159** | **$-0.0568$ (-5.68 pp)** | $-0.0182$ | Steepest mean drop & >2x higher SP variance; tied near-top on Full (TrEMBL circularity), lags **all 4 sequence-order SVMs** on curated SP. |
| **`3-OAAC` (`8000d`)** | 0.9684 ± 0.0532 | **0.9512 ± 0.0549** | **$-0.0172$ (-1.72 pp)** | $-0.0105$ | **Best overall SwissProt accuracy (`+3.00 pp` over HMM)** and **smallest Full->SP mean drop**. |
| **`2-OAAC` (`400d`)** | 0.9636 ± 0.0590 | **0.9398 ± 0.0600** | **$-0.0238$ (-2.38 pp)** | $-0.0110$ | Strongest low-dimensional robustness (`+1.86 pp` over HMM, nearly 2x lower SP variance). |
| **`TPC` (`8000d`)** | **0.9798 ± 0.0475** | **0.9388 ± 0.0895** | $-0.0410$ (-4.10 pp) | **$-0.0074$** | **Highest Full accuracy** (`0.9798`) & lowest median SP drop ($0.74$ pp); beats HMM (`+1.76 pp`) on SP. |
| **`DPC` (`400d`)** | 0.9779 ± 0.0501 | **0.9340 ± 0.0827** | $-0.0439$ (-4.39 pp) | $-0.0187$ | Excels on enzyme substrate shifts (`GH13`: `0.9978` Full / `0.9555` SP). |
| **`AAC` (`20d`)** | 0.9156 ± 0.0784 | 0.8866 ± 0.0805 | $-0.0290$ (-2.90 pp) | $-0.0201$ | Lightweight 20d baseline beats HMM cleanly on divergent kinases/proteases (`cdk1_vs_cdk2`: `0.9500` vs `0.6000`). |

**Highlighted Profile-HMM Drops on Curated SwissProt-Only vs. Linear SVMs**:
- `trypsin_vs_chymotrypsin`: `profile_hmm` `0.9794 -> 0.5690` (**$-41.03$ pp**) vs. `3-OAAC` **`0.9809`** (`2-OAAC`: `0.9026`, `TPC`: `0.8729`).
- `cdk1_vs_cdk2`: `profile_hmm` `0.9715 -> 0.6000` (**$-37.15$ pp**) vs. `3-OAAC` **`0.9667`** (`AAC`: `0.9500`, `DPC`: `0.9000`).
- `cytochrome_p450_cyp3_vs_cytochrome_p450_cyp51`: `profile_hmm` `0.9972 -> 0.8674` (**$-12.98$ pp**) vs. `2-OAAC` / `3-OAAC` **`0.9600`**.
- `interleukin_1_alpha_vs_interleukin_1_beta`: `profile_hmm` `1.0000 -> 0.9000` (**$-10.00$ pp**) vs. `2-OAAC` / `3-OAAC` **`0.9750`**.
- `lysozyme_c_vs_alpha_lactalbumin`: `profile_hmm` `0.9941 -> 0.9083` (**$-8.58$ pp**) vs. `2-OAAC` / `DPC` / `3-OAAC` / `TPC` **`1.0000`**.
- `c3_nsat_vs_c4_nsat`: `profile_hmm` `0.9791 -> 0.9000` (**$-7.91$ pp**) vs. `3-OAAC` **`0.9214`**.
- `ldh_a_vs_ldh_b`: `profile_hmm` trails at `0.7567` on SP while `TPC` reaches **`0.8333`** (`DPC`: `0.8167`).
- `gale_vs_rmlb`: `profile_hmm` drops `0.9967 -> 0.9417` (**$-5.51$ pp**) while `TPC` hits **`1.0000`** (`DPC`: `0.9750`).
- `alpha_amylase_vs_alpha_glucosidase` (GH13): `profile_hmm` (`0.9778 -> 0.9370`, $-4.08$ pp) is outperformed on both Full and SP by `DPC` (`0.9978 -> 0.9555`).
- `adenylate_cyclase_vs_guanylate_cyclase`: `tpc` (`0.9989` Full / `0.9833` SP) outperforms `profile_hmm` (`0.9980` Full / `0.9742` SP) in both regimes.

### Act III — SwissProt-Only `MCI` Top-`K` (`3, 5, 10`) Performance Across Canonical 24 Pairs (% Test Balanced Accuracy)

| Feature | Top-3 (%) | Top-5 (%) | Top-10 (%) | Full Feature SwissProt Baseline (%) | Regularization & Sparsity Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `AAC` | 72.5 ± 12.6 | 79.0 ± 10.2 | 85.2 ± 10.1 | 88.7 ± 8.0 | Top-10 retains 96% of full AAC predictive power |
| `2-OAAC` | 76.4 ± 11.3 | 84.3 ± 9.4 | 91.1 ± 5.8 | 94.0 ± 6.0 | 100d ($10^2$) exceeds `91%` across all 24 pairs |
| `DPC` | 75.6 ± 14.1 | 84.5 ± 11.5 | **93.1 ± 6.5** | 93.4 ± 8.3 | Matches full 400d DPC while reducing std (`6.5%` vs `8.3%`) |
| `3-OAAC` | **85.8 ± 11.9** | **91.5 ± 7.2** | 93.9 ± 5.2 | **95.1 ± 5.5** | Top-5 (`125d`, 1.56% of 8000d) already breaks `91.5%` |
| `TPC` | 79.0 ± 11.1 | 90.3 ± 7.1 | **95.1 ± 5.0** | 93.9 ± 8.9 | **Beats Full `8000d` TPC (+1.2 pp) while cutting variance nearly in half (`5.0%` vs `8.9%`)** |

---

## 5. Planned Figures, Tables & Transition Checklist From `review_commons/paper.tex`

1. **Table 1 (`tab:datasets`)**: Upgrade to 24 rows showing Full & SwissProt sample counts, shared species counts, and lengths across Protocol A splits.
2. **Figure 1 *(Updated)***: MMseqs2 within-class vs. inter-class pairwise sequence identity boxplots across 24 pairs ([`mmseqs_sequence_identity_scoring.md`](mmseqs_sequence_identity_scoring.md)) + Protocol A $S_{\text{train}} \cap S_{\text{test}} = \emptyset$ split diagram.
3. **Figure 2 / Table 2**: Full Dataset head-to-head heatmap / table (`Profile HMM` vs `AAC, 2-OAAC, DPC, 3-OAAC, TPC`, 24 pairs Mean ± Std).
4. **Figure 3 *(New Hero Figure)***: Paired slope / dumbbell plot comparing **Full -> SwissProt-Only Performance Drop ($\Delta$)** across all 24 pairs (`Profile HMM` $-5.68$ pp mean & $-41.0$ pp tail drops vs. `3-OAAC` $-1.72$ pp / `2-OAAC` $-2.38$ pp).
5. **Table 3 *(Upgraded `tab:combined_topk_classification`)***: SwissProt-Only Full vs. `MCI` Top-`3, 5, 10` across `AAC, 2-OAAC, DPC, 3-OAAC, TPC` (beating or matching Profile HMM at `K=10` for `DPC`/`3-OAAC`/`TPC`).
6. **Figure 4 *(Upgraded `fig:aac_mci_scores`)***: Fold-averaged `MCI ± Std` residue profiles + structural mapping overlays (`Tubulins`, `Histones`, `Globins`, plus new enzymes).
7. **Supplementary Tables**: Full physicochemical grouping results on Full (`4group, 6group, Dayhoff, Conjoint Triad, Taylor, Multilabel`), tuned `(C, alpha)` and HMM `(stype, gamma, theta)` hyperparameters, `K=7` Top-`K` rows, and `Species_Matched_Test_Balanced_Accuracy`.
