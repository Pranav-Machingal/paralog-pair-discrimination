# JAX-Accelerated Marginal Contribution Feature Importance (MCI) Computation

This document details the mathematical formulation, GPU optimisation algorithm, column-standardisation invariance proof, and reproducible workflow implemented in [`src/scoring/jax_scorer.py`](../src/scoring/jax_scorer.py) and driven by [`scripts/compute_feature_scores.py`](../scripts/compute_feature_scores.py).

---

## 1. Mathematical Formulation

### 1.1 Characteristic Value Function ($v(S)$)
For a binary paralog classification dataset $\{(x_j, y_j)\}_{j=1}^{N}$ with $y_j \in \{+1, -1\}$ (mapped from `y_unique[0] -> +1`, `y_unique[1] -> -1`), containing $n_+$ positive and $n_-$ negative sequences, let $\alpha \in (0, 1)$ denote the class-balance weight (default $\alpha = 0.5$). Define per-sample weights:
$$w_j^{(s)} = \begin{cases} \dfrac{\alpha}{n_+} & \text{if } y_j = +1, \\[6pt] \dfrac{1 - \alpha}{n_-} & \text{if } y_j = -1. \end{cases}$$

For any active feature subset $S \subseteq \{1, \ldots, D\}$, the minimum unregularised class-balanced hinge loss is defined as the convex linear programme:
$$\mathrm{tr\_er}(S) = \min_{w \in \mathbb{R}^D,\, b \in \mathbb{R}} \sum_{j=1}^{N} w_j^{(s)} \max\!\Bigl(0,\; 1 - y_j \bigl((m_S \odot w)^\top x_j + b\bigr)\Bigr),$$
where $m_S \in \{0, 1\}^D$ is the binary subspace mask with $(m_S)_\ell = \mathbb{I}[\ell \in S]$.

The characteristic (coalition) value function is:
$$v(S) = 1 - \mathrm{tr\_er}(S) \in [0, 1].$$

- When $S = \emptyset$ ($m_\emptyset = 0$), choosing $b = 0$ yields $\mathrm{tr\_er}(\emptyset) = \alpha + (1 - \alpha) = 1$, so $v(\emptyset) = 0$.
- When the two classes are linearly separable in subspace $S$, $\mathrm{tr\_er}(S) = 0$ and $v(S) = 1$.

### 1.2 Direct vs. Amino-Acid-Wise MCI
Let $\mathcal{A}$ be the set of $20$ standard amino acids (`STANDARD_AMINO_ACIDS`, $|\mathcal{A}| = 20$). To avoid extreme Monte Carlo variance over $D = 400$ or $D = 8{,}000$ individual $k$-mer features, every representation defines players over $\mathcal{A}$:

- **AAC (order $r = 1$, $D = 20$):** Direct feature-wise MCI over $\mathcal{T} = \mathcal{A}$ (`compute_feature_scores_jax`), activating mask entries $(m_S)_i = \mathbb{I}[i \in S]$.
- **DPC & 2-OAAC (order $r = 2$, $D = 400$):** Amino-acid-wise MCI (`compute_aa_scores_jax`). Subset $S \subseteq \mathcal{A}$ activates all $|S|^2$ ordered dipeptide features $g_2(S) = \{(i, j) : i, j \in S\}$ indexed at `i * 20 + j`.
- **TPC & 3-OAAC (order $r = 3$, $D = 8{,}000$):** Amino-acid-wise MCI (`compute_tripeptide_aa_scores_jax`). Subset $S \subseteq \mathcal{A}$ activates all $|S|^3$ ordered tripeptide features $g_3(S) = \{(i, j, k) : i, j, k \in S\}$ via the broadcasted tensor product `(ab[:, :, None, None] * ab[:, None, :, None] * ab[:, None, None, :]).reshape(valid_len, 8000)`.

In all cases, the MCI score of player $i \in \mathcal{A}$ is its maximum marginal contribution across coalitions not containing $i$:
$$\mathrm{MCI}(i) = \max_{S \subseteq \mathcal{A} \setminus \{i\}} \bigl[v(g_r(S \cup \{i\})) - v(g_r(S))\bigr],$$
where $g_1(S) \equiv S$. The implementation also records the witnessing coalition (`mci_argmax[i]`) and the Monte Carlo Shapley value from the same evaluated coalition table (`Shapley_Score`, though the manuscript reports MCI only).

### 1.3 Monte Carlo Permutation Sampling & Deduplication
Exact evaluation requires $2^{20} = 1{,}048{,}576$ coalitions per fold. Instead, `_build_aa_permutations(n_aa=20, num_permutations=500, random_seed=42)`:

1. Draws $P = 500$ independent uniform random permutations $\pi^{(1)}, \ldots, \pi^{(P)}$ of $\{0, \ldots, 19\}$ using `np.random.default_rng(random_seed)`.
2. Accumulates prefix coalitions $S^{(p)}_t = \mathrm{sorted}(\{\pi^{(p)}_0, \ldots, \pi^{(p)}_{t-1}\})$ for $t = 1, \ldots, 20$ (with $S^{(p)}_0 = \emptyset$ mapped to index `0`).
3. Deduplicates repeated coalitions into a canonical tuple table `unique_subsets` before invoking the GPU solver.

For $n_{\text{aa}} = 20$, $P = 500$, and `random_seed = 42`, the $500 \times 20 = 10{,}000$ prefix transitions collapse to **`7,623` unique coalitions** (`7,622` non-empty + $\emptyset$), saving ~24% of GPU solves. For every transition $(S^{(p)}_{t-1}, S^{(p)}_t)$ adding amino acid $a = \pi^{(p)}_{t-1}$:
$$\Delta^{(p)}_a = v(S^{(p)}_t) - v(S^{(p)}_{t-1}),$$
$$\widehat{\mathrm{MCI}}(a) = \max_{p \in \{1,\ldots,P\}} \Delta^{(p)}_a, \qquad \widehat{\phi}(a) = \frac{1}{P} \sum_{p=1}^{P} \Delta^{(p)}_a.$$

---

## 2. Exact Affine Invariance of Column Standardisation

Raw composition frequencies span vastly different dynamic ranges across amino acids and especially across sparse dipeptide/tripeptide columns, making first-order and low-budget quasi-Newton optimisers severely ill-conditioned. Before uploading to GPU, `_standardize_columns(X)` transforms the full matrix $X \in \mathbb{R}^{N \times D}$ column-wise in `float32`:
$$\tilde{x}_{j,\ell} = \frac{x_{j,\ell} - \mu_\ell}{\tilde{\sigma}_\ell}, \qquad \mu_\ell = \frac{1}{N}\sum_{j=1}^N x_{j,\ell}, \qquad \tilde{\sigma}_\ell = \begin{cases} \sigma_\ell & \text{if } \sigma_\ell \ge 10^{-8}, \\ 1.0 & \text{otherwise.} \end{cases}$$

**Why this preserves the exact optimal value $v(S)$ on every subspace $S$:**  
For any active subspace $S$ and any parameter pair $(w, b)$ with $w_\ell = 0$ for $\ell \notin S$, define:
$$\tilde{w}_\ell = \tilde{\sigma}_\ell w_\ell \;\; (\ell \in S), \qquad \tilde{w}_\ell = 0 \;\; (\ell \notin S), \qquad \tilde{b} = b + \sum_{\ell \in S} w_\ell \mu_\ell.$$
Then for every sample $j$:
$$\sum_{\ell \in S} \tilde{w}_\ell \tilde{x}_{j,\ell} + \tilde{b} = \sum_{\ell \in S} w_\ell (x_{j,\ell} - \mu_\ell) + b + \sum_{\ell \in S} w_\ell \mu_\ell = \sum_{\ell \in S} w_\ell x_{j,\ell} + b.$$
Because the objective is **unregularised** (no $\|w\|_2^2$ or $\|w\|_1$ penalty) and contains an unconstrained intercept $b$, this map is an exact affine bijection on every active subspace $S$, leaving $\mathrm{tr\_er}(S)$ and $v(S)$ mathematically invariant. (Constant columns retain $\tilde{\sigma}_\ell = 1.0$ to prevent division by zero.)

---

## 3. Batched cuBLAS GEMM Adam Solver (`_solve_batched_adam_hinge`)

Rather than dispatching independent per-coalition optimisers, `src/scoring/jax_scorer.py` packs `B = 1024` coalition masks into a dense matrix $M \in \{0, 1\}^{B \times D}$ and solves all `B` convex hinge-loss problems simultaneously via batched `float32` matrix multiplications (`cuBLAS` GEMM) inside a JIT-compiled `jax.lax.fori_loop`.

### 3.1 Input Chunking & Padding
For `7,622` non-empty coalitions and `chunk_size = 1024`, `_run_adam_coalitions` (used for `AAC`, `DPC`, `2-OAAC`) and `compute_tripeptide_aa_scores_jax` (used for `TPC`, `3-OAAC`) execute `8` padded batches (`8 × 1024 = 8192` slots; the final batch pads `570` zero masks and slices off `[:valid_len]`).

### 3.2 Vectorised Subgradient & Adam Update
Precompute $\tilde{Y}_X = y \odot \tilde{X} \in \mathbb{R}^{N \times D}$ (row-scaled by $y_j \in \{+1, -1\}$), $M^\top \in \{0, 1\}^{D \times B}$, weights $W \in \mathbb{R}^{D \times B}$, and intercepts $b \in \mathbb{R}^{1 \times B}$, all initialised to $0$.

Let $d_k = \max\bigl(1,\; \sum_{\ell=1}^D M_{k,\ell}\bigr)$ be the active dimension of coalition $k$. Its base learning rate scales inversely with $\sqrt{d_k}$:
$$\eta_k = \mathrm{clip}\!\left(\eta_0 \cdot \frac{15.0}{\sqrt{d_k}},\; 0.03,\; 0.8\right), \qquad \eta_0 = 0.25.$$

At iteration $t \in \{0, \ldots, T - 1\}$:
1. **Margins & losses:**
   $$Z = \tilde{Y}_X W + y b \in \mathbb{R}^{N \times B}, \qquad L_k^{(t)} = \sum_{j=1}^N w_j^{(s)} \max(0, 1 - Z_{j,k}).$$
2. **Best-loss retention** (monotonic envelope protecting against subgradient overshoot):
   $$L_k^{\text{best}} \leftarrow \min\!\bigl(L_k^{\text{best}},\, L_k^{(t)}\bigr).$$
3. **Masked subgradients:**
   $$A_{j,k} = \mathbb{I}[Z_{j,k} < 1]\, w_j^{(s)}, \qquad g_W = -(\tilde{Y}_X^\top A) \odot M^\top, \qquad g_b = -\sum_{j=1}^N y_j A_{j,\cdot}.$$
4. **Cosine-decayed Adam step** ($\beta_1 = 0.9$, $\beta_2 = 0.99$, $\epsilon = 10^{-8}$, bias-corrected with $t_1 = t + 1$):
   $$\eta_k^{(t)} = \frac{\eta_k}{2}\!\left(1 + \cos\!\frac{\pi t}{T}\right),$$
   $$m_W \leftarrow \beta_1 m_W + (1 - \beta_1) g_W, \qquad v_W \leftarrow \beta_2 v_W + (1 - \beta_2) g_W^2,$$
   $$W \leftarrow \left(W - \eta_k^{(t)} \frac{m_W / (1 - \beta_1^{t_1})}{\sqrt{v_W / (1 - \beta_2^{t_1})} + \epsilon}\right) \odot M^\top,$$
   with the analogous unmasked update for $b$.
5. **Final value:** After loop termination, one final loss $L_k^{(T)}$ is evaluated and returned as:
   $$v(S_k) = 1 - \min\!\bigl(L_k^{\text{best}},\, L_k^{(T)}\bigr).$$

### 3.3 Step Budgets & Solver History
| Feature Group | Dimension ($D$) | Standardised? | Optimizer | Steps ($T$) |
| :--- | :---: | :---: | :--- | :---: |
| `aac` | `20` | Yes | Batched Adam | `2,000` (current default) |
| `dpc`, `2oaac` | `400` | Yes | Batched Adam | `2,000` (current default) |
| `tpc`, `3oaac` | `8,000` | Yes | Batched Adam | `1,200` (existing CSVs verified exact) |

> **Why legacy `jaxopt.LBFGS(tol=1e-5, maxiter=50)` was replaced:**  
> Previously, `AAC`, `DPC`, and `2-OAAC` called unstandardised `create_batched_hinge_solver` (`jaxopt.LBFGS`, `maxiter=50`). Benchmarking against exact `HiGHS` LP solutions revealed `100%` of coalitions stopped early at `maxiter=50` with severe optimality gaps (`AAC` mean gaps `0.335–0.960`, `DPC`/`2-OAAC` mean gaps `0.936–0.988`, max `1.000`). Switching `AAC`/`DPC`/`2-OAAC` to standardised batched Adam (`steps=2000`) reduced mean LP gaps to **`0.00000–0.00002`** (max `0.00036`) while running ~350× faster (`0.67–0.86 s` per `AAC` fold). Pre-fix outputs are archived in `saved_results/archive_raw_lbfgs50/`.  
> The existing `TPC` (`8,000d`, `steps=1200`) values were verified already converged against exact `HiGHS` LP (mean gaps `0.00000–0.00003`, max `0.00008`).  
> `create_batched_hinge_solver` remains in `src/scoring/jax_scorer.py` solely for backwards compatibility and is no longer called by the scoring pipeline.

---

## 4. Runtime Configuration & Leakage-Free Workflow

### 4.1 Environment Flags
At import time, `src/scoring/jax_scorer.py` configures:
- `XLA_PYTHON_CLIENT_PREALLOCATE=false` (prevents JAX from reserving all GPU VRAM upfront).
- `--xla_disable_hlo_passes=multi_output_fusion` appended to `XLA_FLAGS` (avoids XLA fusion regressions on large batched GEMM loops).

### 4.2 Leakage-Free Per-Fold Protocol (`scripts/compute_feature_scores.py`)
In `--dataset-mode swissprot` (and whenever `--per-fold` is passed), each outer fold $k \in \{0, \ldots, 4\}$ is scored strictly on the outer training partition `Fold != k` from `datasets/swissprot_splits/{pair}_folds.csv` (or `datasets/species_splits/{pair}_folds.csv` for Full UniProtKB):

```bash
# Swiss-Prot-only per-fold MCI scoring (24 pairs x 5 folds)
/home/pmac/anaconda3/envs/afs/bin/python scripts/compute_feature_scores.py \
  --dataset-mode swissprot --features aac dpc 2oaac --backend jax --permutations 500 --alpha 0.5 --seed 42 --redo

# Optional exact CPU simplex backend (via src/scoring/gurobi_scorer.py)
/home/pmac/anaconda3/envs/afs/bin/python scripts/compute_feature_scores.py \
  --dataset-mode swissprot --features aac --backend gurobi --workers 10 --pair histone_h2a_vs_histone_h2b
```

CLI flags: `--features`, `--split-type {species,cluster}`, `--dataset-mode {full,swissprot}`, `--per-fold`, `--n-folds` (default `5`), `--backend {jax,gurobi}`, `--permutations` (default `500`), `--alpha` (default `0.5`), `--seed` (default `42`), `--workers` (default `10`), `--redo`, `--pair`.

### 4.3 Output CSV Schema (`per-fold` mode)
Written to `saved_results/feature_importance_scores_swissprot_only.csv` (`24 pairs × 5 feature groups × 20 AAs = 2,400 rows`):

- Metadata: `Pair`, `Feature_Group`, `Feature_Idx`, `Amino_Acid`
- Fold summaries (population s.d., `np.std` with `ddof=0`): `MCI_Score`, `MCI_Score_Std`, `Shapley_Score`, `Shapley_Score_Std`
- Per-fold values for `k in {0, 1, 2, 3, 4}`: `MCI_Score_Fold{k}`, `Shapley_Score_Fold{k}`, `MCI_Argmax_Fold{k}`, `MCI_Argmax_Size_Fold{k}`

*(A non-`--per-fold` legacy mode writes `saved_results/feature_importance_scores.csv` using `Fold != 0` only, with unindexed `MCI_Argmax` and `MCI_Argmax_Size` columns.)*

---

## 5. Known Practical Notes
- **Exact deterministic `random_seed=42`:** All 5 folds share the same 500 amino-acid permutations so fold-to-fold MCI differences reflect data variation rather than permutation Monte Carlo noise.
- **Note on `float32` precision:** Standardised matrices, masks, and Adam states execute in `float32` for GPU GEMM throughput; final `MCI_Score` and `Shapley_Score` aggregations accumulate in `float64`.
- **Single-feature edge case:** The solver uses `v(S) = 1 - min_loss`, which is always nonnegative in exact arithmetic when $S \supseteq \emptyset$. Tiny negative floating-point rounding residuals (if a coalition stops marginally above `1.0`) are absent in practice after standardisation and `best_loss` tracking.
