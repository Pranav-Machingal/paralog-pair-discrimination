import os
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
if '--xla_disable_hlo_passes=multi_output_fusion' not in os.environ.get('XLA_FLAGS', ''):
  os.environ['XLA_FLAGS'] = f"{os.environ.get('XLA_FLAGS', '')} --xla_disable_hlo_passes=multi_output_fusion".strip()

import numpy as np
import jax
import jax.numpy as jnp
import jaxopt

def create_batched_hinge_solver(tol=1e-5, maxiter=50):
  """
  Creates a JIT-compiled, vmapped L-BFGS solver for class-weighted hinge loss.
  """
  def loss_fn(params, mask, X, y_mapped, pos_w, neg_w):
    w = params[:-1] * mask
    b = params[-1]
    margin = y_mapped * (jnp.dot(X, w) + b)
    hinge = jnp.maximum(0.0, 1.0 - margin)
    weights = jnp.where(y_mapped == 1.0, pos_w, neg_w)
    return jnp.sum(weights * hinge)

  solver = jaxopt.LBFGS(fun=loss_fn, tol=tol, maxiter=maxiter)
  
  # vmap over masks: axis 0
  batched_run = jax.vmap(solver.run, in_axes=(None, 0, None, None, None, None))
  return jax.jit(batched_run)

def _standardize_columns(X):
  """
  Standardizes columns to zero mean and unit variance (keeping divisor 1.0 for constant columns).
  For unregularized hinge loss with an intercept, this is an exact affine bijection on every active subspace.
  """
  X_arr = np.asarray(X, dtype=np.float32)
  col_mean = np.mean(X_arr, axis=0)
  col_std = np.std(X_arr, axis=0)
  col_std[col_std < 1e-8] = 1.0
  return (X_arr - col_mean[None, :]) / col_std[None, :]


def _run_adam_coalitions(X, y_mapped, pos_w, neg_w, masks, chunk_size=1024):
  """Evaluates coalition values v(S) = 1 - min hinge loss via batched cuBLAS GEMM Adam."""
  n_non_empty, n_features = masks.shape
  if n_non_empty == 0:
    return np.array([], dtype=np.float32)

  X_norm = _standardize_columns(X)
  sample_w = np.where(y_mapped == 1.0, pos_w, neg_w).astype(np.float32)
  yX_gpu = jnp.array(y_mapped[:, None] * X_norm, dtype=jnp.float32)
  y_gpu = jnp.array(y_mapped, dtype=jnp.float32)
  sw_gpu = jnp.array(sample_w, dtype=jnp.float32)

  v_chunks = []
  for start in range(0, n_non_empty, chunk_size):
    end = min(start + chunk_size, n_non_empty)
    valid_len = end - start
    chunk = masks[start:end]
    if valid_len < chunk_size:
      pad_masks = np.zeros((chunk_size - valid_len, n_features), dtype=np.float32)
      batch = np.vstack([chunk, pad_masks])
    else:
      batch = chunk
    vals_gpu = _CACHED_BATCHED_ADAM_FN(yX_gpu, y_gpu, sw_gpu, jnp.array(batch, dtype=jnp.float32))
    v_chunks.append(np.array(vals_gpu)[:valid_len])
  return np.concatenate(v_chunks, axis=0)


def compute_feature_scores_jax(X, y, num_permutations=500, alpha=0.5, random_seed=42, return_argmax=True):
  """
  GPU-accelerated MCI and Shapley value (SVEA) computation using standardized features
  and batched cuBLAS GEMM Adam for exact unregularized class-weighted hinge loss.
  """
  n_samples, n_features = X.shape
  y_mapped, pos_w, neg_w = _prepare_binary_labels_and_weights(y, alpha)
  perms, unique_subsets, perm_subset_indices = _build_aa_permutations(n_features, num_permutations, random_seed)

  non_empty_subsets = unique_subsets[1:]
  n_non_empty = len(non_empty_subsets)
  masks = np.zeros((n_non_empty, n_features), dtype=np.float32)
  for idx, s in enumerate(non_empty_subsets):
    masks[idx, list(s)] = 1.0

  v_values = np.zeros(len(unique_subsets), dtype=np.float32)
  v_values[1:] = _run_adam_coalitions(X, y_mapped, pos_w, neg_w, masks, chunk_size=1024)

  shapley_scores, mci_scores, mci_argmax = _aggregate_aa_scores(
    n_features, perms, unique_subsets, perm_subset_indices, v_values, num_permutations
  )
  if return_argmax:
    return shapley_scores, mci_scores, mci_argmax
  return shapley_scores, mci_scores

def _solve_batched_adam_hinge(yX, y_map, sample_w, masks, steps=2000, lr=0.25):
  """
  Batched cuBLAS GEMM Adam solver for unregularized class-weighted hinge loss over subspaces.
  Tracks best objective per subset and scales learning rate inversely with sqrt(active dims).
  """
  B, D = masks.shape
  W = jnp.zeros((D, B), dtype=jnp.float32)
  b = jnp.zeros((1, B), dtype=jnp.float32)
  mW = jnp.zeros_like(W)
  vW = jnp.zeros_like(W)
  mb = jnp.zeros_like(b)
  vb = jnp.zeros_like(b)
  best_loss = jnp.ones((B,), dtype=jnp.float32)
  mt = masks.T

  active_cnt = jnp.maximum(1.0, jnp.sum(masks, axis=1))
  lr_vec = jnp.clip(lr * (15.0 / jnp.sqrt(active_cnt)), 0.03, 0.8)

  def body(t, carry):
    W, b, mW, vW, mb, vb, best_loss = carry
    margins = jnp.dot(yX, W) + y_map[:, None] * b
    losses = jnp.sum(sample_w[:, None] * jnp.maximum(0.0, 1.0 - margins), axis=0)
    best_loss = jnp.minimum(best_loss, losses)
    active = (margins < 1.0).astype(jnp.float32) * sample_w[:, None]
    gW = -jnp.dot(yX.T, active) * mt
    gb = -jnp.sum(y_map[:, None] * active, axis=0, keepdims=True)
    step_lr = lr_vec[None, :] * 0.5 * (1.0 + jnp.cos(jnp.pi * t / steps))
    b1, b2, eps = 0.9, 0.99, 1e-8
    t1 = t + 1
    mW = b1 * mW + (1.0 - b1) * gW
    vW = b2 * vW + (1.0 - b2) * (gW * gW)
    mb = b1 * mb + (1.0 - b1) * gb
    vb = b2 * vb + (1.0 - b2) * (gb * gb)
    W = (W - step_lr * (mW / (1.0 - b1 ** t1)) / (jnp.sqrt(vW / (1.0 - b2 ** t1)) + eps)) * mt
    b = b - step_lr * (mb / (1.0 - b1 ** t1)) / (jnp.sqrt(vb / (1.0 - b2 ** t1)) + eps)
    return (W, b, mW, vW, mb, vb, best_loss)

  W, b, mW, vW, mb, vb, best_loss = jax.lax.fori_loop(
    0, steps, body, (W, b, mW, vW, mb, vb, best_loss)
  )
  margins = jnp.dot(yX, W) + y_map[:, None] * b
  final_losses = jnp.sum(sample_w[:, None] * jnp.maximum(0.0, 1.0 - margins), axis=0)
  return 1.0 - jnp.minimum(best_loss, final_losses)


_CACHED_BATCHED_ADAM_FN = jax.jit(_solve_batched_adam_hinge)


def _prepare_binary_labels_and_weights(y, alpha):
  """Maps binary labels to +1/-1 and computes class-balanced sample weights."""
  n_samples = len(y)
  y_unique = np.unique(y)
  assert len(y_unique) == 2, "Labels must be binary"

  y_mapped = np.ones(n_samples, dtype=np.float32)
  y_mapped[y == y_unique[0]] = 1.0
  y_mapped[y == y_unique[1]] = -1.0

  n_pos = np.sum(y_mapped == 1.0)
  n_neg = np.sum(y_mapped == -1.0)
  pos_w = np.float32(alpha / n_pos)
  neg_w = np.float32((1.0 - alpha) / n_neg)
  return y_mapped, pos_w, neg_w


def _build_aa_permutations(n_aa, num_permutations, random_seed):
  """Generates permutations over amino acids and indexes all unique subsets visited."""
  rng = np.random.default_rng(random_seed)
  perms = [rng.permutation(n_aa) for _ in range(num_permutations)]

  subset_to_idx = {(): 0}
  unique_subsets = [()]
  perm_subset_indices = []

  for perm in perms:
    curr_aa = []
    step_indices = [0]
    for aa in perm:
      curr_aa = sorted(curr_aa + [int(aa)])
      tup = tuple(curr_aa)
      if tup not in subset_to_idx:
        subset_to_idx[tup] = len(unique_subsets)
        unique_subsets.append(tup)
      step_indices.append(subset_to_idx[tup])
    perm_subset_indices.append(step_indices)

  return perms, unique_subsets, perm_subset_indices


def _aggregate_aa_scores(n_aa, perms, unique_subsets, perm_subset_indices, v_values, num_permutations):
  """Aggregates coalition characteristic function values into per-AA Shapley and MCI scores."""
  shapley_scores = np.zeros(n_aa, dtype=np.float64)
  mci_scores = np.full(n_aa, -np.inf, dtype=np.float64)
  mci_argmax = [()] * n_aa

  for p_idx, perm in enumerate(perms):
    step_indices = perm_subset_indices[p_idx]
    for step, aa in enumerate(perm):
      v_before = v_values[step_indices[step]]
      v_after = v_values[step_indices[step + 1]]
      marg = float(v_after - v_before)
      shapley_scores[aa] += marg
      if marg > mci_scores[aa]:
        mci_scores[aa] = marg
        mci_argmax[aa] = unique_subsets[step_indices[step]]

  shapley_scores /= num_permutations
  return shapley_scores, mci_scores, mci_argmax


def compute_tripeptide_aa_scores_jax(X, y, num_permutations=500, alpha=0.5, random_seed=42, return_argmax=True):
  """
  GPU-accelerated amino-acid wise MCI and Shapley value scoring for 8,000-d tripeptides (3-OAAC or TPC).
  Normalizes active columns to zero-mean unit-variance (exact affine bijection on every active subspace)
  and solves coalitions via batched cuBLAS GEMM Adam.
  """
  if X.shape[1] != 8000:
    raise ValueError("X must have 8000 dimensions for tripeptide features (3-OAAC or TPC).")

  n_aa = 20
  y_mapped, pos_w, neg_w = _prepare_binary_labels_and_weights(y, alpha)
  perms, unique_subsets, perm_subset_indices = _build_aa_permutations(n_aa, num_permutations, random_seed)

  non_empty_subsets = unique_subsets[1:]
  n_non_empty = len(non_empty_subsets)

  # Zero-mean unit-variance column scaling preserves exact unregularized LP optimum per subset
  X_arr = np.asarray(X, dtype=np.float32)
  col_mean = np.mean(X_arr, axis=0)
  col_std = np.std(X_arr, axis=0)
  col_std[col_std < 1e-8] = 1.0
  X_norm = (X_arr - col_mean[None, :]) / col_std[None, :]

  sample_w = np.where(y_mapped == 1.0, pos_w, neg_w).astype(np.float32)
  yX_gpu = jnp.array(y_mapped[:, None] * X_norm, dtype=jnp.float32)
  y_gpu = jnp.array(y_mapped, dtype=jnp.float32)
  sw_gpu = jnp.array(sample_w, dtype=jnp.float32)

  # Pre-encode amino-acid membership bool matrix and construct 8000-d masks chunk-by-chunk
  aa_bool = np.zeros((n_non_empty, n_aa), dtype=np.float32)
  for idx, aa_subset in enumerate(non_empty_subsets):
    aa_bool[idx, list(aa_subset)] = 1.0

  chunk_size = 1024
  v_chunks = []
  for start in range(0, n_non_empty, chunk_size):
    end = min(start + chunk_size, n_non_empty)
    valid_len = end - start
    ab = aa_bool[start:end]
    masks_chunk = (ab[:, :, None, None] * ab[:, None, :, None] * ab[:, None, None, :]).reshape(valid_len, 8000)
    if valid_len < chunk_size:
      pad_masks = np.zeros((chunk_size - valid_len, 8000), dtype=np.float32)
      masks_batch = np.vstack([masks_chunk, pad_masks])
    else:
      masks_batch = masks_chunk

    vals_gpu = _CACHED_BATCHED_ADAM_FN(yX_gpu, y_gpu, sw_gpu, jnp.array(masks_batch, dtype=jnp.float32))
    v_chunks.append(np.array(vals_gpu)[:valid_len])

  v_values = np.zeros(len(unique_subsets), dtype=np.float32)
  if v_chunks:
    v_values[1:] = np.concatenate(v_chunks, axis=0)

  shapley_scores, mci_scores, mci_argmax = _aggregate_aa_scores(
    n_aa, perms, unique_subsets, perm_subset_indices, v_values, num_permutations
  )
  if return_argmax:
    return shapley_scores, mci_scores, mci_argmax
  return shapley_scores, mci_scores


def compute_aa_scores_jax(X, y, num_permutations=500, alpha=0.5, random_seed=42, return_argmax=True):
  """
  GPU-accelerated amino-acid wise MCI and Shapley value scoring for dipeptides (400-d: 2-OAAC, DPC)
  or tripeptides (8,000-d: 3-OAAC, TPC). Permutes 20 amino acids, activating corresponding k-mer subsets.
  """
  if X.shape[1] == 8000:
    return compute_tripeptide_aa_scores_jax(
      X, y,
      num_permutations=num_permutations,
      alpha=alpha,
      random_seed=random_seed,
      return_argmax=return_argmax
    )
  if X.shape[1] != 400:
    raise ValueError("X must have 400 (dipeptide) or 8000 (tripeptide) dimensions for AA-wise scoring.")

  n_aa = 20
  y_mapped, pos_w, neg_w = _prepare_binary_labels_and_weights(y, alpha)
  perms, unique_subsets, perm_subset_indices = _build_aa_permutations(n_aa, num_permutations, random_seed)

  non_empty_subsets = unique_subsets[1:]
  n_non_empty = len(non_empty_subsets)

  # Construct 400-d dipeptide mask for each unique amino acid subset
  masks = np.zeros((n_non_empty, 400), dtype=np.float32)
  for idx, aa_subset in enumerate(non_empty_subsets):
    for i in aa_subset:
      for j in aa_subset:
        masks[idx, i * 20 + j] = 1.0

  v_values = np.zeros(len(unique_subsets), dtype=np.float32)
  v_values[1:] = _run_adam_coalitions(X, y_mapped, pos_w, neg_w, masks, chunk_size=1024)

  shapley_scores, mci_scores, mci_argmax = _aggregate_aa_scores(
    n_aa, perms, unique_subsets, perm_subset_indices, v_values, num_permutations
  )
  if return_argmax:
    return shapley_scores, mci_scores, mci_argmax
  return shapley_scores, mci_scores
