from src.scoring.jax_scorer import compute_feature_scores_jax, compute_aa_scores_jax
from src.scoring.gurobi_scorer import compute_feature_scores_gurobi, compute_aa_scores_gurobi
from src.scoring.lcss import compute_lcs, pairwise_lcss_same, pairwise_lcss_diff

def compute_scores(X, y, num_permutations=500, alpha=0.5, random_seed=42, backend='jax', num_workers=10, return_argmax=True):
  """
  Unified wrapper for MCI and Shapley score computation.
  backend: 'jax' (GPU-accelerated) or 'gurobi' (CPU simplex).
  """
  if backend == 'jax':
    return compute_feature_scores_jax(X, y, num_permutations=num_permutations, alpha=alpha, random_seed=random_seed, return_argmax=return_argmax)
  elif backend == 'gurobi':
    return compute_feature_scores_gurobi(X, y, num_permutations=num_permutations, alpha=alpha, random_seed=random_seed, num_workers=num_workers, return_argmax=return_argmax)
  else:
    raise ValueError(f"Unknown backend: {backend}. Choose 'jax' or 'gurobi'.")

def compute_aa_scores(X, y, num_permutations=500, alpha=0.5, random_seed=42, backend='jax', num_workers=10, return_argmax=True):
  """
  Unified wrapper for amino-acid wise MCI and Shapley score computation for 400-d dipeptides (2-OAAC, DPC)
  and 8,000-d tripeptides (3-OAAC, TPC).
  """
  if backend == 'jax':
    return compute_aa_scores_jax(X, y, num_permutations=num_permutations, alpha=alpha, random_seed=random_seed, return_argmax=return_argmax)
  elif backend == 'gurobi':
    return compute_aa_scores_gurobi(X, y, num_permutations=num_permutations, alpha=alpha, random_seed=random_seed, num_workers=num_workers, return_argmax=return_argmax)
  else:
    raise ValueError(f"Unknown backend: {backend}. Choose 'jax' or 'gurobi'.")
