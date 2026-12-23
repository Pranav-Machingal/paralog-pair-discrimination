import numpy as np
from src.features.composition import STANDARD_AMINO_ACIDS
from src.scoring.jax_scorer import compute_feature_scores_jax, compute_aa_scores_jax
from src.scoring import compute_scores, compute_aa_scores

def test_feature_scores_jax_argmax_structure():
  # Create synthetic binary classification dataset with 20 features
  np.random.seed(42)
  X = np.random.randn(60, 20).astype(np.float32)
  # Give first 2 features strong discriminative power
  y = np.where(X[:, 0] + X[:, 1] > 0, 1, 0)
  
  # Test with return_argmax=True
  sh, mci, argmax = compute_feature_scores_jax(X, y, num_permutations=20, random_seed=42, return_argmax=True)
  assert len(sh) == 20
  assert len(mci) == 20
  assert len(argmax) == 20
  
  # Test with return_argmax=False
  sh_no, mci_no = compute_feature_scores_jax(X, y, num_permutations=20, random_seed=42, return_argmax=False)
  np.testing.assert_allclose(sh, sh_no)
  np.testing.assert_allclose(mci, mci_no)
  
  # Check mathematical properties of argmax
  for i in range(20):
    # An element cannot be in its own predecessor coalition
    assert i not in argmax[i], f"Feature {i} should not be in its own argmax coalition!"
    assert isinstance(argmax[i], tuple), f"Argmax for {i} should be a tuple!"
    # Coalition elements must be valid feature indices
    for elem in argmax[i]:
      assert 0 <= elem < 20

def test_aa_scores_jax_argmax_structure():
  # Create synthetic 400-d dipeptide feature dataset
  np.random.seed(42)
  X = np.random.randn(40, 400).astype(np.float32)
  y = np.where(X[:, 0] > 0, 1, 0)
  
  sh, mci, argmax = compute_aa_scores_jax(X, y, num_permutations=20, random_seed=42, return_argmax=True)
  assert len(sh) == 20
  assert len(mci) == 20
  assert len(argmax) == 20
  
  for aa in range(20):
    assert aa not in argmax[aa], f"Amino acid {aa} should not be in its own argmax coalition!"
    assert isinstance(argmax[aa], tuple)
    for elem in argmax[aa]:
      assert 0 <= elem < 20

def test_unified_wrapper_return_argmax():
  np.random.seed(42)
  X = np.random.randn(30, 20).astype(np.float32)
  y = np.where(X[:, 0] > 0, 1, 0)
  
  res_3 = compute_scores(X, y, num_permutations=10, random_seed=42, backend='jax', return_argmax=True)
  assert len(res_3) == 3
  
  res_2 = compute_scores(X, y, num_permutations=10, random_seed=42, backend='jax', return_argmax=False)
  assert len(res_2) == 2

if __name__ == '__main__':
  print("Running test_feature_scores_jax_argmax_structure...")
  test_feature_scores_jax_argmax_structure()
  print("Running test_aa_scores_jax_argmax_structure...")
  test_aa_scores_jax_argmax_structure()
  print("Running test_unified_wrapper_return_argmax...")
  test_unified_wrapper_return_argmax()
  print("All MCI argmax tests passed successfully!")
