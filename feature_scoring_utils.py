import numpy as np
from scipy.optimize import linprog

class FeatureScorer:
  def __init__(self, X, y):
    """
    Helper class to evaluate the characteristic function v(S) for a subset of features S.
    """
    self.X = np.array(X)
    self.y = np.array(y)
    
    y_unique = np.unique(self.y)
    assert len(y_unique) == 2, "Labels must be binary"
    
    # Map labels to 1 and -1
    self.y_mapped = np.ones(self.X.shape[0])
    self.y_mapped[self.y == y_unique[0]] = 1
    self.y_mapped[self.y == y_unique[1]] = -1
    
    self.P_idx = np.where(self.y_mapped == 1)[0]
    self.Q_idx = np.where(self.y_mapped == -1)[0]
    
    self.cache = {}
    
  def _compute_tr_er(self, S_tup):
    """
    Solves the LP for class-balanced hinge loss using the features in S_tup.
    """
    if len(S_tup) == 0:
      return 1.0
      
    X_sub = self.X[:, list(S_tup)]
    n, d = X_sub.shape
    n_P = len(self.P_idx)
    n_Q = len(self.Q_idx)
    
    # Variables: w (size d), b (size 1), xi (size n)
    c = np.zeros(d + 1 + n)
    c[d + 1 + self.P_idx] = 1.0 / (2 * n_P)
    c[d + 1 + self.Q_idx] = 1.0 / (2 * n_Q)
    
    # Constraints: -y_j * (X_j @ w + b) - xi_j <= -1
    A_ub = np.zeros((n, d + 1 + n))
    A_ub[:, :d] = -self.y_mapped[:, np.newaxis] * X_sub
    A_ub[:, d] = -self.y_mapped
    
    # Diagonal for -xi
    rows, cols = np.diag_indices(n)
    A_ub[rows, d + 1 + cols] = -1.0
    
    b_ub = -np.ones(n)
    
    # Bounds: w and b are unbounded, xi >= 0
    bounds = [(None, None)] * (d + 1) + [(0, None)] * n
    
    # Highs solver is extremely fast for this type of LP
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
    if res.success:
      return res.fun
    return 1.0
    
  def get_v(self, S):
    """
    Returns v(S) = 1 - tr_er(S). Uses caching for efficiency during Monte Carlo sampling.
    """
    S_tup = tuple(sorted(S))
    if S_tup in self.cache:
      return self.cache[S_tup]
      
    if len(S_tup) == 0:
      val = 0.0
    else:
      tr_er = self._compute_tr_er(S_tup)
      val = 1.0 - tr_er
      
    self.cache[S_tup] = val
    return val

def compute_feature_scores(X, y, num_permutations=1000):
  """
  Computes MCI and Shapley value (SVEA) scores for features.
  
  Parameters:
  X (np.ndarray): Feature matrix of shape (n_samples, n_features).
  y (np.ndarray): Binary labels of shape (n_samples,).
  num_permutations (int): Number of Monte Carlo permutations.
  
  Returns:
  tuple: (shapley_scores, mci_scores) where each is a 1D numpy array of size n_features.
  """
  n_features = X.shape[1]
  scorer = FeatureScorer(X, y)
  
  shapley_scores = np.zeros(n_features)
  mci_scores = np.full(n_features, -np.inf)
  
  for _ in range(num_permutations):
    perm = np.random.permutation(n_features)
    
    S = set()
    for i in perm:
      v_S = scorer.get_v(S)
      
      S_with_i = S.copy()
      S_with_i.add(i)
      v_S_i = scorer.get_v(S_with_i)
      
      marg_contrib = v_S_i - v_S
      
      # Accumulate for Shapley
      shapley_scores[i] += marg_contrib
      
      # Track max marginal contribution for MCI
      if marg_contrib > mci_scores[i]:
        mci_scores[i] = marg_contrib
        
      S = S_with_i
      
  shapley_scores /= num_permutations
  
  return shapley_scores, mci_scores
