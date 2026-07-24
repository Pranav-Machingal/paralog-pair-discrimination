import numpy as np
import gurobipy as gp
from gurobipy import GRB
from tqdm import tqdm
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

class FeatureScorer:
  def __init__(self, X, y, shared_cache=None):
    """
    Helper class to evaluate the characteristic function v(S) for a subset of features S.
    Uses Gurobi with bound-modification for implicit warm-starting.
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
    
    self.cache = shared_cache if shared_cache is not None else {}
    
    # Initialize Gurobi environment and master model
    self.env = gp.Env(empty=True)
    self.env.setParam('OutputFlag', 0)
    self.env.setParam('Threads', 1)  # Force 1 thread per model to avoid oversubscription
    self.env.start()
    
    self.m = gp.Model("LP", env=self.env)
    
    n, d_total = self.X.shape
    
    # Variables
    self.w = self.m.addMVar(shape=d_total, lb=-GRB.INFINITY, name="w")
    self.b = self.m.addMVar(shape=1, lb=-GRB.INFINITY, name="b")
    self.xi = self.m.addMVar(shape=n, lb=0.0, name="xi")
    
    # Objective
    c = np.zeros(n)
    c[self.P_idx] = 1.0 / (2 * len(self.P_idx))
    c[self.Q_idx] = 1.0 / (2 * len(self.Q_idx))
    self.m.setObjective(c @ self.xi, GRB.MINIMIZE)
    
    # Constraints: y_j (X_j w + b) + xi_j >= 1
    yX = self.y_mapped[:, np.newaxis] * self.X
    self.m.addConstr(yX @ self.w + self.y_mapped * self.b + self.xi >= 1.0)
    
  def _compute_tr_er(self, S_tup):
    """
    Solves the LP for class-balanced hinge loss using the features in S_tup.
    """
    if len(S_tup) == 0:
      return 1.0
      
    d_total = self.X.shape[1]
    
    # Implicit warm-start: constrain unused features to strictly 0.0
    lb = np.zeros(d_total)
    ub = np.zeros(d_total)
    for i in range(d_total):
      if i in S_tup:
        lb[i] = -GRB.INFINITY
        ub[i] = GRB.INFINITY
      else:
        lb[i] = 0.0
        ub[i] = 0.0
        
    self.w.lb = lb
    self.w.ub = ub
    
    self.m.optimize()
    if self.m.status == GRB.OPTIMAL:
      return self.m.ObjVal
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

def compute_feature_scores(X, y, num_permutations=500, random_seed=42, num_workers=10):
  """
  Computes MCI and Shapley value (SVEA) scores for features using parallel Gurobi solvers.
  """
  rng = np.random.default_rng(random_seed)
  n_features = X.shape[1]
  
  # Generate all permutations upfront to ensure precise reproducibility
  perms = [rng.permutation(n_features) for _ in range(num_permutations)]
  
  shapley_scores = np.zeros(n_features)
  mci_scores = np.full(n_features, -np.inf)
  
  shared_cache = {}
  thread_local = threading.local()
  
  def _process_perm(perm):
    if not hasattr(thread_local, "scorer"):
      thread_local.scorer = FeatureScorer(X, y, shared_cache)
    scorer = thread_local.scorer
    
    sh_c = np.zeros(n_features)
    mc_c = np.full(n_features, -np.inf)
    
    S = set()
    for i in perm:
      v_S = scorer.get_v(S)
      
      S_with_i = S.copy()
      S_with_i.add(i)
      v_S_i = scorer.get_v(S_with_i)
      
      marg = v_S_i - v_S
      sh_c[i] = marg
      mc_c[i] = marg
      
      S = S_with_i
      
    return sh_c, mc_c
    
  # Execute concurrently with num_workers
  with ThreadPoolExecutor(max_workers=num_workers) as executor:
    futures = [executor.submit(_process_perm, p) for p in perms]
    
    for fut in tqdm(as_completed(futures), total=num_permutations, desc="Computing SV/MCI", leave=False):
      sh_c, mc_c = fut.result()
      shapley_scores += sh_c
      mci_scores = np.maximum(mci_scores, mc_c)
      
  shapley_scores /= num_permutations
  
  return shapley_scores, mci_scores

def compute_aa_scores(X, y, num_permutations=500, random_seed=42, num_workers=10):
  """
  Computes amino-acid wise MCI and Shapley value (SVEA) scores for 2-OAAC features.
  The underlying features X must have dimension 400.
  """
  rng = np.random.default_rng(random_seed)
  n_aa = 20
  
  if X.shape[1] != 400:
    raise ValueError("X must have 400 dimensions for 2-OAAC features.")
    
  # Generate all permutations upfront
  perms = [rng.permutation(n_aa) for _ in range(num_permutations)]
  
  shapley_scores = np.zeros(n_aa)
  mci_scores = np.full(n_aa, -np.inf)
  
  shared_cache = {}
  thread_local = threading.local()
  
  def _process_perm(perm):
    if not hasattr(thread_local, "scorer"):
      thread_local.scorer = FeatureScorer(X, y, shared_cache)
    scorer = thread_local.scorer
    
    sh_c = np.zeros(n_aa)
    mc_c = np.full(n_aa, -np.inf)
    
    S_aa = set()
    S_features = set()
    
    for aa in perm:
      v_S = scorer.get_v(S_features)
      
      S_aa_new = S_aa.copy()
      S_aa_new.add(aa)
      
      # generate all g(S_aa_new)
      S_features_new = set()
      for i in S_aa_new:
        for j in S_aa_new:
          S_features_new.add(i * 20 + j)
          
      v_S_i = scorer.get_v(S_features_new)
      
      marg = v_S_i - v_S
      sh_c[aa] = marg
      mc_c[aa] = marg
      
      S_aa = S_aa_new
      S_features = S_features_new
      
    return sh_c, mc_c
    
  # Execute concurrently with num_workers
  with ThreadPoolExecutor(max_workers=num_workers) as executor:
    futures = [executor.submit(_process_perm, p) for p in perms]
    
    for fut in tqdm(as_completed(futures), total=num_permutations, desc="Computing SV/MCI", leave=False):
      sh_c, mc_c = fut.result()
      shapley_scores += sh_c
      mci_scores = np.maximum(mci_scores, mc_c)
      
  shapley_scores /= num_permutations
  
  return shapley_scores, mci_scores
