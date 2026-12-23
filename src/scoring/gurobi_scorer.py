import numpy as np
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

HAS_GUROBI = False
try:
  import gurobipy as gp
  from gurobipy import GRB
  HAS_GUROBI = True
except ImportError:
  pass

class GurobiFeatureScorer:
  def __init__(self, X, y, alpha=0.5, shared_cache=None):
    if not HAS_GUROBI:
      raise ImportError("gurobipy is not installed or available.")
      
    self.X = np.array(X)
    self.y = np.array(y)
    self.alpha = float(alpha)
    
    y_unique = np.unique(self.y)
    assert len(y_unique) == 2, "Labels must be binary"
    
    self.y_mapped = np.ones(self.X.shape[0])
    self.y_mapped[self.y == y_unique[0]] = 1
    self.y_mapped[self.y == y_unique[1]] = -1
    
    self.P_idx = np.where(self.y_mapped == 1)[0]
    self.Q_idx = np.where(self.y_mapped == -1)[0]
    
    self.cache = shared_cache if shared_cache is not None else {}
    
    self.env = gp.Env(empty=True)
    self.env.setParam('OutputFlag', 0)
    self.env.setParam('Threads', 1)
    self.env.start()
    
    self.m = gp.Model("LP", env=self.env)
    n, d_total = self.X.shape
    
    self.w = self.m.addMVar(shape=d_total, lb=-GRB.INFINITY, name="w")
    self.b = self.m.addMVar(shape=1, lb=-GRB.INFINITY, name="b")
    self.xi = self.m.addMVar(shape=n, lb=0.0, name="xi")
    
    c = np.zeros(n)
    c[self.P_idx] = self.alpha / len(self.P_idx)
    c[self.Q_idx] = (1.0 - self.alpha) / len(self.Q_idx)
    self.m.setObjective(c @ self.xi, GRB.MINIMIZE)
    
    yX = self.y_mapped[:, np.newaxis] * self.X
    self.m.addConstr(yX @ self.w + self.y_mapped * self.b + self.xi >= 1.0)
    
  def _compute_tr_er(self, S_tup):
    if len(S_tup) == 0:
      return 1.0
      
    d_total = self.X.shape[1]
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

def compute_feature_scores_gurobi(X, y, num_permutations=500, alpha=0.5, random_seed=42, num_workers=10, return_argmax=True):
  rng = np.random.default_rng(random_seed)
  n_features = X.shape[1]
  perms = [rng.permutation(n_features) for _ in range(num_permutations)]
  
  shapley_scores = np.zeros(n_features)
  mci_scores = np.full(n_features, -np.inf)
  mci_argmax = [()] * n_features
  
  shared_cache = {}
  thread_local = threading.local()
  
  def _process_perm(perm):
    if not hasattr(thread_local, "scorer"):
      thread_local.scorer = GurobiFeatureScorer(X, y, alpha=alpha, shared_cache=shared_cache)
    scorer = thread_local.scorer
    
    sh_c = np.zeros(n_features)
    mc_c = np.full(n_features, -np.inf)
    arg_c = [()] * n_features
    
    S = set()
    for i in perm:
      v_S = scorer.get_v(S)
      S_with_i = S.copy()
      S_with_i.add(i)
      v_S_i = scorer.get_v(S_with_i)
      
      marg = v_S_i - v_S
      sh_c[i] = marg
      mc_c[i] = marg
      arg_c[i] = tuple(sorted(S))
      S = S_with_i
      
    return sh_c, mc_c, arg_c

  with ThreadPoolExecutor(max_workers=num_workers) as executor:
    futures = [executor.submit(_process_perm, p) for p in perms]
    for fut in tqdm(as_completed(futures), total=num_permutations, desc="Computing SV/MCI (Gurobi)", leave=False):
      sh_c, mc_c, arg_c = fut.result()
      shapley_scores += sh_c
      for i in range(n_features):
        if mc_c[i] > mci_scores[i]:
          mci_scores[i] = mc_c[i]
          mci_argmax[i] = arg_c[i]
      
  shapley_scores /= num_permutations
  if return_argmax:
    return shapley_scores, mci_scores, mci_argmax
  return shapley_scores, mci_scores

def compute_aa_scores_gurobi(X, y, num_permutations=500, alpha=0.5, random_seed=42, num_workers=10, return_argmax=True):
  rng = np.random.default_rng(random_seed)
  n_aa = 20
  
  if X.shape[1] not in (400, 8000):
    raise ValueError("X must have 400 (dipeptide) or 8000 (tripeptide) dimensions for AA-wise scoring.")
  is_tripeptide = (X.shape[1] == 8000)
    
  perms = [rng.permutation(n_aa) for _ in range(num_permutations)]
  
  shapley_scores = np.zeros(n_aa)
  mci_scores = np.full(n_aa, -np.inf)
  mci_argmax = [()] * n_aa
  
  shared_cache = {}
  thread_local = threading.local()
  
  def _process_perm(perm):
    if not hasattr(thread_local, "scorer"):
      thread_local.scorer = GurobiFeatureScorer(X, y, alpha=alpha, shared_cache=shared_cache)
    scorer = thread_local.scorer
    
    sh_c = np.zeros(n_aa)
    mc_c = np.full(n_aa, -np.inf)
    arg_c = [()] * n_aa
    
    S_aa = set()
    S_features = set()
    
    for aa in perm:
      v_S = scorer.get_v(S_features)
      S_aa_new = S_aa.copy()
      S_aa_new.add(aa)
      
      S_features_new = set()
      if is_tripeptide:
        for i in S_aa_new:
          for j in S_aa_new:
            for l in S_aa_new:
              S_features_new.add(i * 400 + j * 20 + l)
      else:
        for i in S_aa_new:
          for j in S_aa_new:
            S_features_new.add(i * 20 + j)
          
      v_S_i = scorer.get_v(S_features_new)
      marg = v_S_i - v_S
      sh_c[aa] = marg
      mc_c[aa] = marg
      arg_c[aa] = tuple(sorted(S_aa))
      
      S_aa = S_aa_new
      S_features = S_features_new
      
    return sh_c, mc_c, arg_c

  with ThreadPoolExecutor(max_workers=num_workers) as executor:
    futures = [executor.submit(_process_perm, p) for p in perms]
    for fut in tqdm(as_completed(futures), total=num_permutations, desc="Computing AA SV/MCI (Gurobi)", leave=False):
      sh_c, mc_c, arg_c = fut.result()
      shapley_scores += sh_c
      for aa in range(n_aa):
        if mc_c[aa] > mci_scores[aa]:
          mci_scores[aa] = mc_c[aa]
          mci_argmax[aa] = arg_c[aa]
      
  shapley_scores /= num_permutations
  if return_argmax:
    return shapley_scores, mci_scores, mci_argmax
  return shapley_scores, mci_scores
