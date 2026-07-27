import numpy as np
import numba
from numba import prange

@numba.njit
def compute_lcs(s1, s2):
  m = len(s1)
  n = len(s2)
  prev = np.zeros(n + 1, dtype=np.int32)
  curr = np.zeros(n + 1, dtype=np.int32)
  for i in range(1, m + 1):
    for j in range(1, n + 1):
      if s1[i - 1] == s2[j - 1]:
        curr[j] = prev[j - 1] + 1
      else:
        curr[j] = max(prev[j], curr[j - 1])
    prev[:] = curr[:]
  return curr[n]

@numba.njit(parallel=True)
def pairwise_lcss_same(seqs):
  N = len(seqs)
  total = (N * (N - 1)) // 2
  res = np.zeros(total, dtype=np.float32)
  for i in prange(N):
    s1 = seqs[i]
    len1 = len(s1)
    idx_start = i * N - (i * (i + 1)) // 2
    for j in range(i + 1, N):
      s2 = seqs[j]
      len2 = len(s2)
      lcs = compute_lcs(s1, s2)
      res[idx_start + (j - i - 1)] = lcs / max(len1, len2)
  return res

@numba.njit(parallel=True)
def pairwise_lcss_diff(seqs1, seqs2):
  N1 = len(seqs1)
  N2 = len(seqs2)
  res = np.zeros(N1 * N2, dtype=np.float32)
  for i in prange(N1):
    s1 = seqs1[i]
    len1 = len(s1)
    for j in range(N2):
      s2 = seqs2[j]
      len2 = len(s2)
      lcs = compute_lcs(s1, s2)
      res[i * N2 + j] = lcs / max(len1, len2)
  return res

def to_byte_list(seqs):
  lst = numba.typed.List()
  for s in seqs:
    lst.append(np.frombuffer(s.encode('ascii'), dtype=np.uint8))
  return lst

def compile_numba_functions():
  dummy = to_byte_list(["A", "B"])
  pairwise_lcss_same(dummy)
  pairwise_lcss_diff(dummy, dummy)

def find_split(lcss_matrix, N, cutoff):
  adj = {i: [] for i in range(N)}
  idx = 0
  for i in range(N):
    for j in range(i + 1, N):
      if lcss_matrix[idx] > cutoff:
        adj[i].append(j)
        adj[j].append(i)
      idx += 1
          
  visited = set()
  components = []
  for i in range(N):
    if i not in visited:
      comp = []
      queue = [i]
      visited.add(i)
      while queue:
        curr = queue.pop(0)
        comp.append(curr)
        for neighbor in adj[curr]:
          if neighbor not in visited:
            visited.add(neighbor)
            queue.append(neighbor)
      components.append(comp)
          
  comp_sizes = [len(c) for c in components]
  target = int(0.2 * N)
  if target == 0 and N > 1:
      target = 1
  
  dp = {0: []}
  for i, size in enumerate(comp_sizes):
    new_dp = {}
    for w in dp:
      if w + size <= N:
        if w + size not in dp:
          new_dp[w + size] = dp[w] + [i]
    dp.update(new_dp)
      
  best_w = -1
  min_diff = float('inf')
  for w in dp:
    if w == 0 or w == N:
      continue
    diff = abs(w - target)
    if diff < min_diff:
      min_diff = diff
      best_w = w
          
  if best_w != -1 and abs(best_w - target) <= max(1, 0.05 * N):
    test_comp_indices = dp[best_w]
    test_indices = []
    for idx in test_comp_indices:
      test_indices.extend(components[idx])
    return test_indices
  return None
