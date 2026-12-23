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
  
  dp = {0: -1}
  parent = {}
  
  for i, size in enumerate(comp_sizes):
    keys = sorted(list(dp.keys()), reverse=True)
    for w in keys:
      if w + size <= N:
        if (w + size) not in dp:
          dp[w + size] = i
          parent[w + size] = w
      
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
    test_comp_indices = []
    curr = best_w
    while curr > 0:
      comp_idx = dp[curr]
      test_comp_indices.append(comp_idx)
      curr = parent[curr]
      
    test_indices = []
    for idx in test_comp_indices:
      test_indices.extend(components[idx])
    return test_indices
  return None

@numba.njit
def _uf_find(parent, x):
  while parent[x] != x:
    parent[x] = parent[parent[x]]
    x = parent[x]
  return x


@numba.njit
def _uf_union_min(parent, a, b):
  ra = _uf_find(parent, a)
  rb = _uf_find(parent, b)
  if ra == rb:
    return
  if ra < rb:
    parent[rb] = ra
  else:
    parent[ra] = rb


@numba.njit
def _compute_hists_and_lengths(seqs):
  N = len(seqs)
  lengths = np.zeros(N, dtype=np.int32)
  hists = np.zeros((N, 27), dtype=np.int32)
  for i in range(N):
    s = seqs[i]
    L = len(s)
    lengths[i] = L
    for k in range(L):
      c = s[k]
      if 65 <= c <= 90:
        hists[i, c - 65] += 1
      else:
        hists[i, 26] += 1
  return lengths, hists


@numba.njit
def _find_redundant_components_sorted(seqs, order, lengths, hists, cutoff):
  N = len(seqs)
  parent = np.arange(N, dtype=np.int32)
  for u in range(N):
    orig_u = order[u]
    lu = lengths[orig_u]
    if lu == 0:
      continue
    s_u = seqs[orig_u]
    for v in range(u + 1, N):
      orig_v = order[v]
      lv = lengths[orig_v]
      if lu < (cutoff - 1e-6) * lv:
        break
      if _uf_find(parent, orig_u) == _uf_find(parent, orig_v):
        continue
      overlap = 0
      for b in range(27):
        hu = hists[orig_u, b]
        hv = hists[orig_v, b]
        overlap += hu if hu < hv else hv
      if overlap < (cutoff - 1e-6) * lv:
        continue
      lcs = compute_lcs(s_u, seqs[orig_v])
      score = np.float32(lcs) / np.float32(lv)
      if score >= cutoff:
        _uf_union_min(parent, orig_u, orig_v)
  for i in range(N):
    _uf_find(parent, i)
  return parent


def find_redundant_components_95(seqs, cutoff=0.95):
  """
  Compute exact connected components under LCSS >= cutoff without O(N^2) DP cost,
  using length-sorted window termination, union-find skipping, and 27-AA histogram bounds.
  Returns the sorted list of kept canonical (lowest-index) indices per component.
  """
  N = len(seqs)
  if N <= 1:
    return list(range(N))
  byte_seqs = to_byte_list(seqs)
  lengths, hists = _compute_hists_and_lengths(byte_seqs)
  order = np.argsort(lengths, kind='mergesort').astype(np.int32)
  parent = _find_redundant_components_sorted(byte_seqs, order, lengths, hists, cutoff)
  return [i for i in range(N) if parent[i] == i]


@numba.njit(parallel=True)
def get_max_within_group(scores_1d, N, is_target_group):
  max_scores = np.full(N, -1.0, dtype=np.float32)
  for i in prange(N):
    if not is_target_group[i]:
      continue
    curr_max = -1.0
    for j in range(N):
      if i == j or not is_target_group[j]:
        continue
      if i < j:
        idx = i * N - (i * (i + 1)) // 2 + (j - i - 1)
      else:
        idx = j * N - (j * (j + 1)) // 2 + (i - j - 1)
      s = scores_1d[idx]
      if s > curr_max:
        curr_max = s
    max_scores[i] = curr_max
  return max_scores
