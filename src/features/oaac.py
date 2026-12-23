import numpy as np
from src.features.composition import STANDARD_AMINO_ACIDS

def get_oaac_features(sequence: str, k: int = 2, flatten: bool = True, normalize: bool = True) -> np.ndarray:
  """
  Computes the k-ordered amino acid composition (k-OAAC).
  For k=1 computes the standard AAC features (20d).
  For k=2 computes 2-OAAC dipeptides (400d).
  For k=3 computes 3-OAAC tripeptides (8,000d).
  
  Parameters:
    sequence: Protein sequence string
    k: Order of the composition (default 2 for 2-OAAC)
    flatten: If True, returns a 1D vector (length 20^k).
    normalize: If True, divides the counts by the total number of k-combinations.
  """
  AA_vals = {aa: idx for idx, aa in enumerate(STANDARD_AMINO_ACIDS)}
  
  feat_list = [np.zeros((len(STANDARD_AMINO_ACIDS),)*(i+1)) for i in range(k)]
  
  for AA in sequence:
    if AA in AA_vals:
      idx = AA_vals[AA]
      for i in range(k-1, 0, -1):
        feat_list[i][..., idx] += feat_list[i-1]
      feat_list[0][idx] += 1
      
  res = feat_list[-1]
  
  if normalize:
    total = res.sum()
    if total > 0:
      res = res / total
      
  if flatten:
    return res.flatten()
  return res
