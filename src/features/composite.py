import numpy as np
from src.features.peptide import get_dpc_features
from src.features.oaac import get_oaac_features


def get_dpc_2oaac_features(sequence: str, normalize: bool = True) -> np.ndarray:
  """
  Calculates concatenated DPC + 2-OAAC features (800 dimensions).
  - Dimensions 0..399: Di-peptide composition (contiguous 2-mers)
  - Dimensions 400..799: 2-Ordered amino acid composition (gap-spanning 2-mers)

  Parameters:
    sequence: Protein sequence string
    normalize: If True, each block is normalized so its valid frequencies sum to 1.0.

  Returns:
    800-dimensional numpy array combining local and global 2-mer representations.
  """
  dpc = get_dpc_features(sequence, normalize=normalize)
  oaac2 = get_oaac_features(sequence, k=2, flatten=True, normalize=normalize)
  return np.concatenate([dpc, oaac2])
