import numpy as np
from src.features.composition import STANDARD_AMINO_ACIDS

# Precomputed 256-element byte map for ASCII amino acids
_AA_LOOKUP = np.full(256, -1, dtype=np.int32)
for idx, aa in enumerate(STANDARD_AMINO_ACIDS):
  _AA_LOOKUP[ord(aa)] = idx


def get_dpc_features(sequence: str, normalize: bool = True) -> np.ndarray:
  """
  Calculates Di-Peptide Composition (DPC) features (400 dimensions).
  Counts consecutive pairs (s[i], s[i+1]) of standard amino acids.

  Parameters:
    sequence: Protein sequence string
    normalize: If True, normalizes counts by total valid dipeptides to sum to 1.0.

  Returns:
    400-dimensional numpy array of frequencies.
  """
  if not sequence or len(sequence) < 2:
    return np.zeros(400, dtype=np.float64)

  arr = np.frombuffer(sequence.upper().encode('ascii', errors='ignore'), dtype=np.uint8)
  mapped = _AA_LOOKUP[arr]
  m1 = mapped[:-1]
  m2 = mapped[1:]
  valid = (m1 >= 0) & (m2 >= 0)

  if not np.any(valid):
    return np.zeros(400, dtype=np.float64)

  idx = m1[valid] * 20 + m2[valid]
  counts = np.bincount(idx, minlength=400).astype(np.float64)

  if normalize:
    total = counts.sum()
    if total > 0:
      counts /= total

  return counts


def get_tpc_features(sequence: str, normalize: bool = True) -> np.ndarray:
  """
  Calculates Tri-Peptide Composition (TPC) features (8,000 dimensions).
  Counts consecutive triplets (s[i], s[i+1], s[i+2]) of standard amino acids.

  Parameters:
    sequence: Protein sequence string
    normalize: If True, normalizes counts by total valid tripeptides to sum to 1.0.

  Returns:
    8,000-dimensional numpy array of frequencies.
  """
  if not sequence or len(sequence) < 3:
    return np.zeros(8000, dtype=np.float64)

  arr = np.frombuffer(sequence.upper().encode('ascii', errors='ignore'), dtype=np.uint8)
  mapped = _AA_LOOKUP[arr]
  m1 = mapped[:-2]
  m2 = mapped[1:-1]
  m3 = mapped[2:]
  valid = (m1 >= 0) & (m2 >= 0) & (m3 >= 0)

  if not np.any(valid):
    return np.zeros(8000, dtype=np.float64)

  idx = m1[valid] * 400 + m2[valid] * 20 + m3[valid]
  counts = np.bincount(idx, minlength=8000).astype(np.float64)

  if normalize:
    total = counts.sum()
    if total > 0:
      counts /= total

  return counts
