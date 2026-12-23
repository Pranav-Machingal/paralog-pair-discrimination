import numpy as np

STANDARD_AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWY'

def get_aac_features(sequence: str) -> np.ndarray:
  """
  Calculates the Amino Acid Composition (AAC) features for a given protein sequence.
  Returns a 20-dimensional numpy array of normalized counts.
  """
  length = len(sequence)
  if length == 0:
    return np.zeros(20)
    
  arr = np.frombuffer(sequence.encode('ascii'), dtype=np.uint8)
  counts = np.bincount(arr, minlength=256)
  
  aac_vector = []
  for aa in STANDARD_AMINO_ACIDS:
    count = counts[ord(aa)]
    aac_vector.append(count / length)
    
  return np.array(aac_vector)

def get_4group_composition(sequence: str) -> np.ndarray:
  """
  Calculates a 4-dimensional feature vector based on side-chain polarity and charge.
  Reference: Nelson, D. L., & Cox, M. M. (2017). Lehninger Principles of Biochemistry.
  """
  aac_vector = get_aac_features(sequence)
  groups = [
    'AVLIPFWM',  # Nonpolar
    'GSTCYNQ',   # Polar
    'KRH',       # Positive
    'DE'         # Negative
  ]
  return np.array([sum(aac_vector[STANDARD_AMINO_ACIDS.index(aa)] for aa in group) for group in groups])

def get_6group_composition(sequence: str) -> np.ndarray:
  """
  Calculates a 6-dimensional feature vector based on chemical structure / functional groups.
  """
  aac_vector = get_aac_features(sequence)
  groups = [
    'GAVLIP',  # Aliphatic
    'FYW',     # Aromatic
    'CM',      # Sulfur-containing
    'STY',     # Hydroxylated
    'DENQ',    # Acidic & Amides
    'KRH'      # Basic
  ]
  return np.array([sum(aac_vector[STANDARD_AMINO_ACIDS.index(aa)] for aa in group) for group in groups])

def get_dayhoff_composition(sequence: str) -> np.ndarray:
  """
  Calculates a 6-dimensional feature vector based on Dayhoff's Physical-Chemical Groups (1978).
  """
  aac_vector = get_aac_features(sequence)
  groups = [
    'C',
    'STPAG',
    'NDEQ',
    'HRK',
    'MILV',
    'FYW'
  ]
  return np.array([sum(aac_vector[STANDARD_AMINO_ACIDS.index(aa)] for aa in group) for group in groups])

def get_conjoint_triad_composition(sequence: str) -> np.ndarray:
  """
  Calculates a 7-dimensional feature vector based on Conjoint Triad / Dipole-Volume groups (Shen et al., 2007).
  """
  aac_vector = get_aac_features(sequence)
  groups = [
    'AGV',
    'ILFP',
    'YMTS',
    'HNQW',
    'RK',
    'DE',
    'C'
  ]
  return np.array([sum(aac_vector[STANDARD_AMINO_ACIDS.index(aa)] for aa in group) for group in groups])

def get_taylor_composition(sequence: str) -> np.ndarray:
  """
  Calculates a 9-dimensional feature vector based on Taylor's Venn Diagram Classification (1986).
  """
  aac_vector = get_aac_features(sequence)
  groups = [
    'VILFYWMACTHK',  # Hydrophobic
    'STYNDQEKRHW',   # Polar
    'PAGCSVND',      # Small
    'AGS',           # Tiny
    'FYWH',          # Aromatic
    'ILV',           # Aliphatic
    'DEKRH',         # Charged
    'KRH',           # Positive
    'DE'             # Negative
  ]
  return np.array([sum(aac_vector[STANDARD_AMINO_ACIDS.index(aa)] for aa in group) for group in groups])

def get_multilabel_property_composition(sequence: str) -> np.ndarray:
  """
  Calculates a 4-dimensional feature vector based on multi-label property encodings (Jiménez et al., 2017).
  """
  aac_vector = get_aac_features(sequence)
  groups = [
    'STYNQWKRH',     # Hydrogen Bond Donor
    'DENQSTYH',      # Hydrogen Bond Acceptor
    'FYWH',          # Pi-Stacking Capable (Aromatic)
    'C'              # Disulfide Bond Capable
  ]
  return np.array([sum(aac_vector[STANDARD_AMINO_ACIDS.index(aa)] for aa in group) for group in groups])
