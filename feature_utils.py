import numpy as np

STANDARD_AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWY'

def get_aac_features(sequence: str) -> np.ndarray:
  """
  Calculates the Amino Acid Composition (AAC) features for a given protein sequence.
  
  The AAC feature is a 20-dimensional vector containing the normalized count
  of each of the 20 standard amino acids in the protein sequence.
  
  Args:
    sequence: A string representing the protein sequence.
    
  Returns:
    A 20-dimensional numpy array of AAC features.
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
  Reference: Nelson, D. L., & Cox, M. M. (2017). "Lehninger Principles of Biochemistry."
  
  Groups:
    - Nonpolar / Hydrophobic
    - Polar, Uncharged
    - Positively Charged / Basic
    - Negatively Charged / Acidic
  """
  aac_vector = get_aac_features(sequence)
  
  groups = [
    'AVLIPFWM',  # Nonpolar
    'GSTCYNQ',   # Polar
    'KRH',       # Positive
    'DE'         # Negative
  ]
  
  vector = []
  for group in groups:
    group_sum = sum(aac_vector[STANDARD_AMINO_ACIDS.index(aa)] for aa in group)
    vector.append(group_sum)
    
  return np.array(vector)

def get_6group_composition(sequence: str) -> np.ndarray:
  """
  Calculates a 6-dimensional feature vector based on chemical structure / functional groups.
  Reference: Bioinformatics functional group classification derived from standard biochemical properties.
  
  Groups:
    - Aliphatic
    - Aromatic
    - Sulfur-containing
    - Hydroxylated (Alcohol)
    - Acidic & Amides
    - Basic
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
  
  vector = []
  for group in groups:
    group_sum = sum(aac_vector[STANDARD_AMINO_ACIDS.index(aa)] for aa in group)
    vector.append(group_sum)
    
  return np.array(vector)

def get_dayhoff_composition(sequence: str) -> np.ndarray:
  """
  Calculates a 6-dimensional feature vector based on Dayhoff's Physical-Chemical Groups.
  Reference: Dayhoff M.O., Schwartz R.M., Orcutt B.C. (1978) 
  "A model of evolutionary change in proteins."
  
  Groups:
    - Sulfhydryl: C
    - Small: S, T, P, A, G
    - Acidic & Amide: N, D, E, Q
    - Basic: H, R, K
    - Aliphatic: M, I, L, V
    - Aromatic: F, Y, W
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
  
  vector = []
  for group in groups:
    group_sum = sum(aac_vector[STANDARD_AMINO_ACIDS.index(aa)] for aa in group)
    vector.append(group_sum)
    
  return np.array(vector)

def get_conjoint_triad_composition(sequence: str) -> np.ndarray:
  """
  Calculates a 7-dimensional feature vector based on the Conjoint Triad / Dipole-Volume groups.
  Reference: Shen et al. (2007) "Predicting protein-protein interactions based only on sequences information." PNAS.
  
  Groups:
    - Group 1: A, G, V
    - Group 2: I, L, F, P
    - Group 3: Y, M, T, S
    - Group 4: H, N, Q, W
    - Group 5: R, K
    - Group 6: D, E
    - Group 7: C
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
  
  vector = []
  for group in groups:
    group_sum = sum(aac_vector[STANDARD_AMINO_ACIDS.index(aa)] for aa in group)
    vector.append(group_sum)
    
  return np.array(vector)

def get_taylor_composition(sequence: str) -> np.ndarray:
  """
  Calculates a 9-dimensional feature vector based on Taylor's Venn Diagram Classification (1986).
  These sets are highly overlapping.
  
  Groups:
    - Hydrophobic
    - Polar
    - Small
    - Tiny
    - Aromatic
    - Aliphatic
    - Charged
    - Positive
    - Negative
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
  
  vector = []
  for group in groups:
    group_sum = sum(aac_vector[STANDARD_AMINO_ACIDS.index(aa)] for aa in group)
    vector.append(group_sum)
    
  return np.array(vector)

def get_multilabel_property_composition(sequence: str) -> np.ndarray:
  """
  Calculates a 4-dimensional feature vector based on multi-label property encodings
  often used in machine learning (predicting interactions).
  Reference: Jiménez, J., et al. (2017). "DeepSite: protein-binding site predictor using 3D-convolutional neural networks." Bioinformatics.
  
  Groups:
    - Hydrogen Bond Donor
    - Hydrogen Bond Acceptor
    - Pi-Stacking Capable (Aromatic)
    - Disulfide Bond Capable
  """
  aac_vector = get_aac_features(sequence)
  
  groups = [
    'STYNQWKRH',     # Hydrogen Bond Donor
    'DENQSTYH',      # Hydrogen Bond Acceptor
    'FYWH',          # Pi-Stacking Capable (Aromatic)
    'C'              # Disulfide Bond Capable
  ]
  
  vector = []
  for group in groups:
    group_sum = sum(aac_vector[STANDARD_AMINO_ACIDS.index(aa)] for aa in group)
    vector.append(group_sum)
    
  return np.array(vector)

def get_oaac_features(sequence: str, k: int = 2, flatten: bool = True, normalize: bool = True) -> np.ndarray:
  """
  Computes the k-ordered amino acid composition (k-OAAC).
  For k=1 computes the standard AAC features.
  
  Parameters:
    sequence: Protein sequence string
    k: Order of the composition (default 2 for 2-OAAC)
    flatten: If True, returns a 1D vector (length 20^k). If False, returns a k-dimensional array (20, 20, ...).
    normalize: If True, divides the counts by the total number of k-combinations.
  """
  AA_vals = {aa: idx for idx, aa in enumerate(STANDARD_AMINO_ACIDS)}
  
  feat_list = [np.zeros((len(STANDARD_AMINO_ACIDS),)*(i+1)) for i in range(k)]
  
  for AA in sequence:
    if AA in AA_vals:
      idx = AA_vals[AA]
      # Update higher order compositions first using the ... (Ellipsis) slice
      for i in range(k-1, 0, -1):
        feat_list[i][..., idx] += feat_list[i-1]
      # Update 1-OAAC (AAC)
      feat_list[0][idx] += 1
      
  res = feat_list[-1]
  
  if normalize:
    total = res.sum()
    if total > 0:
      res = res / total
      
  if flatten:
    return res.flatten()
  return res
