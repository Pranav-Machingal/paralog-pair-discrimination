import os
from itertools import combinations

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, 'datasets')
RESULTS_DIR = os.path.join(BASE_DIR, 'saved_results')
MODELS_DIR = os.path.join(BASE_DIR, 'saved_classifiers')
MODELS_TOPK_DIR = os.path.join(BASE_DIR, 'saved_classifiers_topk')
MODELS_TOPK_SWISSPROT_DIR = os.path.join(BASE_DIR, 'saved_classifiers_topk_swissprot')
MODELS_SWISSPROT_DIR = os.path.join(BASE_DIR, 'saved_classifiers_swissprot')
MODELS_HMM_SWISSPROT_DIR = os.path.join(BASE_DIR, 'saved_classifiers_hmm_swissprot')
MODELS_SWISSPROT_SPECIES_DIR = MODELS_SWISSPROT_DIR
MODELS_HMM_SWISSPROT_SPECIES_DIR = MODELS_HMM_SWISSPROT_DIR
SWISSPROT_SPLITS_DIR = os.path.join(DATASET_DIR, 'swissprot_splits')
SWISSPROT_SPECIES_SPLITS_DIR = SWISSPROT_SPLITS_DIR
HMM_TEMP_DIR = os.path.join(BASE_DIR, 'hmm_temp')

GROUPS = {
  'lysozyme_like': ['lysozyme_c', 'alpha_lactalbumin'],
  'protease': ['trypsin', 'chymotrypsin'],
  'tubulin': ['tubulin_alpha', 'tubulin_beta'],
  'interleukin_1': ['interleukin_1_alpha', 'interleukin_1_beta'],
  'histone': ['histone_h2a', 'histone_h2b'],
  'cytochrome_p450': ['cytochrome_p450_cyp3', 'cytochrome_p450_cyp51'],
  'globins': ['myoglobin', 'hemoglobin_alpha', 'hemoglobin_beta'],
  'dehydrogenase': ['lactate_dehydrogenase', 'malate_dehydrogenase'],
  'ldh': ['ldh_a', 'ldh_b'],
  'g_alpha': ['g_alpha_s', 'g_alpha_i'],
  'cdk': ['cdk1', 'cdk2'],
  'shsp': ['alpha_crystallin', 'shsp_other'],
  'nsat': ['c3_nsat', 'c4_nsat'],
  'sdr': ['gale', 'rmlb'],
  'nucleotidyl_cyclase': ['adenylate_cyclase', 'guanylate_cyclase'],
  'gh13': ['alpha_amylase', 'alpha_glucosidase']
}

GPCR_SUPER = ['gpcr_rhodopsin_like', 'gpcr_glutamate_like', 'gpcr_secretin_like']
GPCR_SUB = ['gpcr_lipid', 'gpcr_peptide', 'gpcr_aminergic']

def get_all_pairs():
  """
  Returns list of tuples: (group_name, fam1, fam2)
  for all 21 paralog pairs across standard and GPCR groups.
  """
  pairs = []
  for group_name, families in GROUPS.items():
    for p in combinations(families, 2):
      pairs.append((group_name, p[0], p[1]))
  for p in combinations(GPCR_SUPER, 2):
    pairs.append(('gpcrs', p[0], p[1]))
  for p in combinations(GPCR_SUB, 2):
    pairs.append(('gpcrs', p[0], p[1]))
  return pairs

def get_pair_map():
  """
  Returns mapping from pair_name (fam1_vs_fam2) to (group_name, fam1, fam2).
  """
  all_pairs = get_all_pairs()
  return {f"{p[1]}_vs_{p[2]}": p for p in all_pairs}
