from src.features.composition import (
  STANDARD_AMINO_ACIDS,
  get_aac_features,
  get_4group_composition,
  get_6group_composition,
  get_dayhoff_composition,
  get_conjoint_triad_composition,
  get_taylor_composition,
  get_multilabel_property_composition
)
from src.features.oaac import get_oaac_features
from src.features.peptide import get_dpc_features, get_tpc_features
from src.features.composite import get_dpc_2oaac_features

FEATURE_FUNCS = {
  'aac': get_aac_features,
  '4group': get_4group_composition,
  '6group': get_6group_composition,
  'dayhoff': get_dayhoff_composition,
  'conjoint_triad': get_conjoint_triad_composition,
  'taylor': get_taylor_composition,
  'multilabel': get_multilabel_property_composition,
  '2oaac': lambda seq: get_oaac_features(seq, k=2),
  '3oaac': lambda seq: get_oaac_features(seq, k=3),
  'dpc': get_dpc_features,
  'tpc': get_tpc_features,
  'dpc_2oaac': get_dpc_2oaac_features
}
