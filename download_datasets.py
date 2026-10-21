"""
download_datasets.py

This script downloads protein sequence datasets from the UniProt REST API.
It fetches both manually reviewed (SwissProt) and computationally annotated (TrEMBL) entries
for several predefined protein families. The script filters outliers using a 1.96-sigma
(95% confidence interval) sequence length rule, removes exact sequence duplicates, 
and generates an 80/20 train/test split. It also compiles summary statistics into dataset_info.csv.
"""

import os
import requests
import pandas as pd
import io
import urllib.parse
import argparse
import pickle
from itertools import combinations
from sklearn.model_selection import train_test_split
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from lcss_utils import pairwise_lcss_same, to_byte_list, find_split, compile_numba_functions

print("Compiling Numba LCSS functions...")
compile_numba_functions()

# Parse command line arguments
parser = argparse.ArgumentParser(description="Download UniProt protein datasets.")
parser.add_argument('--redo', action='store_true', help='Force redownload of all datasets')
parser.add_argument('--family', type=str, default=None, help='Specific family to process (e.g. lysozyme_c)')
parser.add_argument('--pair', type=str, default=None, help='Specific pair to process (e.g. ldh_a_vs_ldh_b), overrides --family')
parser.add_argument('--workers', type=int, default=None, help='Number of Numba worker threads to use (default: all available)')
args = parser.parse_args()

dataset_dir = 'datasets'
results_dir = 'saved_results'


if args.workers is not None:
  import numba
  numba.set_num_threads(args.workers)

# Configure a robust requests session with retries for handling API throttling or connection drops
session = requests.Session()
# Retry up to 5 times with exponential backoff for specific HTTP errors
retry = Retry(connect=5, read=5, backoff_factor=1.0, status_forcelist=[ 429, 500, 502, 503, 504 ])
adapter = HTTPAdapter(max_retries=retry)
session.mount('http://', adapter)
session.mount('https://', adapter)

# Dictionary of protein families and their corresponding UniProt query strings.
families = {
  'lysozyme_like': {
    'lysozyme_c': '(protein_name:"lysozyme C") AND (fragment:false) NOT (existence:4) NOT (existence:5) AND (ec:3.2.1.17)',
    'alpha_lactalbumin': '((protein_name:"alpha lactalbumin") OR (protein_name:"Lactose synthase B protein")) AND (fragment:false) NOT (existence:4) NOT (existence:5)'
  },
  'protease': {
    'trypsin': '(family:"peptidase S1 family") AND (protein_name:trypsin) AND (fragment:false) AND (ec:3.4.21.4) NOT (existence:5) NOT (existence:4) NOT (annotation_score:1)',
    'chymotrypsin': '(family:"peptidase S1 family") AND (protein_name:chymotrypsin) AND (fragment:false) AND (ec:3.4.21.1) NOT (existence:5) NOT (existence:4) NOT (annotation_score:1)'
  },
  'tubulin': {
    'tubulin_alpha': '(protein_name:"tubulin alpha") AND (family:"tubulin family") AND (fragment:false) NOT (annotation_score:1) NOT (annotation_score:2)',
    'tubulin_beta': '(protein_name:"tubulin beta") AND (family:"tubulin family") AND (fragment:false) NOT (annotation_score:1) NOT (annotation_score:2)'
  },
  'interleukin_1': {
    'interleukin_1_alpha': '(gene:IL1A) AND (family:il-1) AND (fragment:false) NOT (existence:5) NOT (annotation_score:1)',
    'interleukin_1_beta': '(gene:IL1B) AND (family:il-1) AND (fragment:false) NOT (existence:5) NOT (annotation_score:1)'
  },
  'histone': {
    'histone_h2a': '(protein_name:"histone h2a") AND (family:histone) AND (fragment:false) NOT (existence:4) NOT (existence:5) NOT (annotation_score:1) NOT (annotation_score:2)',
    'histone_h2b': '(protein_name:"histone h2b") AND (family:histone) AND (fragment:false) NOT (existence:4) NOT (existence:5) NOT (annotation_score:1) NOT (annotation_score:2)'
  },
  'cytochrome_p450': {
    'cytochrome_p450_cyp3': '(family:"Cytochrome P450") AND ((gene:cyp3) OR (gene:cyp3A*)) AND (fragment:false) NOT (existence:4) NOT (existence:5) NOT (annotation_score:1)',
    'cytochrome_p450_cyp51': '(family:"Cytochrome P450") AND ((gene:cyp51) OR (gene:cyp51A*) OR (gene:cyp51B*) OR (gene:cyp51C*)) AND (fragment:false) NOT (existence:4) NOT (existence:5) NOT (annotation_score:1)'
  },
  'globins': {
    'myoglobin': '(protein_name:"myoglobin") AND (xref:interpro-IPR002335) AND (fragment:false) NOT (existence:5) NOT (existence:4)',
    'hemoglobin_alpha': '(protein_name:"hemoglobin alpha") AND (xref:interpro-IPR002338) AND (fragment:false) NOT (existence:5) NOT (existence:4)',
    'hemoglobin_beta': '(protein_name:"hemoglobin beta") AND (xref:interpro-IPR002337) AND (fragment:false) NOT (existence:5) NOT (existence:4)'
  },
  'gpcrs': {
    'gpcr_rhodopsin_like': '(family:"g-protein coupled receptor 1 family") AND (fragment:false) NOT (existence:5) NOT (existence:4) NOT (annotation_score:1) NOT (annotation_score:2)',
    'gpcr_lipid': '(family:"g-protein coupled receptor 1 family") AND ((protein_name:cannabinoid) OR (protein_name:sphingosine) OR (protein_name:lysophosphatidic) OR (protein_name:prostaglandin) OR (protein_name:leukotriene) OR (protein_name:thromboxane) OR (protein_name:"platelet-activating") OR (protein_name:"free fatty acid") OR (protein_name:oxylipin)) AND (fragment:false) NOT (existence:5) NOT (existence:4) NOT (annotation_score:1) NOT (annotation_score:2)',
    'gpcr_peptide': '(family:"g-protein coupled receptor 1 family") AND ((protein_name:angiotensin) OR (protein_name:bradykinin) OR (protein_name:chemokine) OR (protein_name:endothelin) OR (protein_name:galanin) OR (protein_name:melanocortin) OR (protein_name:neuropeptide) OR (protein_name:opioid) OR (protein_name:somatostatin) OR (protein_name:vasopressin) OR (protein_name:oxytocin) OR (protein_name:orexin) OR (protein_name:tachykinin) OR (protein_name:cholecystokinin)) AND (fragment:false) NOT (existence:5) NOT (existence:4) NOT (annotation_score:1) NOT (annotation_score:2)',
    'gpcr_aminergic': '(family:"g-protein coupled receptor 1 family") AND ((protein_name:dopamine) OR (protein_name:serotonin) OR (protein_name:adrenergic) OR (protein_name:histamine) OR (protein_name:muscarinic) OR (protein_name:"trace amine")) AND (fragment:false) NOT (existence:5) NOT (existence:4) NOT (annotation_score:1) NOT (annotation_score:2)',
    'gpcr_glutamate_like': '(family:"g-protein coupled receptor 3 family") AND (fragment:false) NOT (existence:5) NOT (existence:4) NOT (annotation_score:1) NOT (annotation_score:2)',
    'gpcr_secretin_like': '(family:"g-protein coupled receptor 2 family") AND (fragment:false) NOT (existence:5) NOT (existence:4) NOT (annotation_score:1) NOT (annotation_score:2)'
  },
  'dehydrogenase': {
    'lactate_dehydrogenase': '(protein_name:"lactate dehydrogenase") AND (family:"ldh mdh superfamily") AND (fragment:false) NOT (existence:4) NOT (existence:5) NOT (annotation_score:1) NOT (annotation_score:2)',
    'malate_dehydrogenase': '(protein_name:"malate dehydrogenase") AND (family:"ldh mdh superfamily") AND (fragment:false) NOT (existence:4) NOT (existence:5) NOT (annotation_score:1) NOT (annotation_score:2)'
  },
  'ldh': {
    'ldh_a': '(gene:ldha) AND (family:"ldh mdh superfamily") AND (fragment:false) NOT (existence:4) NOT (existence:5) NOT (annotation_score:1) NOT (gene:ldhb)',
    'ldh_b': '(gene:ldhb) AND (family:"ldh mdh superfamily") AND (fragment:false) NOT (existence:4) NOT (existence:5) NOT (annotation_score:1) NOT (gene:ldha)'
  },
  'g_alpha': {
    'g_alpha_s': '(protein_name:"G(s) subunit alpha") AND (family:"g-alpha family") AND (fragment:false) NOT (existence:4) NOT (existence:5) NOT (annotation_score:1) NOT (annotation_score:2)',
    'g_alpha_i': '(protein_name:"G(i) subunit alpha") AND (family:"g-alpha family") AND (fragment:false) NOT (existence:4) NOT (existence:5) NOT (annotation_score:1) NOT (annotation_score:2)'
  },
  'cdk': {
    'cdk1': '(protein_name:"cyclin-dependent kinase 1") AND (family:"protein kinase superfamily") AND (fragment:false) NOT (existence:4) NOT (existence:5) NOT (annotation_score:1) NOT (annotation_score:2)',
    'cdk2': '(protein_name:"cyclin-dependent kinase 2") AND (family:"protein kinase superfamily") AND (fragment:false) NOT (existence:4) NOT (existence:5) NOT (annotation_score:1) NOT (annotation_score:2)'
  },
  'shsp': {
    'alpha_crystallin': '(protein_name:"alpha-crystallin") AND (family:"small heat shock protein (hsp20) family") AND (fragment:false) NOT (existence:4) NOT (existence:5) NOT (annotation_score:1) NOT (annotation_score:2)',
    'shsp_other': '(family:"small heat shock protein (hsp20) family") NOT (protein_name:"alpha-crystallin") AND (fragment:false) NOT (existence:4) NOT (existence:5) NOT (annotation_score:1) NOT (annotation_score:2)'
  },
  'nsat': {
    'c3_nsat': '(xref:pfam-PF01041) AND (ec:2.6.1.89 OR ec:2.6.1.90 OR ec:2.6.1.98 OR ec:2.6.1.106 OR ec:2.6.1.122 OR gene_exact:wbpE OR gene_exact:desV OR gene_exact:fdtB OR gene_exact:evaB OR gene_exact:megDII OR gene_exact:ravAMT OR gene_exact:qdtB OR gene_exact:wlaRG OR gene_exact:tylB OR gene_exact:eryCI OR gene_exact:oleN2 OR gene_exact:dnrJ OR gene_exact:dnmJ OR gene_exact:kijD2) AND NOT (ec:2.6.1.33 OR ec:2.6.1.34 OR ec:2.6.1.59 OR ec:2.6.1.87 OR ec:2.6.1.92 OR ec:2.6.1.102 OR ec:2.6.1.110 OR ec:2.6.1.50 OR ec:2.6.1.100 OR ec:2.6.1.104 OR ec:2.6.1.109 OR gene_exact:wbdK OR gene_exact:colD OR gene_exact:rfbH OR gene_exact:ascC OR gene_exact:spnQ) AND length:[340 TO 430] AND fragment:false AND active:true',
    'c4_nsat': '(xref:pfam-PF01041) AND (ec:2.6.1.33 OR ec:2.6.1.34 OR ec:2.6.1.59 OR ec:2.6.1.87 OR ec:2.6.1.92 OR ec:2.6.1.102 OR ec:2.6.1.110 OR gene_exact:desI OR gene_exact:spnR OR gene_exact:wecE OR gene_exact:vioA OR gene_exact:legC OR gene_exact:pseC OR gene_exact:pam OR gene_exact:perA OR gene_exact:rfbE OR gene_exact:epsN OR gene_exact:pglC OR gene_exact:weeJ OR gene_exact:pglE OR gene_exact:arnB OR gene_exact:pmrH OR gene_exact:eryCIV OR gene_exact:oleNI OR gene_exact:kijD7) AND NOT (ec:2.6.1.89 OR ec:2.6.1.90 OR ec:2.6.1.98 OR ec:2.6.1.106 OR ec:2.6.1.122 OR ec:2.6.1.50 OR ec:2.6.1.100 OR ec:2.6.1.104 OR ec:2.6.1.109 OR gene_exact:wbdK OR gene_exact:colD OR gene_exact:rfbH OR gene_exact:ascC OR gene_exact:spnQ) AND length:[340 TO 430] AND fragment:false AND active:true'
  }
}

import re

# Base UniProt API URL requesting Accession, Sequence, Organism Name, and Chain as TSV
base_url = 'https://rest.uniprot.org/uniprotkb/stream?fields=accession%2Csequence%2Corganism_name%2Cft_chain&format=tsv&query='

# (extract_mature_sequence has been removed to preserve full precursor sequences uniformly)

# Load existing dataset info if available
old_info_df = None
if os.path.exists(f'{dataset_dir}/dataset_info.csv'):
    old_info_df = pd.read_csv(f'{dataset_dir}/dataset_info.csv')

# List to accumulate summary statistics for each family to write to dataset_info.csv
dataset_info = []

for group, proteins in families.items():
  # Create directory for the paralog pair/group
  os.makedirs(f'{dataset_dir}/{group}', exist_ok=True)
  
  for name, query in proteins.items():
    if args.pair:
      target_families = args.pair.split('_vs_')
    else:
      target_families = [args.family] if args.family else None
      
    if target_families and name not in target_families:
      if old_info_df is not None and name in old_info_df['Family'].values:
        row = old_info_df[old_info_df['Family'] == name].iloc[0].to_dict()
        dataset_info.append(row)
      continue

    train_path = f'{dataset_dir}/{group}/{name}_train.csv'
    test_path = f'{dataset_dir}/{group}/{name}_test.csv'
      
    if not args.redo and os.path.exists(train_path) and os.path.exists(test_path):
      print(f"Skipping {name}, datasets already exist. Use --redo to force redownload.")
      if old_info_df is not None and name in old_info_df['Family'].values:
        row = old_info_df[old_info_df['Family'] == name].iloc[0].to_dict()
        dataset_info.append(row)
      continue

    # 1. Fetch SwissProt (reviewed) dataset
    sp_query = f'({query}) AND (reviewed:true)'
    sp_url = base_url + urllib.parse.quote(sp_query)
    
    print(f"Downloading SwissProt for {name}...")
    try:
      sp_tsv = session.get(sp_url, timeout=30).text
      if not sp_tsv.strip():
        print(f"No SwissProt data for {name}")
        df_sp = pd.DataFrame()
        df_sp['Source'] = pd.Series(dtype='str')
      else:
        df_sp = pd.read_csv(io.StringIO(sp_tsv), sep='\t')
        df_sp['Source'] = 'SwissProt'
    except Exception as e:
      print(f"Failed to download SwissProt for {name}: {e}")
      continue

    # Skip processing if SwissProt is empty because we need it to calculate length bounds
    if len(df_sp) == 0:
      print(f"Skipping {name} due to empty SwissProt dataset")
      continue
      
    # 2. Calculate length statistics from the SwissProt dataset to identify outliers
    df_sp = df_sp.dropna(subset=['Sequence'])
    seq_lengths = df_sp['Sequence'].str.len()
    mean_len = seq_lengths.mean()
    std_len = seq_lengths.std()
    
    # Handle edge case where std dev cannot be calculated (e.g. only 1 sequence)
    if pd.isna(std_len):
      std_len = 0.0
      
    # Define acceptable sequence length bounds using the 3-sigma rule
    lower_bound = mean_len - 3 * std_len
    upper_bound = mean_len + 3 * std_len
    
    # 3. Fetch TrEMBL (unreviewed) dataset
    tr_query = f'({query}) AND (reviewed:false)'
    tr_url = base_url + urllib.parse.quote(tr_query)
    
    print(f"Downloading TrEMBL for {name}...")
    try:
      tr_tsv = session.get(tr_url, timeout=30).text
      if not tr_tsv.strip():
        print(f"No TrEMBL data for {name}")
        df_tr = pd.DataFrame()
        df_tr['Source'] = pd.Series(dtype='str')
      else:
        df_tr = pd.read_csv(io.StringIO(tr_tsv), sep='\t')
        df_tr['Source'] = 'TrEMBL'
    except Exception as e:
      print(f"Failed to download TrEMBL for {name}: {e}")
      df_tr = pd.DataFrame()
      
    # Drop records with missing sequences
    if len(df_tr) > 0:
      df_tr = df_tr.dropna(subset=['Sequence'])
      
    # 4. Combine SwissProt and TrEMBL sequences
    df_all = pd.concat([df_sp, df_tr], ignore_index=True)
    if len(df_all) == 0:
      print(f"No data for {name} after combining")
      continue
      
    # 5. Filter outliers (sequences outside the 3-sigma bounds calculated from SwissProt)
    lengths = df_all['Sequence'].str.len()
    df_filtered = df_all[(lengths >= lower_bound) & (lengths <= upper_bound)]
    
    # 6. Deduplicate to ensure each amino acid sequence string is unique in the dataset
    df_filtered = df_filtered.drop_duplicates(subset=['Sequence'])
    
    if len(df_filtered) == 0:
      print(f"No data for {name} after filtering")
      continue
      
    # Compute within-class LCSS on the full pre-split dataset
    all_seqs = df_filtered['Sequence'].tolist()
    all_ids = df_filtered['Entry'].tolist() if 'Entry' in df_filtered.columns else [f"idx_{i}" for i in range(len(df_filtered))]
    
    os.makedirs(f'{results_dir}/lcss', exist_ok=True)
    lcss_matrix = None
    
    if not args.redo and os.path.exists(f'{results_dir}/lcss/full_within_class.pkl') and os.path.exists(f'{results_dir}/lcss/full_within_class_pairs.pkl'):
      with open(f'{results_dir}/lcss/full_within_class.pkl', 'rb') as f:
        within_class_scores = pickle.load(f)
      with open(f'{results_dir}/lcss/full_within_class_pairs.pkl', 'rb') as f:
        within_class_pairs = pickle.load(f)
        
      if name in within_class_scores and name in within_class_pairs:
        lcss_matrix = within_class_scores[name]
        
      del within_class_scores
      del within_class_pairs
      import gc
      gc.collect()

    if lcss_matrix is not None:
      print(f"Skipping within-class LCSS computation for {name} (already computed)")
    else:
      print(f"Computing within-class LCSS for {name} ({len(all_seqs)} seqs)...")
      lcss_matrix = pairwise_lcss_same(to_byte_list(all_seqs))
      pairs_list = list(combinations(all_ids, 2))
      
      if os.path.exists(f'{results_dir}/lcss/full_within_class.pkl'):
        with open(f'{results_dir}/lcss/full_within_class.pkl', 'rb') as f:
          within_class_scores = pickle.load(f)
      else:
        within_class_scores = {}
      within_class_scores[name] = lcss_matrix
      with open(f'{results_dir}/lcss/full_within_class.pkl', 'wb') as f:
        pickle.dump(within_class_scores, f)
      del within_class_scores
      
      if os.path.exists(f'{results_dir}/lcss/full_within_class_pairs.pkl'):
        with open(f'{results_dir}/lcss/full_within_class_pairs.pkl', 'rb') as f:
          within_class_pairs = pickle.load(f)
      else:
        within_class_pairs = {}
      within_class_pairs[name] = pairs_list
      with open(f'{results_dir}/lcss/full_within_class_pairs.pkl', 'wb') as f:
        pickle.dump(within_class_pairs, f)
      del within_class_pairs
      del pairs_list
      import gc
      gc.collect()
    
    # 7. Filter redundant sequences and random 80:20 split
    N = len(all_seqs)
    cutoff = 0.95
    if N > 1:
      from scipy.sparse import csr_matrix
      from scipy.sparse.csgraph import connected_components
      import numpy as np
      
      row_idx = []
      col_idx = []
      idx = 0
      for i in range(N):
        for j in range(i + 1, N):
          if lcss_matrix[idx] >= cutoff:
            row_idx.append(i)
            col_idx.append(j)
            row_idx.append(j)
            col_idx.append(i)
          idx += 1
          
      for i in range(N):
        row_idx.append(i)
        col_idx.append(i)
        
      data = np.ones(len(row_idx), dtype=bool)
      graph = csr_matrix((data, (row_idx, col_idx)), shape=(N, N))
      n_components, labels = connected_components(csgraph=graph, directed=False)
      
      unique_indices = []
      seen_labels = set()
      for i in range(N):
        lbl = labels[i]
        if lbl not in seen_labels:
          unique_indices.append(i)
          seen_labels.add(lbl)
          
      df_filtered = df_filtered.iloc[unique_indices].reset_index(drop=True)
      
      if len(df_filtered) > 1:
        df_train, df_test = train_test_split(df_filtered, test_size=0.2, random_state=42, shuffle=True)
      else:
        df_train = df_filtered
        df_test = pd.DataFrame(columns=df_filtered.columns)
    else:
      df_train = df_filtered
      df_test = pd.DataFrame(columns=df_filtered.columns)
      
    df_train.to_csv(train_path, index=False)
    df_test.to_csv(test_path, index=False)
    
    final_lengths = df_filtered['Sequence'].str.len()
    sp_final_count = len(df_filtered[df_filtered['Source'] == 'SwissProt']) if 'Source' in df_filtered.columns else 0
    tr_final_count = len(df_filtered[df_filtered['Source'] == 'TrEMBL']) if 'Source' in df_filtered.columns else 0
    
    # Extract organism count from the final filtered sequences
    org_col = next((col for col in df_filtered.columns if 'Organism' in col), None)
    num_organisms = df_filtered[org_col].nunique() if org_col else 0
    
    # 8. Record summary statistics for the final dataset_info file
    dataset_info.append({
      'Family': name,
      'Group': group,
      'SwissProt_Count': sp_final_count,
      'TrEMBL_Count': tr_final_count,
      'Num_Organisms': num_organisms,
      'Train_Count': len(df_train),
      'Test_Count': len(df_test),
      'Mean_Seq_Length': final_lengths.mean(),
      'Std_Seq_Length': final_lengths.std() if not pd.isna(final_lengths.std()) else 0.0,
      'Split_LCSS_Cutoff': round(cutoff, 2)
    })
    
    print(f"Saved {name}: {len(df_train)} train, {len(df_test)} test records")
    
    # Extract and save LCSS for only the filtered sequences
    filtered_lcss_matrix = []
    filtered_pairs_list = []
    if N > 1:
      unique_indices = sorted(unique_indices)
      M = len(unique_indices)
      for i in range(M):
        for j in range(i + 1, M):
          orig_i = unique_indices[i]
          orig_j = unique_indices[j]
          idx = orig_i * N - (orig_i * (orig_i + 1)) // 2 - orig_i - 1 + orig_j
          filtered_lcss_matrix.append(lcss_matrix[idx])
          filtered_pairs_list.append((all_ids[orig_i], all_ids[orig_j]))
          
    if os.path.exists(f'{results_dir}/lcss/within_class.pkl'):
      with open(f'{results_dir}/lcss/within_class.pkl', 'rb') as f:
        final_scores = pickle.load(f)
    else:
      final_scores = {}
    final_scores[name] = filtered_lcss_matrix
    with open(f'{results_dir}/lcss/within_class.pkl', 'wb') as f:
      pickle.dump(final_scores, f)
    del final_scores
    
    if os.path.exists(f'{results_dir}/lcss/within_class_pairs.pkl'):
      with open(f'{results_dir}/lcss/within_class_pairs.pkl', 'rb') as f:
        final_pairs = pickle.load(f)
    else:
      final_pairs = {}
    final_pairs[name] = filtered_pairs_list
    with open(f'{results_dir}/lcss/within_class_pairs.pkl', 'wb') as f:
      pickle.dump(final_pairs, f)
    del final_pairs
    del filtered_lcss_matrix
    del filtered_pairs_list
    
    del lcss_matrix
    if 'graph' in locals():
      del graph
      del row_idx
      del col_idx
      del data
      del n_components
      del labels
    import gc
    gc.collect()

# 9. Save compiled statistics for all processed families to dataset_info.csv
info_df = pd.DataFrame(dataset_info)
info_df.to_csv(f'{dataset_dir}/dataset_info.csv', index=False)
print("Saved dataset_info.csv")
