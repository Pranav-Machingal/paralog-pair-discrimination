import os
import requests
import pandas as pd
import io
import urllib.parse
from sklearn.model_selection import train_test_split

families = {
  'lysozyme_like': {
    'lysozyme_c': '(protein_name:"lysozyme C") AND (fragment:false) NOT (existence:4) NOT (existence:5) AND (ec:3.2.1.17)',
    'alpha_lactalbumin': '(protein_name:"alpha lactalbumin") AND (protein_name:"Lactose synthase B protein") AND (fragment:false) NOT (existence:4) NOT (existence:5)'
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
    'interleukin_1_alpha': '(protein_name:"interleukin-1 alpha") AND (family:il-1) AND (fragment:false) NOT (existence:4) NOT (existence:5) NOT (annotation_score:1)',
    'interleukin_1_beta': '(protein_name:"interleukin-1 beta") AND (family:il-1) AND (fragment:false) NOT (existence:4) NOT (existence:5) NOT (annotation_score:1)'
  },
  'histone': {
    'histone_h2a': '(protein_name:"histone h2a") AND (family:histone) AND (fragment:false) NOT (existence:4) NOT (existence:5)',
    'histone_h2b': '(protein_name:"histone h2b") AND (family:histone) AND (fragment:false) NOT (existence:4) NOT (existence:5)'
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
    'gpcr_rhodopsin_like': '(family:"g-protein coupled receptor 1 family") AND (fragment:false) NOT (existence:5) NOT (existence:4)',
    'gpcr_lipid': '(family:"g-protein coupled receptor 1 family") AND ((protein_name:cannabinoid) OR (protein_name:sphingosine) OR (protein_name:lysophosphatidic) OR (protein_name:prostaglandin) OR (protein_name:leukotriene) OR (protein_name:thromboxane) OR (protein_name:"platelet-activating") OR (protein_name:"free fatty acid") OR (protein_name:oxylipin)) AND (fragment:false) NOT (existence:5) NOT (existence:4)',
    'gpcr_peptide': '(family:"g-protein coupled receptor 1 family") AND ((protein_name:angiotensin) OR (protein_name:bradykinin) OR (protein_name:chemokine) OR (protein_name:endothelin) OR (protein_name:galanin) OR (protein_name:melanocortin) OR (protein_name:neuropeptide) OR (protein_name:opioid) OR (protein_name:somatostatin) OR (protein_name:vasopressin) OR (protein_name:oxytocin) OR (protein_name:orexin) OR (protein_name:tachykinin) OR (protein_name:cholecystokinin)) AND (fragment:false) NOT (existence:5) NOT (existence:4)',
    'gpcr_aminergic': '(family:"g-protein coupled receptor 1 family") AND ((protein_name:dopamine) OR (protein_name:serotonin) OR (protein_name:adrenergic) OR (protein_name:histamine) OR (protein_name:muscarinic) OR (protein_name:"trace amine")) AND (fragment:false) NOT (existence:5) NOT (existence:4)',
    'gpcr_glutamate_like': '(family:"g-protein coupled receptor 3 family") AND (fragment:false) NOT (existence:5) NOT (existence:4)',
    'gpcr_secretin_like': '(family:"g-protein coupled receptor 2 family") AND (fragment:false) NOT (existence:5) NOT (existence:4)'
  }
}

base_url = 'https://rest.uniprot.org/uniprotkb/stream?fields=accession%2Csequence%2Corganism_name&format=tsv&query='

dataset_info = []

for group, proteins in families.items():
  os.makedirs(f'datasets/{group}', exist_ok=True)
  for name, query in proteins.items():
    train_path = f'datasets/{group}/{name}_train.csv'
    test_path = f'datasets/{group}/{name}_test.csv'
      
    sp_query = f'({query}) AND (reviewed:true)'
    sp_url = base_url + urllib.parse.quote(sp_query)
    
    print(f"Downloading SwissProt for {name}...")
    try:
      sp_tsv = requests.get(sp_url).text
      if not sp_tsv.strip():
        print(f"No SwissProt data for {name}")
        df_sp = pd.DataFrame()
      else:
        df_sp = pd.read_csv(io.StringIO(sp_tsv), sep='\t')
    except Exception as e:
      print(f"Failed to download SwissProt for {name}: {e}")
      continue

    if len(df_sp) == 0:
      print(f"Skipping {name} due to empty SwissProt dataset")
      continue
      
    df_sp = df_sp.dropna(subset=['Sequence'])
    seq_lengths = df_sp['Sequence'].str.len()
    mean_len = seq_lengths.mean()
    std_len = seq_lengths.std()
    
    if pd.isna(std_len):
      std_len = 0.0
      
    lower_bound = mean_len - 3 * std_len
    upper_bound = mean_len + 3 * std_len
    
    tr_query = f'({query}) AND (reviewed:false)'
    tr_url = base_url + urllib.parse.quote(tr_query)
    
    print(f"Downloading TrEMBL for {name}...")
    try:
      tr_tsv = requests.get(tr_url).text
      if not tr_tsv.strip():
        print(f"No TrEMBL data for {name}")
        df_tr = pd.DataFrame()
      else:
        df_tr = pd.read_csv(io.StringIO(tr_tsv), sep='\t')
    except Exception as e:
      print(f"Failed to download TrEMBL for {name}: {e}")
      df_tr = pd.DataFrame()
      
    if len(df_tr) > 0:
      df_tr = df_tr.dropna(subset=['Sequence'])
      
    df_all = pd.concat([df_sp, df_tr], ignore_index=True)
    if len(df_all) == 0:
      print(f"No data for {name} after combining")
      continue
      
    lengths = df_all['Sequence'].str.len()
    df_filtered = df_all[(lengths >= lower_bound) & (lengths <= upper_bound)]
    df_filtered = df_filtered.drop_duplicates(subset=['Sequence'])
    
    if len(df_filtered) == 0:
      print(f"No data for {name} after filtering")
      continue
      
    if len(df_filtered) > 1:
      df_train, df_test = train_test_split(df_filtered, test_size=0.2, random_state=42, shuffle=True)
    else:
      df_train = df_filtered
      df_test = pd.DataFrame(columns=df_filtered.columns)
      
    df_train.to_csv(train_path, index=False)
    df_test.to_csv(test_path, index=False)
    
    org_col = next((col for col in df_filtered.columns if 'Organism' in col), None)
    num_organisms = df_filtered[org_col].nunique() if org_col else 0
    
    dataset_info.append({
      'Family': name,
      'Group': group,
      'SwissProt_Count': len(df_sp),
      'TrEMBL_Count': len(df_tr),
      'Num_Organisms': num_organisms,
      'Train_Count': len(df_train),
      'Test_Count': len(df_test),
      'Mean_Seq_Length': lengths.mean(),
      'Std_Seq_Length': lengths.std() if not pd.isna(lengths.std()) else 0.0
    })
    
    print(f"Saved {name}: {len(df_train)} train, {len(df_test)} test records")

info_df = pd.DataFrame(dataset_info)
info_df.to_csv('datasets/dataset_info.csv', index=False)
print("Saved dataset_info.csv")
