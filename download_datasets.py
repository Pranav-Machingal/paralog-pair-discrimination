import os
import requests
import pandas as pd
import io
import urllib.parse

families = {
  'lysozyme_like': {
    'lysozyme_c': '(protein_name:"lysozyme C") AND (fragment:false) NOT (existence:4) NOT (existence:5) AND (length:[* TO 200]) AND (ec:3.2.1.17) AND (xref:cazy-GH22)',
    'alpha_lactalbumin': '(protein_name:"alpha lactalbumin") AND (fragment:false) NOT (existence:4) NOT (existence:5) AND (length:[* TO 200])'
  },
  'protease': {
    'trypsin': '(protein_name:trypsin) AND (fragment:false) AND (ec:3.4.21.4) NOT (existence:5)',
    'chymotrypsin': '(protein_name:chymotrypsin) AND (fragment:false) AND (ec:3.4.21.1) NOT (existence:5)'
  },
  'tubulin': {
    'tubulin_alpha': '(protein_name:"tubulin alpha") AND (family:"tubulin family") AND (length:[300 TO 600]) AND (fragment:false) NOT (annotation_score:1) NOT (annotation_score:2)',
    'tubulin_beta': '(protein_name:"tubulin beta") AND (family:"tubulin family") AND (length:[300 TO 600]) AND (fragment:false) NOT (annotation_score:1) NOT (annotation_score:2)'
  },
  'interleukin_1': {
    'interleukin_1_alpha': '(protein_name:"interleukin-1 alpha") AND (family:il-1) AND (fragment:false) NOT (existence:4) NOT (existence:5) AND (length:[200 TO 400]) NOT (annotation_score:1)',
    'interleukin_1_beta': '(protein_name:"interleukin-1 beta") AND (family:il-1) AND (fragment:false) NOT (existence:4) NOT (existence:5) AND (length:[200 TO 400]) NOT (annotation_score:1)'
  },
  'histone': {
    'histone_h2a': '(protein_name:"histone h2a") AND (family:histone) AND (fragment:false) NOT (existence:4) NOT (existence:5) AND (length:[* TO 200])',
    'histone_h2b': '(protein_name:"histone h2b") AND (family:histone) AND (fragment:false) NOT (existence:4) NOT (existence:5) AND (length:[* TO 200])'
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

base_url = 'https://rest.uniprot.org/uniprotkb/stream?fields=accession%2Csequence&format=tsv&query='

for group, proteins in families.items():
  os.makedirs(f'datasets/{group}', exist_ok=True)
  for name, query in proteins.items():
    for reviewed in [True, False]:
      db = 'swissprot' if reviewed else 'trembl'
      file_path = f'datasets/{group}/{name}_{db}.csv'
      
      if os.path.exists(file_path):
        print(f"Skipping {name} ({db}) as it already exists")
        continue
        
      full_query = f'({query}) AND (reviewed:{"true" if reviewed else "false"})'
      encoded_query = urllib.parse.quote(full_query)
      url = base_url + encoded_query
      
      try:
        all_tsv = requests.get(url).text
        if not all_tsv.strip():
          print(f"No data for {name} in {db}")
          continue
        
        df = pd.read_csv(io.StringIO(all_tsv), sep='\t')
        df.to_csv(file_path)
        print(f"Saved {name} ({db}) to {file_path} - {len(df)} records")
      except Exception as e:
        print(f"Failed to process {name} ({db}): {e}")
