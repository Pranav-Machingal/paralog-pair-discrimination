import os
import re

files = [
  'download_datasets.py',
  'train_classifiers.py',
  'train_classifiers_2oaac.py',
  'compute_lcss.py',
  'compute_mci_sv.py',
  'compute_2oaac_aa_mci_sv.py',
  'train_topk_classifiers.py',
  'train_2oaac_topk_classifiers.py'
]

setup_code = """
  dataset_dir = 'datasets' if args.split_mode == 'cutoff' else f'datasets_{args.split_mode}'
  results_dir = 'saved_results' if args.split_mode == 'cutoff' else f'saved_results_{args.split_mode}'
"""

for f_name in files:
  if not os.path.exists(f_name):
    print(f"Skipping {f_name}, not found.")
    continue
    
  with open(f_name, 'r') as file:
    content = file.read()
  
  if '--split_mode' in content:
    continue
    
  if 'argparse.ArgumentParser' in content:
    content = re.sub(
      r"(args\s*=\s*parser\.parse_args\(\))", 
      r"parser.add_argument('--split_mode', type=str, default='cutoff', choices=['cutoff', 'organism'], help='Mode for data splitting')\n  \1\n" + setup_code, 
      content
    )
  else:
    if 'def main():' in content:
      replacement = r"  import argparse\n  parser = argparse.ArgumentParser()\n  parser.add_argument('--split_mode', type=str, default='cutoff', choices=['cutoff', 'organism'])\n  args = parser.parse_args()\n" + setup_code
      content = re.sub(
        r"def main\(\):",
        "def main():\n" + replacement,
        content
      )
    else:
      replacement = "import argparse\nparser = argparse.ArgumentParser()\nparser.add_argument('--split_mode', type=str, default='cutoff', choices=['cutoff', 'organism'])\nargs = parser.parse_args()\n" + setup_code
      content = replacement + "\n" + content
      
  content = re.sub(r"[f]?'datasets/", r"f'{dataset_dir}/", content)
  content = re.sub(r'[f]?"datasets/', r'f"{dataset_dir}/', content)
  content = re.sub(r"[f]?'saved_results/", r"f'{results_dir}/", content)
  content = re.sub(r'[f]?"saved_results/', r'f"{results_dir}/', content)
  
  with open(f_name, 'w') as file:
    file.write(content)
    
print("Updated all scripts.")
