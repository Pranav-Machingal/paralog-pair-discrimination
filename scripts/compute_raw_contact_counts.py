import argparse
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
import joblib
import numpy as np
import pandas as pd

from src.config import BASE_DIR

AA20 = list('ACDEFGHIKLMNPQRSTVWY')
AA20_SET = set(AA20)
AA3TO1 = {
  'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
  'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
  'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
  'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
}


def extract_contacts(path, cid, cutoff=4.5):
  f = pdbx.PDBxFile.read(path)
  arr = pdbx.get_structure(f, model=1)
  arr = arr[struc.filter_amino_acids(arr) & (arr.element != 'H')]
  sub = arr[arr.chain_id == cid]
  rs = struc.get_residue_starts(sub)
  other = arr[arr.chain_id != cid]
  cell = struc.CellList(other, cell_size=cutoff)
  seq, mask = [], []
  for i in range(len(rs)):
    s = rs[i]
    e = rs[i + 1] if i + 1 < len(rs) else len(sub)
    aa = AA3TO1.get(sub.res_name[s], 'X')
    if aa not in AA20_SET:
      continue
    seq.append(aa)
    mask.append(any(len(n) > 0 for n in cell.get_atoms(sub.coord[s:e], radius=cutoff)))
  return ''.join(seq), np.array(mask, dtype=bool)


def load_afs_sets(pair_name, fi_df, models_dir):
  """Derives top-10 AAC AFS(P) (negative mean SVM weight) and AFS(Q) (positive)."""
  sub = fi_df[(fi_df['Pair'] == pair_name) & (fi_df['Feature_Group'] == 'aac')]
  top10 = sub.sort_values('MCI_Score', ascending=False).head(10)['Amino_Acid'].tolist()
  pkl_path = os.path.join(models_dir, pair_name, 'aac_all_splits.pkl')
  splits = joblib.load(pkl_path)
  coefs = []
  for k in sorted(splits.keys()):
    obj = splits[k]
    if hasattr(obj, 'coef_'):
      coefs.append(np.asarray(obj.coef_).ravel())
    elif hasattr(obj, 'named_steps'):
      coefs.append(np.asarray(list(obj.named_steps.values())[-1].coef_).ravel())
    else:
      raise ValueError(f'Unsupported classifier object in {pkl_path}: {type(obj)}')
  mean_w = np.stack(coefs, axis=0).mean(axis=0)
  afs_p = sorted(aa for aa in top10 if mean_w[AA20.index(aa)] < 0)
  afs_q = sorted(aa for aa in top10 if mean_w[AA20.index(aa)] >= 0)
  return set(afs_p), set(afs_q)


def main():
  default_res = os.path.join(BASE_DIR, 'saved_results', 'v2_sp_mm95_gram')
  parser = argparse.ArgumentParser(description='Compute Table 5 PDB inter-chain contact counts for AAC top-10 AFS sets.')
  parser.add_argument('--fi-file', type=str, default=os.path.join(default_res, 'feature_importance_scores.csv'))
  parser.add_argument('--models-dir', type=str, default=os.path.join(BASE_DIR, 'saved_classifiers_v2_sp_mm95_gram'))
  parser.add_argument('--structures-dir', type=str, default=os.path.join(BASE_DIR, 'structures'))
  parser.add_argument('--out-dir', type=str, default=os.path.join(default_res, 'validation'))
  parser.add_argument('--cutoff', type=float, default=4.5)
  args = parser.parse_args()

  os.makedirs(args.out_dir, exist_ok=True)
  fi_df = pd.read_csv(args.fi_file)

  systems = [
    ('Tubulins', 'tubulin_alpha_vs_tubulin_beta', [
      ('3JAR', '3JAR.cif', 'A', 'B'),
      ('5N5N', '5N5N.cif', 'G', 'B'),
    ]),
    ('Histones', 'histone_h2a_vs_histone_h2b', [
      ('1AOI', '1AOI.cif', 'C', 'D'),
      ('3KWQ', '3KWQ.cif', 'C', 'D'),
    ]),
    ('Hemoglobins', 'hemoglobin_alpha_vs_hemoglobin_beta', [
      ('1A3N', '1A3N.cif', 'A', 'B'),
      ('2QSS', '2QSS.cif', 'A', 'B'),
    ]),
  ]

  rows = []
  for sys_name, pair_name, pdbs in systems:
    afs_p, afs_q = load_afs_sets(pair_name, fi_df, args.models_dir)
    for pdb, cif_name, cp, cq in pdbs:
      cif_path = os.path.join(args.structures_dir, cif_name)
      sp, mp = extract_contacts(cif_path, cp, cutoff=args.cutoff)
      sq, mq = extract_contacts(cif_path, cq, cutoff=args.cutoff)
      cp_seq = [a for a, m in zip(sp, mp) if m]
      cq_seq = [a for a, m in zip(sq, mq) if m]
      pp = sum(a in afs_p for a in cp_seq)
      pq = sum(a in afs_p for a in cq_seq)
      qq = sum(a in afs_q for a in cq_seq)
      qp = sum(a in afs_q for a in cp_seq)
      rows.append({
        'System': sys_name,
        'PDB': pdb,
        'Chain_P': cp,
        'Chain_Q': cq,
        'L_P': len(sp),
        'L_Q': len(sq),
        'Contacts_P': len(cp_seq),
        'Contacts_Q': len(cq_seq),
        'AFS_P': ','.join(sorted(afs_p)),
        'AFS_Q': ','.join(sorted(afs_q)),
        'AFS_P_in_P': pp,
        'AFS_P_in_Q': pq,
        'Pct_PP': round(100.0 * pp / len(sp), 2),
        'Pct_PQ': round(100.0 * pq / len(sq), 2),
        'AFS_Q_in_Q': qq,
        'AFS_Q_in_P': qp,
        'Pct_QQ': round(100.0 * qq / len(sq), 2),
        'Pct_QP': round(100.0 * qp / len(sp), 2),
      })

  out_df = pd.DataFrame(rows)
  out_path = os.path.join(args.out_dir, 'raw_pdb_contact_counts.csv')
  out_df.to_csv(out_path, index=False)
  print(f'Saved {out_path}')
  print(out_df.to_string(index=False))


if __name__ == '__main__':
  main()
