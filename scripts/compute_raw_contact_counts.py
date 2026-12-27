import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
import numpy as np
import pandas as pd

from src.config import RESULTS_DIR

OUT_DIR = os.path.join(RESULTS_DIR, 'validation')
AA20 = set('ACDEFGHIKLMNPQRSTVWY')
AA3TO1 = {
  'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G',
  'HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S',
  'THR':'T','TRP':'W','TYR':'Y','VAL':'V'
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
    if aa not in AA20:
      continue
    seq.append(aa)
    mask.append(any(len(n) > 0 for n in cell.get_atoms(sub.coord[s:e], radius=cutoff)))
  return ''.join(seq), np.array(mask, dtype=bool)


def main():
  os.makedirs(OUT_DIR, exist_ok=True)
  systems = [
    ('Tubulins', 'alpha', 'beta', set('KYHCVA'), set('QMFN'), [
      ('3JAR', 'datasets/structures/3JAR.cif', 'A', 'B'),
      ('5N5N', 'datasets/structures/5N5N.cif', 'G', 'B'),
    ]),
    ('Histones', 'H2A', 'H2B', set('LGN'), set('MSKTFEY'), [
      ('1AOI', 'datasets/structures/1AOI.cif', 'C', 'D'),
      ('3KWQ', 'datasets/structures/3KWQ.cif', 'C', 'D'),
    ]),
    ('Hemoglobins', 'alpha', 'beta', set('PSEDQT'), set('WNGV'), [
      ('1A3N', 'datasets/structures/1A3N.cif', 'A', 'B'),
      ('2QSS', 'datasets/structures/2QSS.cif', 'A', 'B'),
    ]),
  ]

  rows = []
  for sys_name, p_lbl, q_lbl, afs_p, afs_q, pdbs in systems:
    for pdb, cif, cp, cq in pdbs:
      sp, mp = extract_contacts(cif, cp)
      sq, mq = extract_contacts(cif, cq)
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
        'AFS_P': ''.join(sorted(afs_p)),
        'AFS_Q': ''.join(sorted(afs_q)),
        'AFS_P_in_P': pp,
        'AFS_P_in_Q': pq,
        'AFS_Q_in_Q': qq,
        'AFS_Q_in_P': qp,
        'AFS_P_in_P_PctL': 100.0 * pp / len(sp),
        'AFS_P_in_Q_PctL': 100.0 * pq / len(sq),
        'AFS_Q_in_Q_PctL': 100.0 * qq / len(sq),
        'AFS_Q_in_P_PctL': 100.0 * qp / len(sp),
      })

  out_df = pd.DataFrame(rows)
  out_path = os.path.join(OUT_DIR, 'raw_pdb_contact_counts.csv')
  out_df.to_csv(out_path, index=False)
  print(f'Saved {out_path}')
  print(out_df.to_string(index=False))


if __name__ == '__main__':
  main()
