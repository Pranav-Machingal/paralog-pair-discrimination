import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import subprocess
import tempfile
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from src.config import RESULTS_DIR, SWISSPROT_SPLITS_DIR


OUT_DIR = os.path.join(RESULTS_DIR, 'validation')
AA20 = set('ACDEFGHIKLMNPQRSTVWY')
AA3TO1 = {
  'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G',
  'HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S',
  'THR':'T','TRP':'W','TYR':'Y','VAL':'V'
}


def extract_pdb_chain(path, cid, cutoff=4.5):
  f = pdbx.PDBxFile.read(path)
  arr = pdbx.get_structure(f, model=1)
  arr = arr[struc.filter_amino_acids(arr) & (arr.element != 'H')]
  sub = arr[arr.chain_id == cid]
  rs = struc.get_residue_starts(sub)
  other = arr[arr.chain_id != cid]
  cell = struc.CellList(other, cell_size=cutoff)
  seq, contacts = [], []
  for i in range(len(rs)):
    s = rs[i]
    e = rs[i + 1] if i + 1 < len(rs) else len(sub)
    seq.append(AA3TO1.get(sub.res_name[s], 'X'))
    contacts.append(any(len(n) > 0 for n in cell.get_atoms(sub.coord[s:e], radius=cutoff)))
  return ''.join(seq), np.array(contacts, dtype=bool)


def run_clustalo(records):
  with tempfile.TemporaryDirectory() as tmp:
    in_fa = os.path.join(tmp, 'in.fasta')
    out_fa = os.path.join(tmp, 'out.fasta')
    with open(in_fa, 'w') as f:
      for name, seq in records:
        f.write(f'>{name}\n{seq}\n')
    subprocess.run(
      ['clustalo', '-i', in_fa, '-o', out_fa, '--threads=4', '--force'],
      check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    aln, cur, buf = {}, None, []
    with open(out_fa) as f:
      for line in f:
        line = line.strip()
        if line.startswith('>'):
          if cur is not None:
            aln[cur] = ''.join(buf)
          cur, buf = line[1:], []
        else:
          buf.append(line)
      if cur is not None:
        aln[cur] = ''.join(buf)
  return aln


def map_contacts(aln_seq, contact_mask):
  cols = set()
  idx = 0
  for ci, ch in enumerate(aln_seq):
    if ch != '-':
      if idx < len(contact_mask) and contact_mask[idx]:
        cols.add(ci)
      idx += 1
  return cols


def main():
  os.makedirs(OUT_DIR, exist_ok=True)
  systems = [
    (
      'Tubulins', 'tubulin_alpha_vs_tubulin_beta',
      ('3JAR', 'datasets/structures/3JAR.cif', 'A', 'B'),
      ('5N5N', 'datasets/structures/5N5N.cif', 'G', 'B'),
      set('KYHCVA'), set('QMFN')
    ),
    (
      'Histones', 'histone_h2a_vs_histone_h2b',
      ('1AOI', 'datasets/structures/1AOI.cif', 'C', 'D'),
      ('3KWQ', 'datasets/structures/3KWQ.cif', 'C', 'D'),
      set('LGN'), set('MSKTFEY')
    ),
    (
      'Hemoglobins', 'hemoglobin_alpha_vs_hemoglobin_beta',
      ('1A3N', 'datasets/structures/1A3N.cif', 'A', 'B'),
      ('2QSS', 'datasets/structures/2QSS.cif', 'A', 'B'),
      set('PSEDQT'), set('WNGV')
    ),
  ]

  rows = []
  for sys_name, pair_name, s1, s2, afs0, afs1 in systems:
    f0, f1 = pair_name.split('_vs_')
    df = pd.read_csv(os.path.join(SWISSPROT_SPLITS_DIR, f'{pair_name}_folds.csv')).dropna(subset=['Sequence'])
    df0 = df[df['Family'] == f0].reset_index(drop=True)
    df1 = df[df['Family'] == f1].reset_index(drop=True)

    id1, cif1, c1_0, c1_1 = s1
    id2, cif2, c2_0, c2_1 = s2
    seq1_0, m1_0 = extract_pdb_chain(cif1, c1_0)
    seq1_1, m1_1 = extract_pdb_chain(cif1, c1_1)
    seq2_0, m2_0 = extract_pdb_chain(cif2, c2_0)
    seq2_1, m2_1 = extract_pdb_chain(cif2, c2_1)

    # Align s1 and s2 separately within each class to avoid cross-paralog distortion on conserved contacts
    recs0 = [(f'S1_{f0}', seq1_0), (f'S2_{f0}', seq2_0)] + [(f'F0_{i}', str(r['Sequence'])) for i, r in df0.iterrows()]
    recs1 = [(f'S1_{f1}', seq1_1), (f'S2_{f1}', seq2_1)] + [(f'F1_{i}', str(r['Sequence'])) for i, r in df1.iterrows()]

    print(f'Aligning {sys_name}: {f0} ({len(df0)} seqs + {id1}/{id2}), {f1} ({len(df1)} seqs + {id1}/{id2})...', flush=True)
    aln0 = run_clustalo(recs0)
    aln1 = run_clustalo(recs1)

    c0_s1 = map_contacts(aln0[f'S1_{f0}'], m1_0)
    c0_s2 = map_contacts(aln0[f'S2_{f0}'], m2_0)
    c0_inter = sorted(c0_s1 & c0_s2)

    c1_s1 = map_contacts(aln1[f'S1_{f1}'], m1_1)
    c1_s2 = map_contacts(aln1[f'S2_{f1}'], m2_1)
    c1_inter = sorted(c1_s1 & c1_s2)

    sp_aln0 = [aln0[f'F0_{i}'] for i in range(len(df0))]
    sp_aln1 = [aln1[f'F1_{i}'] for i in range(len(df1))]

    # Contact column gap statistics
    g0 = float(np.mean([sum(s[c] == '-' for s in sp_aln0) / len(sp_aln0) for c in c0_inter]))
    g1 = float(np.mean([sum(s[c] == '-' for s in sp_aln1) / len(sp_aln1) for c in c1_inter]))

    for cls_lbl, own_seqs, own_cols, par_seqs, par_cols, afs, n_s1, n_s2, gap_m in [
      (f0, sp_aln0, c0_inter, sp_aln1, c1_inter, afs0, len(c0_s1), len(c0_s2), g0),
      (f1, sp_aln1, c1_inter, sp_aln0, c0_inter, afs1, len(c1_s1), len(c1_s2), g1),
    ]:
      # Fraction of AFS contact residues over ALL residues (total ungapped sequence length L_i)
      def seq_afs_contact_aac(seqs, cols):
        vals = []
        raw_hits = []
        lens = []
        for s in seqs:
          L = sum(ch in AA20 for ch in s)
          hits = sum(s[c] in afs for c in cols)
          vals.append(hits / L)
          raw_hits.append(hits)
          lens.append(L)
        return np.array(vals), np.array(raw_hits), np.array(lens)

      own_f, own_h, own_L = seq_afs_contact_aac(own_seqs, own_cols)
      par_f, par_h, par_L = seq_afs_contact_aac(par_seqs, par_cols)
      u_stat, p_mwu = mannwhitneyu(own_f, par_f, alternative='two-sided')

      rows.append({
        'System': sys_name,
        'PDBs': f'{id1},{id2}',
        'Class': cls_lbl,
        'N_Own': len(own_seqs),
        'N_Partner': len(par_seqs),
        'AFS': ''.join(sorted(afs)),
        'AFS_Size': len(afs),
        'Contacts_S1': n_s1,
        'Contacts_S2': n_s2,
        'Contacts_Intersection': len(own_cols),
        'Contact_Gap_Pct': 100.0 * gap_m,
        'Own_Mean_Pct': 100.0 * own_f.mean(),
        'Own_Std_Pct': 100.0 * own_f.std(ddof=0),
        'Own_Med_Pct': 100.0 * np.median(own_f),
        'Own_Mean_Hits': float(own_h.mean()),
        'Own_Mean_Len': float(own_L.mean()),
        'Partner_Mean_Pct': 100.0 * par_f.mean(),
        'Partner_Std_Pct': 100.0 * par_f.std(ddof=0),
        'Partner_Med_Pct': 100.0 * np.median(par_f),
        'Partner_Mean_Hits': float(par_h.mean()),
        'Partner_Mean_Len': float(par_L.mean()),
        'Diff_Mean_Pct': 100.0 * (own_f.mean() - par_f.mean()),
        'MWU_U': float(u_stat),
        'MWU_p': float(p_mwu),
      })

  out_df = pd.DataFrame(rows)
  out_path = os.path.join(OUT_DIR, 'conserved_contact_aac_analysis.csv')
  out_df.to_csv(out_path, index=False)

  pd.set_option('display.max_columns', 30)
  pd.set_option('display.width', 220)
  print(f'\nSaved {out_path}\n')
  print(out_df[[
    'System', 'PDBs', 'Class', 'N_Own', 'N_Partner', 'AFS',
    'Contacts_S1', 'Contacts_S2', 'Contacts_Intersection', 'Contact_Gap_Pct',
    'Own_Mean_Pct', 'Own_Std_Pct', 'Partner_Mean_Pct', 'Partner_Std_Pct',
    'Diff_Mean_Pct', 'MWU_U', 'MWU_p'
  ]].to_string(index=False))


if __name__ == '__main__':
  main()
