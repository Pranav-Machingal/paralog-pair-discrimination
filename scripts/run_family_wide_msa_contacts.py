import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import itertools
import subprocess
import tempfile
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from src.config import RESULTS_DIR, SWISSPROT_SPLITS_DIR


OUT_DIR = os.path.join(RESULTS_DIR, 'validation')
AA20 = list('ACDEFGHIKLMNPQRSTVWY')
AA_IDX = {a: i for i, a in enumerate(AA20)}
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
  seq = []
  contacts = []
  for i in range(len(rs)):
    s, e = rs[i], (rs[i+1] if i+1 < len(rs) else len(sub))
    aa = AA3TO1.get(sub.res_name[s], 'X')
    is_c = any(len(n) > 0 for n in cell.get_atoms(sub.coord[s:e], radius=cutoff))
    seq.append(aa)
    contacts.append(is_c)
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
    aligned = {}
    cur = None
    buf = []
    with open(out_fa) as f:
      for line in f:
        line = line.strip()
        if line.startswith('>'):
          if cur is not None:
            aligned[cur] = ''.join(buf)
          cur = line[1:]
          buf = []
        else:
          buf.append(line)
      if cur is not None:
        aligned[cur] = ''.join(buf)
  return aligned


def seq_identity(a, b):
  matches = 0
  denom = 0
  for x, y in zip(a, b):
    if x == '-' and y == '-':
      continue
    denom += 1
    if x == y:
      matches += 1
  return matches / denom if denom > 0 else 0.0


def map_contacts_to_msa_cols(aln_seq, contact_mask):
  cols = []
  idx = 0
  for col_i, ch in enumerate(aln_seq):
    if ch != '-':
      if idx < len(contact_mask) and contact_mask[idx]:
        cols.append(col_i)
      idx += 1
  return set(cols)


def map_noncontacts_to_msa_cols(aln_seq, contact_mask):
  cols = []
  idx = 0
  for col_i, ch in enumerate(aln_seq):
    if ch != '-':
      if idx < len(contact_mask) and not contact_mask[idx]:
        cols.append(col_i)
      idx += 1
  return set(cols)


def exact_subset_p(own_counts, par_counts, afs_set):
  k = len(afs_set)
  n_own, n_par = own_counts.sum(), par_counts.sum()
  obs_idx = [AA_IDX[a] for a in afs_set]
  obs_diff = own_counts[obs_idx].sum() / n_own - par_counts[obs_idx].sum() / n_par
  diff_vec = own_counts / n_own - par_counts / n_par
  combs = np.array(list(itertools.combinations(range(20), k)), dtype=int)
  all_diffs = diff_vec[combs].sum(axis=1)
  p_two = float(np.mean(np.abs(all_diffs) >= abs(obs_diff) - 1e-12))
  return float(obs_diff), p_two


def main():
  os.makedirs(OUT_DIR, exist_ok=True)
  systems = [
    ('Tubulins', '3JAR', 'datasets/structures/3JAR.cif', 'A', 'B', 'tubulin_alpha_vs_tubulin_beta', set('KYHCVA'), set('QMFN')),
    ('Tubulins', '5N5N', 'datasets/structures/5N5N.cif', 'G', 'B', 'tubulin_alpha_vs_tubulin_beta', set('KYHCVA'), set('QMFN')),
    ('Histones', '1AOI', 'datasets/structures/1AOI.cif', 'C', 'D', 'histone_h2a_vs_histone_h2b', set('LGN'), set('MSKTFEY')),
    ('Histones', '3KWQ', 'datasets/structures/3KWQ.cif', 'C', 'D', 'histone_h2a_vs_histone_h2b', set('LGN'), set('MSKTFEY')),
    ('Hemoglobins', '1A3N', 'datasets/structures/1A3N.cif', 'A', 'B', 'hemoglobin_alpha_vs_hemoglobin_beta', set('PSEDQT'), set('WNGV')),
    ('Hemoglobins', '2QSS', 'datasets/structures/2QSS.cif', 'A', 'B', 'hemoglobin_alpha_vs_hemoglobin_beta', set('PSEDQT'), set('WNGV')),
  ]

  rel_rows = []
  enr_rows = []

  for sys_name, pdb_id, cif_path, c0, c1, pair_name, afs0, afs1 in systems:
    f0, f1 = pair_name.split('_vs_')
    df = pd.read_csv(os.path.join(SWISSPROT_SPLITS_DIR, f'{pair_name}_folds.csv')).dropna(subset=['Sequence'])
    df0 = df[df['Family'] == f0].reset_index(drop=True)
    df1 = df[df['Family'] == f1].reset_index(drop=True)

    pdb_seq0, mask0 = extract_pdb_chain(cif_path, c0)
    pdb_seq1, mask1 = extract_pdb_chain(cif_path, c1)

    recs = [(f'PDB_{f0}', pdb_seq0), (f'PDB_{f1}', pdb_seq1)]
    for i, r in df0.iterrows():
      recs.append((f'F0_{i}', str(r['Sequence'])))
    for i, r in df1.iterrows():
      recs.append((f'F1_{i}', str(r['Sequence'])))

    print(f'Aligning {sys_name} ({pdb_id}): {len(df0)} + {len(df1)} SP seqs...', flush=True)
    aln = run_clustalo(recs)
    print(f'  Aligned {sys_name} ({pdb_id}) -> {len(aln[f"PDB_{f0}"])} columns', flush=True)
    aln_p0 = aln[f'PDB_{f0}']
    aln_p1 = aln[f'PDB_{f1}']
    aln_f0 = [aln[f'F0_{i}'] for i in range(len(df0))]
    aln_f1 = [aln[f'F1_{i}'] for i in range(len(df1))]

    cols0 = sorted(map_contacts_to_msa_cols(aln_p0, mask0))
    cols1 = sorted(map_contacts_to_msa_cols(aln_p1, mask1))
    bg0 = sorted(map_noncontacts_to_msa_cols(aln_p0, mask0))
    bg1 = sorted(map_noncontacts_to_msa_cols(aln_p1, mask1))
    shared_cols = sorted(set(cols0) & set(cols1))
    union_cols = sorted(set(cols0) | set(cols1))

    # Reliability metrics
    id_p0_p1 = seq_identity(aln_p0, aln_p1)
    id_f0 = [seq_identity(s, aln_p0) for s in aln_f0]
    id_f1 = [seq_identity(s, aln_p1) for s in aln_f1]

    def gap_stats(seqs, cols):
      gfs = [sum(s[c] == '-' for s in seqs) / len(seqs) for c in cols]
      return float(np.mean(gfs)), float(np.mean([g < 0.10 for g in gfs])), float(np.mean([g < 0.20 for g in gfs]))

    g0_mean, g0_lt10, g0_lt20 = gap_stats(aln_f0, cols0)
    g1_mean, g1_lt10, g1_lt20 = gap_stats(aln_f1, cols1)
    gb0_mean, _, _ = gap_stats(aln_f0, bg0)
    gb1_mean, _, _ = gap_stats(aln_f1, bg1)

    rel_rows.append({
      'System': sys_name,
      'PDB': pdb_id,
      'N_Fam0': len(aln_f0),
      'N_Fam1': len(aln_f1),
      'PDB_Pair_Identity': id_p0_p1,
      'Fam0_to_PDB_MedId': float(np.median(id_f0)),
      'Fam0_to_PDB_MinId': float(np.min(id_f0)),
      'Fam1_to_PDB_MedId': float(np.median(id_f1)),
      'Fam1_to_PDB_MinId': float(np.min(id_f1)),
      'N_Contacts_PDB0': len(cols0),
      'N_Contacts_PDB1': len(cols1),
      'Shared_Contact_Cols': len(shared_cols),
      'Contact_Col_Jaccard': len(shared_cols) / len(union_cols),
      'Fam0_Contact_GapMean': g0_mean,
      'Fam0_Contact_GapLt10': g0_lt10,
      'Fam0_Contact_GapLt20': g0_lt20,
      'Fam0_Bg_GapMean': gb0_mean,
      'Fam1_Contact_GapMean': g1_mean,
      'Fam1_Contact_GapLt10': g1_lt10,
      'Fam1_Contact_GapLt20': g1_lt20,
      'Fam1_Bg_GapMean': gb1_mean,
    })

    # Family-wide AFS composition at each chain's own mapped contact columns (and union/shared check)
    for col_mode, c_use0, c_use1 in [('own_pdb_cols', cols0, cols1), ('shared_cols', shared_cols, shared_cols)]:
      for cls_lbl, own_seqs, own_cols, par_seqs, par_cols, afs in [
        (f0, aln_f0, c_use0, aln_f1, c_use1, afs0),
        (f1, aln_f1, c_use1, aln_f0, c_use0, afs1),
      ]:
        own_fracs, par_fracs = [], []
        own_vec, par_vec = np.zeros(20, dtype=int), np.zeros(20, dtype=int)
        for s in own_seqs:
          res = [s[c] for c in own_cols if s[c] in AA_IDX]
          if res:
            own_fracs.append(sum(a in afs for a in res) / len(res))
            for a in res: own_vec[AA_IDX[a]] += 1
        for s in par_seqs:
          res = [s[c] for c in par_cols if s[c] in AA_IDX]
          if res:
            par_fracs.append(sum(a in afs for a in res) / len(res))
            for a in res: par_vec[AA_IDX[a]] += 1

        u_stat, p_mwu = mannwhitneyu(own_fracs, par_fracs, alternative='two-sided')
        diff_pool, p_sub2 = exact_subset_p(own_vec, par_vec, afs)
        enr_rows.append({
          'System': sys_name,
          'PDB': pdb_id,
          'Col_Mode': col_mode,
          'Class': cls_lbl,
          'AFS': ''.join(sorted(afs)),
          'AFS_Size': len(afs),
          'Own_Seq_Mean': float(np.mean(own_fracs)),
          'Own_Seq_Std': float(np.std(own_fracs)),
          'Partner_Seq_Mean': float(np.mean(par_fracs)),
          'Partner_Seq_Std': float(np.std(par_fracs)),
          'Delta_Pooled': diff_pool,
          'MWU_p': float(p_mwu),
          'p_sub_2s': p_sub2,
        })

  rel_df = pd.DataFrame(rel_rows)
  enr_df = pd.DataFrame(enr_rows)
  rel_path = os.path.join(OUT_DIR, 'msa_contact_reliability.csv')
  enr_path = os.path.join(OUT_DIR, 'family_wide_msa_contact_enrichment.csv')
  rel_df.to_csv(rel_path, index=False)
  enr_df.to_csv(enr_path, index=False)

  pd.set_option('display.max_columns', 30)
  pd.set_option('display.width', 200)
  print('=== MSA CONTACT COLUMN RELIABILITY ===')
  print(rel_df.to_string(index=False))
  print('\n=== FAMILY-WIDE AFS CONTACT ENRICHMENT ===')
  print(enr_df.to_string(index=False))


if __name__ == '__main__':
  main()
