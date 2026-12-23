import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import glob
import itertools
import json
import time
import joblib
import numpy as np
import pandas as pd
import requests
from scipy.stats import fisher_exact

from src.config import BASE_DIR, RESULTS_DIR, SWISSPROT_SPLITS_DIR, get_all_pairs


OUT_DIR = os.path.join(RESULTS_DIR, 'validation')
CACHE_PATH = os.path.join(OUT_DIR, 'uniprot_features_cache.json')
MCSA_CACHE_PATH = os.path.join(OUT_DIR, 'mcsa_residues_cache.json')
AA20 = list('ACDEFGHIKLMNPQRSTVWY')
AA_IDX = {a: i for i, a in enumerate(AA20)}


def fetch_uniprot_features(entries, batch_size=100):
  cache = {}
  if os.path.exists(CACHE_PATH):
    with open(CACHE_PATH) as f:
      cache = json.load(f)

  missing = sorted(set(entries) - set(cache.keys()))
  print(f'UniProt cache: {len(cache)} cached, {len(missing)} to fetch.')
  url = 'https://rest.uniprot.org/uniprotkb/accessions'

  for start in range(0, len(missing), batch_size):
    batch = missing[start:start + batch_size]
    params = {
      'accessions': ','.join(batch),
      'fields': 'accession,ft_act_site,ft_binding,ft_mutagen',
    }
    for attempt in range(3):
      try:
        r = requests.get(url, params=params, timeout=30)
        if r.status_code == 200:
          data = r.json().get('results', [])
          found = set()
          for rec in data:
            acc = rec['primaryAccession']
            found.add(acc)
            feats = []
            for ft in rec.get('features', []):
              loc = ft.get('location', {})
              s = loc.get('start', {})
              e = loc.get('end', {})
              if s.get('modifier') == 'EXACT' and e.get('modifier') == 'EXACT':
                sv, ev = s.get('value'), e.get('value')
                if isinstance(sv, int) and isinstance(ev, int):
                  feats.append({
                    'type': ft.get('type', ''),
                    'start': sv,
                    'end': ev,
                    'desc': ft.get('description', ''),
                  })
            cache[acc] = feats
          for acc in batch:
            if acc not in found:
              cache[acc] = []
          break
        time.sleep(1.5 * (attempt + 1))
      except Exception as exc:
        print(f'  Batch {start} attempt {attempt+1} failed: {exc}')
        time.sleep(2.0 * (attempt + 1))
    if (start // batch_size) % 10 == 0:
      print(f'  Fetched {min(start + batch_size, len(missing))}/{len(missing)} accessions')

  with open(CACHE_PATH, 'w') as f:
    json.dump(cache, f)
  return cache


def fetch_mcsa_uniprot_map():
  if os.path.exists(MCSA_CACHE_PATH):
    with open(MCSA_CACHE_PATH) as f:
      return json.load(f)

  # Map UniProt accession -> list of exact catalytic residue positions from M-CSA API
  print('Fetching M-CSA entries index...')
  uniprot_to_res = {}
  next_url = 'https://www.ebi.ac.uk/thornton-srv/m-csa/api/residues/?format=json&page_size=200'
  pages = 0
  while next_url and pages < 40:
    try:
      r = requests.get(next_url, timeout=20)
      if r.status_code != 200:
        break
      data = r.json()
      for item in data.get('results', []):
        for ch in item.get('residue_chains', []):
          up = ch.get('uniprot_id')
          pos = ch.get('resid')
          if up and isinstance(pos, int):
            uniprot_to_res.setdefault(up, set()).add(pos)
      next_url = data.get('next')
      pages += 1
    except Exception as exc:
      print(f'  M-CSA fetch stopped at page {pages}: {exc}')
      break

  serializable = {k: sorted(v) for k, v in uniprot_to_res.items()}
  with open(MCSA_CACHE_PATH, 'w') as f:
    json.dump(serializable, f)
  print(f'M-CSA mapped {len(serializable)} reference UniProt accessions ({pages} pages).')
  return serializable


def exact_subset_p(own_vec, par_vec, afs_set):
  k = len(afs_set)
  n_own, n_par = int(own_vec.sum()), int(par_vec.sum())
  if n_own == 0 or n_par == 0 or k == 0:
    return np.nan, np.nan, np.nan
  obs_idx = [AA_IDX[a] for a in afs_set]
  obs_diff = own_vec[obs_idx].sum() / n_own - par_vec[obs_idx].sum() / n_par
  diff_vec = own_vec / n_own - par_vec / n_par
  combs = np.array(list(itertools.combinations(range(20), k)), dtype=int)
  all_diffs = diff_vec[combs].sum(axis=1)
  p_one = float(np.mean(all_diffs >= obs_diff - 1e-12))
  p_two = float(np.mean(np.abs(all_diffs) >= abs(obs_diff) - 1e-12))
  return float(obs_diff), p_one, p_two


def get_afs_sets(fi_df, pair_name, models_dir):
  splits = joblib.load(os.path.join(models_dir, pair_name, 'aac_all_splits.pkl'))
  coefs = np.array([
    [v for _, v in m.named_steps.items() if hasattr(v, 'coef_')][0].coef_[0]
    for m in splits.values()
  ])
  mean_c = coefs.mean(axis=0)
  sub = fi_df[(fi_df['Pair'] == pair_name) & (fi_df['Feature_Group'] == 'aac')].sort_values(
    'MCI_Score', ascending=False
  ).head(10)
  afs0 = {r['Amino_Acid'] for _, r in sub.iterrows() if mean_c[int(r['Feature_Idx'])] < 0}
  afs1 = {r['Amino_Acid'] for _, r in sub.iterrows() if mean_c[int(r['Feature_Idx'])] > 0}
  return afs0, afs1


def collect_site_counts(df_fam, up_cache, site_types, mcsa_map=None):
  counts = np.zeros(20, dtype=int)
  n_entries_with_sites = 0
  seen = set()
  for _, row in df_fam.iterrows():
    acc = str(row['Entry'])
    seq = str(row['Sequence'])
    positions = set()
    for ft in up_cache.get(acc, []):
      if ft['type'] in site_types:
        s, e = ft['start'], ft['end']
        # For Binding site spans longer than 10 aa, skip broad regions (keep residue-level sites)
        if ft['type'] == 'Binding site' and (e - s) > 9:
          continue
        for pos in range(s, e + 1):
          if 1 <= pos <= len(seq):
            positions.add(pos)
    if mcsa_map is not None and acc in mcsa_map:
      for pos in mcsa_map[acc]:
        if 1 <= pos <= len(seq):
          positions.add(pos)
    added = 0
    for pos in positions:
      key = (acc, pos)
      if key in seen:
        continue
      seen.add(key)
      aa = seq[pos - 1]
      if aa in AA_IDX:
        counts[AA_IDX[aa]] += 1
        added += 1
    if added > 0:
      n_entries_with_sites += 1
  return counts, n_entries_with_sites


def main():
  os.makedirs(OUT_DIR, exist_ok=True)
  all_entries = set()
  for fp in glob.glob(os.path.join(SWISSPROT_SPLITS_DIR, '*_folds.csv')):
    all_entries.update(pd.read_csv(fp, usecols=['Entry'])['Entry'].dropna().astype(str))

  up_cache = fetch_uniprot_features(all_entries)
  mcsa_map = fetch_mcsa_uniprot_map()

  fi_df = pd.read_csv(os.path.join(RESULTS_DIR, 'feature_importance_scores_swissprot_only.csv'))
  models_dir = os.path.join(BASE_DIR, 'saved_classifiers_swissprot')

  site_configs = [
    ('Active+Binding(+MCSA)', {'Active site', 'Binding site'}, True),
    ('Mutagenesis', {'Mutagenesis'}, False),
    ('All_Functional', {'Active site', 'Binding site', 'Mutagenesis'}, True),
  ]

  rows = []
  mcsa_hits = 0
  for _, fam0, fam1 in get_all_pairs():
    pair_name = f'{fam0}_vs_{fam1}'
    df = pd.read_csv(os.path.join(SWISSPROT_SPLITS_DIR, f'{pair_name}_folds.csv')).dropna(subset=['Sequence'])
    df0 = df[df['Family'] == fam0]
    df1 = df[df['Family'] == fam1]
    afs0, afs1 = get_afs_sets(fi_df, pair_name, models_dir)

    m0 = sum(str(e) in mcsa_map for e in df0['Entry'])
    m1 = sum(str(e) in mcsa_map for e in df1['Entry'])
    mcsa_hits += (m0 + m1)

    for label, stypes, use_mcsa in site_configs:
      c0, n0_ent = collect_site_counts(df0, up_cache, stypes, mcsa_map if use_mcsa else None)
      c1, n1_ent = collect_site_counts(df1, up_cache, stypes, mcsa_map if use_mcsa else None)
      tot0, tot1 = int(c0.sum()), int(c1.sum())
      if tot0 < 10 or tot1 < 10:
        continue

      for cls_lbl, own_c, par_c, afs, n_own_ent, n_par_ent in [
        (fam0, c0, c1, afs0, n0_ent, n1_ent),
        (fam1, c1, c0, afs1, n1_ent, n0_ent),
      ]:
        if len(afs) == 0:
          continue
        idx = [AA_IDX[a] for a in afs]
        oh = int(own_c[idx].sum())
        ph = int(par_c[idx].sum())
        ot = int(own_c.sum())
        pt = int(par_c.sum())
        _, p_fish = fisher_exact([[oh, ot - oh], [ph, pt - ph]], alternative='two-sided')
        diff, p_sub1, p_sub2 = exact_subset_p(own_c, par_c, afs)
        rows.append({
          'Pair': pair_name,
          'Site_Type': label,
          'Class': cls_lbl,
          'AFS': ''.join(sorted(afs)),
          'AFS_Size': len(afs),
          'Own_Entries': n_own_ent,
          'Partner_Entries': n_par_ent,
          'Own_Hit': oh,
          'Own_Total': ot,
          'Own_Frac': oh / ot,
          'Partner_Hit': ph,
          'Partner_Total': pt,
          'Partner_Frac': ph / pt,
          'Delta': diff,
          'p_Fisher': float(p_fish),
          'p_sub_1s': p_sub1,
          'p_sub_2s': p_sub2,
          'MCSA_Entries_Pair': m0 + m1,
        })

  out_df = pd.DataFrame(rows)
  out_path = os.path.join(OUT_DIR, 'uniprot_functional_site_enrichment.csv')
  out_df.to_csv(out_path, index=False)

  print(f'\nSaved {out_path} ({len(out_df)} rows; total M-CSA entry hits across pairs={mcsa_hits}).')
  for st in ['Active+Binding(+MCSA)', 'Mutagenesis', 'All_Functional']:
    sub = out_df[out_df['Site_Type'] == st]
    if len(sub) == 0:
      continue
    print(f'\n=== {st} ({sub["Pair"].nunique()} pairs, {len(sub)} class comparisons) ===')
    print(f'  Delta > 0: {(sub["Delta"] > 0).sum()}/{len(sub)} ({100*(sub["Delta"] > 0).mean():.1f}%)')
    print(f'  p_Fisher < 0.05: {(sub["p_Fisher"] < 0.05).sum()}/{len(sub)} | p_sub_2s < 0.05: {(sub["p_sub_2s"] < 0.05).sum()}/{len(sub)}')
    print(sub[['Pair', 'Class', 'AFS_Size', 'Own_Hit', 'Own_Total', 'Partner_Hit', 'Partner_Total', 'Delta', 'p_Fisher', 'p_sub_2s']].to_string(index=False))


if __name__ == '__main__':
  main()
