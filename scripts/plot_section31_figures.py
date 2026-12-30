import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches

from src.config import BASE_DIR, RESULTS_DIR


PAIR_LABELS = {
  'lysozyme_c_vs_alpha_lactalbumin': r'Lysozyme C vs. $\alpha$-Lactalbumin',
  'trypsin_vs_chymotrypsin': 'Trypsin vs. Chymotrypsin',
  'tubulin_alpha_vs_tubulin_beta': r'Tubulin $\alpha$ vs. $\beta$',
  'interleukin_1_alpha_vs_interleukin_1_beta': r'IL-1 $\alpha$ vs. $\beta$',
  'histone_h2a_vs_histone_h2b': 'Histone H2A vs. H2B',
  'cytochrome_p450_cyp3_vs_cytochrome_p450_cyp51': 'CYP3 vs. CYP51',
  'myoglobin_vs_hemoglobin_alpha': r'Myoglobin vs. Hemoglobin-$\alpha$',
  'myoglobin_vs_hemoglobin_beta': r'Myoglobin vs. Hemoglobin-$\beta$',
  'hemoglobin_alpha_vs_hemoglobin_beta': r'Hemoglobin-$\alpha$ vs. $\beta$',
  'lactate_dehydrogenase_vs_malate_dehydrogenase': 'LDH vs. MDH',
  'ldh_a_vs_ldh_b': 'LDH-A vs. LDH-B',
  'g_alpha_s_vs_g_alpha_i': r'G(s) $\alpha$ vs. G(i) $\alpha$',
  'cdk1_vs_cdk2': 'CDK1 vs. CDK2',
  'alpha_crystallin_vs_shsp_other': r'$\alpha$-Crystallin vs. sHSP Other',
  'c3_nsat_vs_c4_nsat': 'C3-NSAT vs. C4-NSAT',
  'gale_vs_rmlb': 'GalE vs. RmlB',
  'adenylate_cyclase_vs_guanylate_cyclase': 'Adenylate vs. Guanylate cyclase',
  'alpha_amylase_vs_alpha_glucosidase': r'$\alpha$-Amylase vs. $\alpha$-Glucosidase',
  'gpcr_rhodopsin_like_vs_gpcr_glutamate_like': 'GPCR: Rhodopsin vs. Glutamate',
  'gpcr_rhodopsin_like_vs_gpcr_secretin_like': 'GPCR: Rhodopsin vs. Secretin',
  'gpcr_glutamate_like_vs_gpcr_secretin_like': 'GPCR: Glutamate vs. Secretin',
  'gpcr_lipid_vs_gpcr_peptide': 'GPCR: Lipid vs. Peptide',
  'gpcr_lipid_vs_gpcr_aminergic': 'GPCR: Lipid vs. Aminergic',
  'gpcr_peptide_vs_gpcr_aminergic': 'GPCR: Peptide vs. Aminergic',
}

CORE_ORDER = ['profile_hmm', 'aac', 'dpc', '2oaac', 'tpc', '3oaac']
SP_ALL_ORDER = ['profile_hmm', 'esmc_600m', '3oaac', '2oaac', 'dpc', 'tpc', 'aac']
FEAT_LABELS = {
  'profile_hmm': 'Profile HMM',
  'esmc_600m': 'ESM-C 600M',
  'aac': 'AAC',
  'dpc': 'DPC',
  '2oaac': '2-OAAC',
  'tpc': 'TPC',
  '3oaac': '3-OAAC',
}
# Colorblind-safe Okabe-Ito-inspired palette
FEAT_COLORS = {
  'profile_hmm': '#C0392B',
  'esmc_600m': '#8E44AD',
  'aac': '#7F8C8D',
  'dpc': '#E69F00',
  '2oaac': '#56B4E9',
  'tpc': '#009E73',
  '3oaac': '#0072B2',
}


def setup_style():
  plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'savefig.facecolor': 'white',
    'figure.facecolor': 'white',
  })


def plot_full_vs_sp_dumbbell(full_df, sp_df, out_path):
  """
  Two-panel hero figure:
    (a) Paired Full -> Swiss-Prot-only dumbbell plot across all 24 pairs for Profile HMM vs. 3-OAAC.
    (b) Distribution across all 6 methods comparing Full vs. Swiss-Prot-only test AM scores.
  """
  pf = full_df[full_df['Feature'].isin(CORE_ORDER)].pivot(
    index='Pair', columns='Feature', values='Test_Balanced_Accuracy'
  )[CORE_ORDER]
  ps = sp_df[sp_df['Feature'].isin(CORE_ORDER)].pivot(
    index='Pair', columns='Feature', values='Test_Balanced_Accuracy'
  )[CORE_ORDER]

  # Sort pairs top-to-bottom by Profile HMM Full->SP shift (largest drops at top)
  hmm_delta = (ps['profile_hmm'] - pf['profile_hmm']).sort_values(ascending=True)
  ordered_pairs = list(hmm_delta.index)
  y_pos = np.arange(len(ordered_pairs))[::-1]

  fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(13.4, 5.75), gridspec_kw={'width_ratios': [1.38, 1.0]}
  )

  # Panel (a): Paired dumbbell plot (Profile HMM vs. 3-OAAC)
  offset = 0.20
  for y, pair in zip(y_pos, ordered_pairs):
    if y % 2 == 0:
      ax1.axhspan(y - 0.5, y + 0.5, color='#F4F6F7', zorder=0)

    # Profile HMM
    f_hmm = pf.loc[pair, 'profile_hmm']
    s_hmm = ps.loc[pair, 'profile_hmm']
    ax1.plot([f_hmm, s_hmm], [y + offset, y + offset],
             color=FEAT_COLORS['profile_hmm'], lw=1.55, alpha=0.85, zorder=2)
    ax1.scatter(f_hmm, y + offset, s=26, facecolor='white',
                edgecolor=FEAT_COLORS['profile_hmm'], lw=1.25, zorder=3)
    ax1.scatter(s_hmm, y + offset, s=28, color=FEAT_COLORS['profile_hmm'],
                edgecolor='white', lw=0.35, zorder=4)

    # 3-OAAC
    f_3o = pf.loc[pair, '3oaac']
    s_3o = ps.loc[pair, '3oaac']
    ax1.plot([f_3o, s_3o], [y - offset, y - offset],
             color=FEAT_COLORS['3oaac'], lw=1.55, alpha=0.85, zorder=2)
    ax1.scatter(f_3o, y - offset, s=26, facecolor='white',
                edgecolor=FEAT_COLORS['3oaac'], lw=1.25, zorder=3)
    ax1.scatter(s_3o, y - offset, s=28, color=FEAT_COLORS['3oaac'],
                edgecolor='white', lw=0.35, zorder=4)

  ax1.set_yticks(y_pos)
  ax1.set_yticklabels([PAIR_LABELS[p] for p in ordered_pairs], fontsize=7.6)
  ax1.set_xlim(0.52, 1.02)
  ax1.set_ylim(-0.6, len(ordered_pairs) - 0.4)
  ax1.set_xlabel('Test AM Score (Balanced Accuracy)', fontsize=9.5, fontweight='bold')
  ax1.set_title('(a) Full vs. Swiss-Prot-Only Shift (24 Pairs)', fontsize=10.5, fontweight='bold', pad=7)
  ax1.grid(axis='x', linestyle='--', alpha=0.45, zorder=1)

  legend_a = [
    mlines.Line2D([], [], color=FEAT_COLORS['profile_hmm'], lw=1.6, label='Profile HMM'),
    mlines.Line2D([], [], color=FEAT_COLORS['3oaac'], lw=1.6, label='3-OAAC SVM'),
    mlines.Line2D([], [], marker='o', color='none', markerfacecolor='white',
                  markeredgecolor='#444444', markeredgewidth=1.3, markersize=5.5, label='Full UniProtKB'),
    mlines.Line2D([], [], marker='o', color='none', markerfacecolor='#444444',
                  markeredgecolor='white', markersize=5.7, label='Swiss-Prot only'),
  ]
  ax1.legend(handles=legend_a, loc='lower left', fontsize=7.4, frameon=True,
             facecolor='white', edgecolor='#D0D3D4', framealpha=0.95)

  # Panel (b): Summary across all 6 methods (Full vs. SP dots + mean ± s.d.)
  rng = np.random.default_rng(42)
  x_centers = np.arange(len(CORE_ORDER))
  dx = 0.17

  for idx, feat in enumerate(CORE_ORDER):
    color = FEAT_COLORS[feat]
    vals_full = pf[feat].to_numpy()
    vals_sp = ps[feat].to_numpy()
    m_f, sd_f = float(np.mean(vals_full)), float(np.std(vals_full))
    m_s, sd_s = float(np.mean(vals_sp)), float(np.std(vals_sp))
    delta = m_s - m_f

    jit_f = rng.uniform(-0.065, 0.065, size=len(vals_full))
    jit_s = rng.uniform(-0.065, 0.065, size=len(vals_sp))

    ax2.scatter(x_centers[idx] - dx + jit_f, vals_full, s=18, facecolor='white',
                edgecolor=color, alpha=0.55, lw=0.8, zorder=2)
    ax2.scatter(x_centers[idx] + dx + jit_s, vals_sp, s=18, color=color,
                alpha=0.45, edgecolor='none', zorder=2)

    # Mean ± s.d. errorbars
    ax2.errorbar(x_centers[idx] - dx, m_f, yerr=sd_f, fmt='o', markersize=7.5,
                 markerfacecolor='white', markeredgecolor=color, markeredgewidth=1.8,
                 ecolor=color, elinewidth=1.8, capsize=3.5, zorder=4)
    ax2.errorbar(x_centers[idx] + dx, m_s, yerr=sd_s, fmt='o', markersize=7.8,
                 markerfacecolor=color, markeredgecolor='white', markeredgewidth=0.6,
                 ecolor=color, elinewidth=1.8, capsize=3.5, zorder=5)

    # Mean Δ annotation placed cleanly above the highest error-bar cap
    ax2.text(x_centers[idx], 1.050, f'$\\Delta$={delta:+.3f}', ha='center', va='bottom',
             fontsize=7.3, color=color if feat == 'profile_hmm' else '#333333',
             fontweight='bold' if feat == 'profile_hmm' else 'normal')

  ax2.axhline(ps['profile_hmm'].mean(), color=FEAT_COLORS['profile_hmm'],
              linestyle='--', lw=1.0, alpha=0.65, zorder=1)
  ax2.set_xticks(x_centers)
  ax2.set_xticklabels([FEAT_LABELS[f] for f in CORE_ORDER], rotation=20, ha='right', fontsize=8.6)
  ax2.set_ylim(0.535, 1.095)
  ax2.set_xlim(-0.55, len(CORE_ORDER) - 0.45)
  ax2.set_ylabel('Test AM Score (Balanced Accuracy)', fontsize=9.5, fontweight='bold')
  ax2.set_title('(b) All 6 Models: Mean $\\pm$ s.d. Across 24 Pairs', fontsize=10.5, fontweight='bold', pad=7)
  ax2.grid(axis='y', linestyle='--', alpha=0.45, zorder=1)

  legend_b = [
    mlines.Line2D([], [], marker='o', color='#444444', markerfacecolor='white',
                  markeredgewidth=1.5, linestyle='None', markersize=6.0, label='Full UniProtKB'),
    mlines.Line2D([], [], marker='o', color='#444444', markerfacecolor='#444444',
                  markeredgecolor='white', linestyle='None', markersize=6.2, label='Swiss-Prot only'),
    mlines.Line2D([], [], color=FEAT_COLORS['profile_hmm'], linestyle='--', lw=1.0,
                  label=f"SP HMM mean ({ps['profile_hmm'].mean():.3f})"),
  ]
  ax2.legend(handles=legend_b, loc='lower right', fontsize=7.5, frameon=True,
             facecolor='white', edgecolor='#D0D3D4', framealpha=0.95)

  fig.tight_layout(w_pad=2.0)
  os.makedirs(os.path.dirname(out_path), exist_ok=True)
  fig.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.06)
  plt.close(fig)
  print(f'Saved {out_path}')


def plot_topk_mci_curves(sp_df, tk_df, out_path):
  """
  Two-panel Swiss-Prot-only MCI top-k figure:
    (a) Mean test AM across all 24 pairs vs. k in {3, 5, 7, 10, Full}.
    (b) Small-sample / divergent rescue cases where MCI pruning boosts performance sharply.
  """
  k_vals = [3, 5, 7, 10]
  x_pos = np.arange(len(k_vals) + 1)
  x_labels = ['3', '5', '7', '10', '20 (Full)']
  feat_order = ['3oaac', 'tpc', '2oaac', 'dpc', 'aac']

  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 3.65), gridspec_kw={'width_ratios': [1.05, 1.0]})

  hmm_sp_mean = float(sp_df[sp_df['Feature'] == 'profile_hmm']['Test_Balanced_Accuracy'].mean())
  ax1.axhline(hmm_sp_mean, color=FEAT_COLORS['profile_hmm'], linestyle='--', lw=1.2,
              label=f'Profile HMM ({hmm_sp_mean:.3f})', zorder=1)

  markers = {'aac': 's', 'dpc': '^', '2oaac': 'D', 'tpc': 'o', '3oaac': 'v'}
  for feat in feat_order:
    means = []
    for k in k_vals:
      sub = tk_df[(tk_df['Feature'] == feat) & (tk_df['K'] == k)]['Test_Balanced_Accuracy']
      means.append(float(sub.mean()))
    full_val = float(sp_df[sp_df['Feature'] == feat]['Test_Balanced_Accuracy'].mean())
    means.append(full_val)
    ax1.plot(x_pos, means, color=FEAT_COLORS[feat], marker=markers[feat],
             markersize=5.6, lw=1.9, label=FEAT_LABELS[feat], zorder=3)

  ax1.set_xticks(x_pos)
  ax1.set_xticklabels(x_labels, fontsize=9.0)
  ax1.set_xlabel('Top-$k$ MCI-Ranked Amino Acids', fontsize=9.5, fontweight='bold')
  ax1.set_ylabel('Mean Test AM Score (24 Pairs)', fontsize=9.5, fontweight='bold')
  ax1.set_ylim(0.75, 0.996)
  ax1.set_title('(a) Mean Performance vs. Subset Size $k$', fontsize=10.5, fontweight='bold', pad=7)
  ax1.grid(True, linestyle='--', alpha=0.45, zorder=0)
  ax1.legend(loc='lower right', ncol=2, fontsize=7.6, frameon=True,
             facecolor='white', edgecolor='#D0D3D4', framealpha=0.95, columnspacing=1.0)

  # Panel (b): Selected rescue cases (high-dimensional overfitting mitigation)
  rescue_cases = [
    ('cdk1_vs_cdk2', 'tpc', 'CDK1 vs. CDK2 (TPC)', '#009E73', 'o'),
    ('trypsin_vs_chymotrypsin', 'aac', 'Trypsin vs. Chymo. (AAC)', '#7F8C8D', 's'),
    ('ldh_a_vs_ldh_b', 'dpc', 'LDH-A vs. LDH-B (DPC)', '#E69F00', '^'),
    ('trypsin_vs_chymotrypsin', 'tpc', 'Trypsin vs. Chymo. (TPC)', '#0072B2', 'v'),
    ('gale_vs_rmlb', 'aac', 'GalE vs. RmlB (AAC)', '#56B4E9', 'D'),
  ]
  for pair, feat, label, color, marker in rescue_cases:
    vals = []
    for k in k_vals:
      v = tk_df[(tk_df['Pair'] == pair) & (tk_df['Feature'] == feat) & (tk_df['K'] == k)]['Test_Balanced_Accuracy'].iloc[0]
      vals.append(float(v))
    full_v = float(sp_df[(sp_df['Pair'] == pair) & (sp_df['Feature'] == feat)]['Test_Balanced_Accuracy'].iloc[0])
    vals.append(full_v)
    ax2.plot(x_pos, vals, color=color, marker=marker, markersize=5.5, lw=1.85, label=label, zorder=3)

  ax2.set_xticks(x_pos)
  ax2.set_xticklabels(x_labels, fontsize=9.0)
  ax2.set_xlabel('Top-$k$ MCI-Ranked Amino Acids', fontsize=9.5, fontweight='bold')
  ax2.set_ylabel('Test AM Score', fontsize=9.5, fontweight='bold')
  ax2.set_ylim(0.50, 1.03)
  ax2.set_title('(b) Rescue of Small-Sample Overfitting Cases', fontsize=10.5, fontweight='bold', pad=7)
  ax2.grid(True, linestyle='--', alpha=0.45, zorder=0)
  ax2.legend(loc='lower right', ncol=2, fontsize=7.2, frameon=True,
             facecolor='white', edgecolor='#D0D3D4', framealpha=0.95, columnspacing=0.9, handlelength=1.6)

  fig.tight_layout(w_pad=2.0)
  os.makedirs(os.path.dirname(out_path), exist_ok=True)
  fig.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.06)
  plt.close(fig)
  print(f'Saved {out_path}')


def plot_sp_benchmark_summary(sp_df, esmc_df, out_path):
  """
  Two-panel Swiss-Prot-only benchmark summary figure:
    (a) Per-pair test AM scores across all 24 pairs comparing Profile HMM, ESM-C 600M, and 3-OAAC SVM.
    (b) Across-pair distributions (individual pairs + mean ± s.d.) for all 7 Swiss-Prot-only models.
  """
  combined = pd.concat([
    sp_df[sp_df['Feature'].isin(CORE_ORDER)][['Pair', 'Feature', 'Test_Balanced_Accuracy']],
    esmc_df[['Pair', 'Feature', 'Test_Balanced_Accuracy']],
  ], ignore_index=True)
  piv = combined.pivot(index='Pair', columns='Feature', values='Test_Balanced_Accuracy')[SP_ALL_ORDER]

  # Order pairs top-to-bottom by worst score across {HMM, ESM-C, 3-OAAC} so challenging pairs stand out clearly
  sort_key = piv[['profile_hmm', 'esmc_600m', '3oaac']].min(axis=1).sort_values(ascending=True)
  ordered_pairs = list(sort_key.index)
  y_pos = np.arange(len(ordered_pairs))[::-1]

  fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(13.4, 5.55), gridspec_kw={'width_ratios': [1.36, 1.04]}
  )

  # Panel (a): Per-pair comparison dot-range plot (Profile HMM, ESM-C 600M, 3-OAAC)
  for y, pair in zip(y_pos, ordered_pairs):
    if y % 2 == 0:
      ax1.axhspan(y - 0.5, y + 0.5, color='#F4F6F7', zorder=0)
    vals = [piv.loc[pair, 'profile_hmm'], piv.loc[pair, 'esmc_600m'], piv.loc[pair, '3oaac']]
    ax1.plot([min(vals), max(vals)], [y, y], color='#BDC3C7', lw=1.4, zorder=1)
    ax1.scatter(piv.loc[pair, 'profile_hmm'], y, s=34, marker='o',
                color=FEAT_COLORS['profile_hmm'], edgecolor='white', lw=0.45, zorder=3)
    ax1.scatter(piv.loc[pair, 'esmc_600m'], y, s=32, marker='D',
                color=FEAT_COLORS['esmc_600m'], edgecolor='white', lw=0.45, zorder=4)
    ax1.scatter(piv.loc[pair, '3oaac'], y, s=36, marker='^',
                color=FEAT_COLORS['3oaac'], edgecolor='white', lw=0.45, zorder=5)

  ax1.set_yticks(y_pos)
  ax1.set_yticklabels([PAIR_LABELS[p] for p in ordered_pairs], fontsize=7.6)
  ax1.set_xlim(0.715, 1.02)
  ax1.set_ylim(-0.6, len(ordered_pairs) - 0.4)
  ax1.set_xlabel('Test AM Score (Balanced Accuracy)', fontsize=9.5, fontweight='bold')
  ax1.set_title('(a) Per-Pair Comparison on Swiss-Prot-Only (24 Pairs)', fontsize=10.5, fontweight='bold', pad=7)
  ax1.grid(axis='x', linestyle='--', alpha=0.45, zorder=1)

  hmm_m = float(piv['profile_hmm'].mean())
  esmc_m = float(piv['esmc_600m'].mean())
  o3_m = float(piv['3oaac'].mean())
  legend_a = [
    mlines.Line2D([], [], marker='o', color='none', markerfacecolor=FEAT_COLORS['profile_hmm'],
                  markeredgecolor='white', markersize=6.4, label=f'Profile HMM ({hmm_m:.3f})'),
    mlines.Line2D([], [], marker='D', color='none', markerfacecolor=FEAT_COLORS['esmc_600m'],
                  markeredgecolor='white', markersize=5.8, label=f'ESM-C 600M SVM ({esmc_m:.3f})'),
    mlines.Line2D([], [], marker='^', color='none', markerfacecolor=FEAT_COLORS['3oaac'],
                  markeredgecolor='white', markersize=6.5, label=f'3-OAAC SVM ({o3_m:.3f})'),
  ]
  ax1.legend(handles=legend_a, loc='lower left', fontsize=7.6, frameon=True,
             facecolor='white', edgecolor='#D0D3D4', framealpha=0.95)

  # Panel (b): All 7 Swiss-Prot-only models (individual pairs + mean ± s.d.)
  rng = np.random.default_rng(42)
  x_centers = np.arange(len(SP_ALL_ORDER))
  hmm_mean = float(piv['profile_hmm'].mean())

  for idx, feat in enumerate(SP_ALL_ORDER):
    color = FEAT_COLORS[feat]
    vals = piv[feat].to_numpy()
    m, sd = float(np.mean(vals)), float(np.std(vals))
    jit = rng.uniform(-0.14, 0.14, size=len(vals))
    ax2.scatter(x_centers[idx] + jit, vals, s=20, color=color, alpha=0.45, edgecolor='none', zorder=2)
    ax2.errorbar(x_centers[idx], m, yerr=sd, fmt='o', markersize=7.8,
                 markerfacecolor=color, markeredgecolor='white', markeredgewidth=0.7,
                 ecolor=color, elinewidth=1.9, capsize=4.0, zorder=4)
    text_color = FEAT_COLORS['profile_hmm'] if feat == 'profile_hmm' else (FEAT_COLORS['3oaac'] if feat == '3oaac' else '#333333')
    ax2.text(x_centers[idx], 1.045, f'{m:.3f}\nmin {vals.min():.2f}', ha='center', va='bottom',
             fontsize=6.9, color=text_color,
             fontweight='bold' if feat in ('profile_hmm', '3oaac') else 'normal')

  ax2.axhline(hmm_mean, color=FEAT_COLORS['profile_hmm'], linestyle='--', lw=1.0, alpha=0.65, zorder=1)
  ax2.set_xticks(x_centers)
  ax2.set_xticklabels([FEAT_LABELS[f] for f in SP_ALL_ORDER], rotation=22, ha='right', fontsize=8.4)
  ax2.set_ylim(0.56, 1.115)
  ax2.set_xlim(-0.55, len(SP_ALL_ORDER) - 0.45)
  ax2.set_ylabel('Test AM Score (Balanced Accuracy)', fontsize=9.5, fontweight='bold')
  ax2.set_title('(b) All 7 Models: Mean $\\pm$ s.d. Across 24 Pairs', fontsize=10.5, fontweight='bold', pad=7)
  ax2.grid(axis='y', linestyle='--', alpha=0.45, zorder=1)

  legend_b = [
    mlines.Line2D([], [], color=FEAT_COLORS['profile_hmm'], linestyle='--', lw=1.0,
                  label=f'Profile HMM mean ({hmm_mean:.3f})'),
  ]
  ax2.legend(handles=legend_b, loc='lower left', fontsize=7.6, frameon=True,
             facecolor='white', edgecolor='#D0D3D4', framealpha=0.95)

  fig.tight_layout(w_pad=2.0)
  os.makedirs(os.path.dirname(out_path), exist_ok=True)
  fig.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.06)
  plt.close(fig)
  print(f'Saved {out_path}')


def main():
  import argparse
  parser = argparse.ArgumentParser()
  parser.add_argument('--sp-dir', type=str, default=None, help='Optional v2 directory (e.g. saved_results/v2_sp_mm95)')
  parser.add_argument('--skip-dumbbell', action='store_true')
  args = parser.parse_args()

  setup_style()
  if args.sp_dir:
    sp_df = pd.concat([
      pd.read_csv(os.path.join(args.sp_dir, 'results_linear_svm.csv')),
      pd.read_csv(os.path.join(args.sp_dir, 'results_hmm.csv')),
    ], ignore_index=True)
    esmc_df = pd.read_csv(os.path.join(args.sp_dir, 'results_esmc.csv'))
    tk_df = pd.read_csv(os.path.join(args.sp_dir, 'topk_mci_results.csv'))
    full_df = None if args.skip_dumbbell else pd.read_csv(os.path.join(RESULTS_DIR, 'results.csv'))
  else:
    full_df = None if args.skip_dumbbell else pd.read_csv(os.path.join(RESULTS_DIR, 'results.csv'))
    sp_df = pd.read_csv(os.path.join(RESULTS_DIR, 'results_swissprot_only.csv'))
    esmc_df = pd.read_csv(os.path.join(RESULTS_DIR, 'results_esmc_swissprot_only.csv'))
    tk_df = pd.read_csv(os.path.join(RESULTS_DIR, 'topk_mci_results_swissprot_only.csv'))

  out_dir = os.path.join(args.sp_dir, 'figures') if args.sp_dir else os.path.join(RESULTS_DIR, 'figures')
  paper_fig_dir = os.path.join(BASE_DIR, 'paralog-paper', 'review_commons', 'Figures')
  os.makedirs(out_dir, exist_ok=True)

  fig1_name = 'full_vs_sp_drop_dumbbell.png'
  fig2_name = 'swissprot_topk_curves.png'
  fig3_name = 'swissprot_benchmark_summary.png'

  to_copy = [fig2_name, fig3_name]
  if not args.skip_dumbbell:
    plot_full_vs_sp_dumbbell(full_df, sp_df, os.path.join(out_dir, fig1_name))
    to_copy.insert(0, fig1_name)
  plot_topk_mci_curves(sp_df, tk_df, os.path.join(out_dir, fig2_name))
  plot_sp_benchmark_summary(sp_df, esmc_df, os.path.join(out_dir, fig3_name))

  # Copy to paper Figures directory when present (local authoring checkout)
  if os.path.isdir(paper_fig_dir):
    for fname in to_copy:
      src = os.path.join(out_dir, fname)
      dst = os.path.join(paper_fig_dir, fname)
      with open(src, 'rb') as f_in, open(dst, 'wb') as f_out:
        f_out.write(f_in.read())
    print(f'Copied to {dst}')


if __name__ == '__main__':
  main()
