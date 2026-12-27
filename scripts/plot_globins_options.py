import os
import sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

OUT_DIR = 'paralog-paper/review_commons/Figures'
os.makedirs(OUT_DIR, exist_ok=True)

# Okabe-Ito palette matching Figures 1-6
COL_K = '#0072B2'      # Blue for Lysine (K)
COL_E = '#D55E00'      # Vermilion for Glutamate (E)
COL_OTHER = '#ECEFF1'  # Soft slate-grey for non-K/E contact residues
COL_OTHER_TXT = '#4A5568'
COL_MB = '#0072B2'     # Myoglobin bar color
COL_HB = '#94A3B8'     # Hemoglobin bar color
COL_LINE = '#CBD5E1'

# Exact sequence alignments transcribed from globin_contacts_mb_hba.png and globin_contacts_mb_hbb.png
# (Verified by exact block length assertions below!)
HBA_BLOCKS = [
  (
    1, 'GLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETL',
    1, 'VLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTK',
    # 0-based yellow columns in this block: IR/ER, KGH/LSF, E/T
    [29, 30, 33, 34, 35, 37],
  ),
  (
    41, 'EKFDRFKHLKSEDEMKASEDLKKHGATVLTALGGILKKKG',
    41, 'TYFPHFDL------SHGSAQVKGHGKKVADALTNAVAHVD',
    [0, 1],
  ),
  (
    81, 'HHEAEIKPLAQSHATKHKIPVKYLEFISEAIIQVLQSKHP',
    75, 'DMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLP',
    [17, 18, 19, 20, 21, 28, 32, 35, 36, 37, 39],
  ),
  (
    121, 'GDFGADAQGAMNKALELFRKDMASNYK',
    115, 'AEFTPAVHASLDKFLASVSTVLTSKYR',
    [2, 3, 4, 7, 8, 11, 25],
  ),
]

HBB_BLOCKS = [
  (
    1, 'GLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETL',
    1, 'HLTPEEKSAVTALWGKV--NVDEVGGEALGRLLVVYPWTQ',
    [30, 33, 34, 35, 36, 37, 39],
  ),
  (
    41, 'EKFDRFKHLKSEDEMKASEDLKKHGATVLTALGGILKKKG',
    39, 'RFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLD',
    [0, 15],
  ),
  (
    81, 'HHEAEIKPLAQSHATKHKIPVKYLEFISEAIIQVLQSKHP',
    79, 'NLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFG',
    [17, 19, 22, 28, 35, 36, 39],
  ),
  (
    121, 'GDFGADAQGAMNKALELFRKDMASNYK',
    119, 'KEFTPPVQAAYQKVVAGVANALAHKYH',
    [0, 2, 3, 4, 5, 7, 8, 11],
  ),
]


def extract_contacts(blocks, expected_mb_end, expected_hb_end):
  sites = []
  mb_pos = 0
  hb_pos = 0
  for mb_start, mb_seq, hb_start, hb_seq, ycols in blocks:
    assert len(mb_seq) == len(hb_seq), f'Length mismatch: {len(mb_seq)} vs {len(hb_seq)}'
    assert mb_pos + 1 == mb_start, f'Mb start mismatch: {mb_pos + 1} vs {mb_start}'
    assert hb_pos + 1 == hb_start, f'Hb start mismatch: {hb_pos + 1} vs {hb_start}'
    for i in range(len(mb_seq)):
      if mb_seq[i] != '-':
        mb_pos += 1
      if hb_seq[i] != '-':
        hb_pos += 1
      if i in ycols:
        assert mb_seq[i] != '-' and hb_seq[i] != '-', f'Gap at contact col {i}'
        sites.append((mb_pos, mb_seq[i], hb_pos, hb_seq[i]))
  assert mb_pos == expected_mb_end, f'Mb end {mb_pos} != {expected_mb_end}'
  assert hb_pos == expected_hb_end, f'Hb end {hb_pos} != {expected_hb_end}'
  return sites


def verify_against_png(png_path, blocks):
  """Sanity-check exact count of yellow contiguous column runs vs source PNG."""
  im = np.array(Image.open(png_path).convert('RGB'))
  yellow = (im[:, :, 0] > 230) & (im[:, :, 1] > 230) & (im[:, :, 2] < 80)
  x0 = int(im.shape[1] * 0.35)
  # Group horizontal bands separated by >= 18px white gap (4 blocks -> 4 top+bottom bands)
  y_rows = yellow[:, x0:].sum(axis=1) > 10
  raw_bands = []
  in_b, s = False, 0
  for r, flag in enumerate(y_rows):
    if flag and not in_b:
      in_b, s = True, r
    elif not flag and in_b:
      in_b = False
      if r - s > 4:
        raw_bands.append((s, r))
  if in_b and len(y_rows) - s > 4:
    raw_bands.append((s, len(y_rows)))
  # Merge sub-bands separated by <= 18 px (yellow highlights touching within same block)
  merged = []
  for b in raw_bands:
    if merged and b[0] - merged[-1][1] <= 18:
      merged[-1] = (merged[-1][0], b[1])
    else:
      merged.append(b)
  expected_runs = []
  for _, _, _, _, ycols in blocks:
    runs, prev = 0, -99
    for c in sorted(ycols):
      if c != prev + 1:
        runs += 1
      prev = c
    expected_runs.append(runs)
  actual_runs = []
  for r0, r1 in merged:
    col_mask = yellow[r0:r1, x0:].any(axis=0)
    runs, in_r, rs = 0, False, 0
    for c, flag in enumerate(col_mask):
      if flag and not in_r:
        in_r, rs = True, c
      elif not flag and in_r:
        in_r = False
        if c - rs > 2:
          runs += 1
    if in_r and len(col_mask) - rs > 2:
      runs += 1
    actual_runs.append(runs)
  print(f'PNG verify {os.path.basename(png_path)}: blocks={len(merged)} expected_runs={expected_runs} actual_runs={actual_runs}')
  assert len(merged) == 4 and expected_runs == actual_runs, f'Run mismatch in {png_path}!'


def draw_strip(ax, sites, mb_label, hb_label, title):
  n = len(sites)
  cell_w = 0.86
  cell_h = 0.82
  gap_y = 0.30

  # Subtle dashed vertical box where Mb has K/E and Hb does not
  for idx, (mp, ma, hp, ha) in enumerate(sites):
    if ma in ('K', 'E') and ha not in ('K', 'E'):
      ax.add_patch(FancyBboxPatch(
        (idx - 0.48, -0.09), 0.96, 2 * cell_h + gap_y + 0.18,
        boxstyle='round,pad=0.0,rounding_size=0.10',
        facecolor='#F8FAFC', edgecolor='#CBD5E1', linewidth=0.75, linestyle='--', zorder=0
      ))

  for row_y, is_mb in [(cell_h + gap_y, True), (0.0, False)]:
    for idx, (mp, ma, hp, ha) in enumerate(sites):
      aa = ma if is_mb else ha
      pos = mp if is_mb else hp
      if aa == 'K':
        fc, ec, tc, fw = COL_K, COL_K, 'white', 'bold'
      elif aa == 'E':
        fc, ec, tc, fw = COL_E, COL_E, 'white', 'bold'
      else:
        fc, ec, tc, fw = COL_OTHER, '#CFD8DC', COL_OTHER_TXT, 'normal'
      ax.add_patch(FancyBboxPatch(
        (idx - cell_w / 2, row_y), cell_w, cell_h,
        boxstyle='round,pad=0.0,rounding_size=0.12',
        facecolor=fc, edgecolor=ec, linewidth=0.7, zorder=2
      ))
      ax.text(
        idx, row_y + cell_h / 2, aa,
        ha='center', va='center', fontsize=9.4, fontweight=fw, color=tc, zorder=3
      )
      num_y = row_y + cell_h + 0.22 if is_mb else row_y - 0.22
      ax.text(
        idx, num_y, str(pos),
        ha='center', va='center', fontsize=6.0,
        color='#334155' if aa in ('K', 'E') else '#94A3B8',
        fontweight='bold' if aa in ('K', 'E') else 'normal'
      )

  ax.text(-0.72, cell_h + gap_y + cell_h / 2, mb_label, ha='right', va='center', fontsize=8.8, fontweight='bold', color='#1E293B')
  ax.text(-0.72, cell_h / 2, hb_label, ha='right', va='center', fontsize=8.8, fontweight='bold', color='#475569')

  ax.set_xlim(-0.62, n - 0.38)
  ax.set_ylim(-0.46, 2 * cell_h + gap_y + 0.46)
  ax.set_aspect('equal', adjustable='box')
  ax.axis('off')
  ax.set_title(title, loc='left', fontsize=10.2, fontweight='bold', color='#0F172A', pad=10)


def add_left_legend(ax_ref, fig):
  handles = [
    Patch(facecolor=COL_K, edgecolor=COL_K, label='Lysine (K) — #1 overall / #1 in AFS(Mb)'),
    Patch(facecolor=COL_E, edgecolor=COL_E, label='Glutamate (E) — #3 overall / #2 in AFS(Mb)'),
    Patch(facecolor=COL_OTHER, edgecolor='#CFD8DC', label='Other residue at tetramer contact site'),
    Patch(facecolor='#F8FAFC', edgecolor='#CBD5E1', linestyle='--', label='Mb has K/E, Hb does not'),
  ]
  bbox = ax_ref.get_position()
  fig.legend(
    handles=handles, loc='lower left',
    bbox_to_anchor=(bbox.x0 - 0.085, bbox.y1 + 0.075),
    ncol=2, frameon=False, fontsize=8.4, handlelength=1.45,
    columnspacing=1.8, labelspacing=0.45, borderaxespad=0.0
  )


def draw_counts(ax, sites, mb_short, hb_short, title):
  k_mb = sum(ma == 'K' for _, ma, _, _ in sites)
  e_mb = sum(ma == 'E' for _, ma, _, _ in sites)
  k_hb = sum(ha == 'K' for _, _, _, ha in sites)
  e_hb = sum(ha == 'E' for _, _, _, ha in sites)
  x = np.arange(3)
  w = 0.34
  vals_mb = [k_mb, e_mb, k_mb + e_mb]
  vals_hb = [k_hb, e_hb, k_hb + e_hb]
  b1 = ax.bar(x - w / 2, vals_mb, w, color=COL_MB, label=mb_short, zorder=3)
  b2 = ax.bar(x + w / 2, vals_hb, w, color=COL_HB, label=hb_short, zorder=3)
  for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.18, f'{int(h)}', ha='center', va='bottom', fontsize=8.0, fontweight='bold', color='#1E293B')
  ax.set_xticks(x)
  ax.set_xticklabels(['K', 'E', 'K + E'], fontsize=8.5, fontweight='bold')
  ax.set_ylabel('Count at contacts', fontsize=8.0, color='#334155')
  ax.set_ylim(0, max(vals_mb) + 1.8)
  ax.grid(axis='y', color='#E2E8F0', linewidth=0.7, zorder=0)
  ax.spines['top'].set_visible(False)
  ax.spines['right'].set_visible(False)
  ax.spines['left'].set_color('#94A3B8')
  ax.spines['bottom'].set_color('#94A3B8')
  ax.tick_params(axis='y', labelsize=7.5, colors='#334155')
  ax.legend(frameon=False, fontsize=7.2, loc='upper left', handlelength=1.0)
  ax.set_title(title, fontsize=8.8, fontweight='bold', color='#0F172A', pad=6)


def crop_3d(png_path):
  im = Image.open(png_path).convert('RGBA')
  # Composite on white background and trim whitespace tightly
  bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
  comp = Image.alpha_composite(bg, im).convert('RGB')
  arr = np.array(comp)
  mask = (arr < 248).any(axis=2)
  ys, xs = np.where(mask)
  pad = 16
  y0, y1 = max(0, ys.min() - pad), min(arr.shape[0], ys.max() + pad)
  x0, x1 = max(0, xs.min() - pad), min(arr.shape[1], xs.max() + pad)
  return comp.crop((x0, y0, x1, y1))


def main():
  verify_against_png('paralog-paper/review_commons/Figures/globin_contacts_mb_hba.png', HBA_BLOCKS)
  verify_against_png('paralog-paper/review_commons/Figures/globin_contacts_mb_hbb.png', HBB_BLOCKS)

  hba_sites = extract_contacts(HBA_BLOCKS, 147, 141)
  hbb_sites = extract_contacts(HBB_BLOCKS, 147, 145)
  print(f'Hb-alpha: {len(hba_sites)} sites | Mb K={sum(s[1]=="K" for s in hba_sites)}, E={sum(s[1]=="E" for s in hba_sites)} | HbA K={sum(s[3]=="K" for s in hba_sites)}, E={sum(s[3]=="E" for s in hba_sites)}')
  print(f'Hb-beta : {len(hbb_sites)} sites | Mb K={sum(s[1]=="K" for s in hbb_sites)}, E={sum(s[1]=="E" for s in hbb_sites)} | HbB K={sum(s[3]=="K" for s in hbb_sites)}, E={sum(s[3]=="E" for s in hbb_sites)}')

  # ---------------- Option A: Contact-site strip + Count bar chart ----------------
  fig = plt.figure(figsize=(11.4, 4.35), dpi=300, facecolor='white')
  gs = fig.add_gridspec(2, 2, width_ratios=[4.35, 1.15], height_ratios=[1, 1], wspace=0.14, hspace=0.34, left=0.125, right=0.985, top=0.77, bottom=0.085)

  ax_sa = fig.add_subplot(gs[0, 0])
  ax_ba = fig.add_subplot(gs[0, 1])
  ax_sb = fig.add_subplot(gs[1, 0])
  ax_bb = fig.add_subplot(gs[1, 1])

  draw_strip(ax_sa, hba_sites, 'Mb (3RGK.A)', 'Hb-$\\alpha$ (1HHO.A)',
             f'(a) Aligned hemoglobin-$\\alpha$ tetramer contact sites ($n = {len(hba_sites)}$)')
  draw_counts(ax_ba, hba_sites, 'Myoglobin', 'Hb-$\\alpha$', 'Residues (8 vs. 1)')

  draw_strip(ax_sb, hbb_sites, 'Mb (3RGK.A)', 'Hb-$\\beta$ (1HHO.B)',
             f'(b) Aligned hemoglobin-$\\beta$ tetramer contact sites ($n = {len(hbb_sites)}$)')
  draw_counts(ax_bb, hbb_sites, 'Myoglobin', 'Hb-$\\beta$', 'Residues (6 vs. 1)')
  add_left_legend(ax_sa, fig)

  out_a = os.path.join(OUT_DIR, 'globins_option_a.png')
  fig.savefig(out_a, dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.08)
  plt.close(fig)
  print('Saved', out_a)

  # ---------------- Option B: Strip + Count bar chart + Cleaned 3D inset ----------------
  fig = plt.figure(figsize=(12.8, 4.55), dpi=300, facecolor='white')
  gs_left = fig.add_gridspec(2, 1, hspace=0.34, left=0.115, right=0.635, top=0.76, bottom=0.085)
  gs_right = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.38], wspace=0.14, hspace=0.40, left=0.68, right=0.985, top=0.92, bottom=0.085)

  ax_sa = fig.add_subplot(gs_left[0, 0])
  ax_sb = fig.add_subplot(gs_left[1, 0])
  ax_ba = fig.add_subplot(gs_right[0, 0])
  ax_3a = fig.add_subplot(gs_right[0, 1])
  ax_bb = fig.add_subplot(gs_right[1, 0])
  ax_3b = fig.add_subplot(gs_right[1, 1])

  draw_strip(ax_sa, hba_sites, 'Mb (3RGK.A)', 'Hb-$\\alpha$ (1HHO.A)',
             f'(a) Aligned hemoglobin-$\\alpha$ tetramer contact sites ($n = {len(hba_sites)}$)')
  draw_counts(ax_ba, hba_sites, 'Myoglobin', 'Hb-$\\alpha$', 'Counts (8 vs. 1)')

  img_3a = crop_3d('paralog-paper/Figures/misc/3RGK-1HHO-mb-hba.png')
  ax_3a.imshow(img_3a)
  ax_3a.axis('off')
  ax_3a.set_title('3RGK (brown) / 1HHO.A (blue)', fontsize=7.6, fontweight='bold', color='#334155', pad=4)

  draw_strip(ax_sb, hbb_sites, 'Mb (3RGK.A)', 'Hb-$\\beta$ (1HHO.B)',
             f'(b) Aligned hemoglobin-$\\beta$ tetramer contact sites ($n = {len(hbb_sites)}$)')
  draw_counts(ax_bb, hbb_sites, 'Myoglobin', 'Hb-$\\beta$', 'Counts (6 vs. 1)')

  img_3b = crop_3d('paralog-paper/Figures/misc/3RGK-1HHO-mb-hbb.png')
  ax_3b.imshow(img_3b)
  ax_3b.axis('off')
  ax_3b.set_title('3RGK (brown) / 1HHO.B (grey)', fontsize=7.6, fontweight='bold', color='#334155', pad=4)

  add_left_legend(ax_sa, fig)
  # Center caption neatly beneath the right 3D column
  b3 = ax_3b.get_position()
  fig.text((b3.x0 + b3.x1) / 2, 0.025, 'Green outline: Hb tetramer contact residues', ha='center', va='center', fontsize=6.9, color='#475569')

  out_b = os.path.join(OUT_DIR, 'globins_option_b.png')
  fig.savefig(out_b, dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.08)
  plt.close(fig)
  print('Saved', out_b)


if __name__ == '__main__':
  main()
