"""MMseqs2-based exhaustive pairwise sequence identity scoring utilities."""

import os
import shutil
import subprocess
import sys
import tempfile
import numpy as np


def resolve_mmseqs_bin():
  """Returns the path to the mmseqs executable, raising FileNotFoundError if absent."""
  candidates = [os.path.join(sys.prefix, 'bin', 'mmseqs')]
  conda_prefix = os.environ.get('CONDA_PREFIX')
  if conda_prefix:
    candidates.append(os.path.join(conda_prefix, 'bin', 'mmseqs'))
  for path in candidates:
    if os.path.isfile(path) and os.access(path, os.X_OK):
      return path
  found = shutil.which('mmseqs')
  if found:
    return found
  raise FileNotFoundError("Could not locate executable 'mmseqs' in current Python environment or PATH.")


def subsample_sequences(seqs, max_seqs=500, seed=42):
  """Deterministically subsamples up to max_seqs sequences while preserving order."""
  clean = [str(s).strip() for s in seqs if isinstance(s, str) and len(s.strip()) > 0]
  if max_seqs is None or len(clean) <= max_seqs:
    return clean
  rng = np.random.default_rng(seed)
  indices = sorted(rng.choice(len(clean), size=max_seqs, replace=False).tolist())
  return [clean[i] for i in indices]


def _write_fasta(seqs, path):
  with open(path, 'w') as fh:
    for idx, seq in enumerate(seqs):
      fh.write(f">seq_{idx}\n{seq}\n")


def _write_prefilter_tsv(n1, n2, within_class, path, chunk_size=100000):
  """Writes explicit (query_id, target_id, dummy_score) lines to bypass k-mer dropout."""
  buf = []
  with open(path, 'w') as fh:
    for i in range(n1):
      j_start = i + 1 if within_class else 0
      for j in range(j_start, n2):
        buf.append(f"{i}\t{j}\t0\n")
        if len(buf) >= chunk_size:
          fh.writelines(buf)
          buf.clear()
    if buf:
      fh.writelines(buf)


def compute_mmseqs_pairwise_identity(seqs1, seqs2=None, seq_id_mode=2, threads=16):
  """
  Computes exhaustive pairwise sequence identity scores using MMseqs2 align,
  bypassing k-mer prefiltering so even divergent paralog pairs are aligned.

  Parameters:
    seqs1: list of amino acid sequences for class 1.
    seqs2: optional list of sequences for class 2; if None, computes upper-triangle
           within-class pairs (0 <= i < j < len(seqs1)).
    seq_id_mode: 0 (alignment length), 1 (shorter sequence), or 2 (longer sequence).
    threads: number of CPU threads passed to MMseqs2.

  Returns:
    np.ndarray of float32 sequence identity fractions in [0.0, 1.0].
  """
  within_class = seqs2 is None
  seqs_q = [str(s).strip() for s in seqs1 if isinstance(s, str) and len(s.strip()) > 0]
  n1 = len(seqs_q)
  if within_class:
    if n1 < 2:
      return np.array([], dtype=np.float32)
    n2 = n1
    total_pairs = n1 * (n1 - 1) // 2
  else:
    seqs_t = [str(s).strip() for s in seqs2 if isinstance(s, str) and len(s.strip()) > 0]
    n2 = len(seqs_t)
    if n1 == 0 or n2 == 0:
      return np.array([], dtype=np.float32)
    total_pairs = n1 * n2

  mmseqs_bin = resolve_mmseqs_bin()
  scores = np.zeros(total_pairs, dtype=np.float32)

  with tempfile.TemporaryDirectory() as tmp_dir:
    fa1 = os.path.join(tmp_dir, 'q.fasta')
    qdb = os.path.join(tmp_dir, 'qdb')
    _write_fasta(seqs_q, fa1)
    subprocess.run([mmseqs_bin, 'createdb', fa1, qdb, '-v', '0'], check=True)

    if within_class:
      tdb = qdb
    else:
      fa2 = os.path.join(tmp_dir, 't.fasta')
      tdb = os.path.join(tmp_dir, 'tdb')
      _write_fasta(seqs_t, fa2)
      subprocess.run([mmseqs_bin, 'createdb', fa2, tdb, '-v', '0'], check=True)

    pref_tsv = os.path.join(tmp_dir, 'pref.tsv')
    pref_db = os.path.join(tmp_dir, 'prefdb')
    aln_db = os.path.join(tmp_dir, 'alndb')
    out_tsv = os.path.join(tmp_dir, 'out.tsv')

    _write_prefilter_tsv(n1, n2, within_class, pref_tsv)
    subprocess.run([mmseqs_bin, 'tsv2db', pref_tsv, pref_db, '--output-dbtype', '7', '-v', '0'], check=True)
    subprocess.run([
      mmseqs_bin, 'align', qdb, tdb, pref_db, aln_db,
      '-e', '1e9',
      '--alignment-mode', '3',
      '--seq-id-mode', str(seq_id_mode),
      '--threads', str(threads),
      '-v', '0',
    ], check=True)
    subprocess.run([
      mmseqs_bin, 'convertalis', qdb, tdb, aln_db, out_tsv,
      '--format-output', 'query,target,fident',
      '--threads', str(threads),
      '-v', '0',
    ], check=True)

    if os.path.exists(out_tsv) and os.path.getsize(out_tsv) > 0:
      with open(out_tsv, 'r') as fh:
        for line in fh:
          parts = line.rstrip('\n').split('\t')
          if len(parts) < 3:
            continue
          i = int(parts[0].split('_', 1)[1])
          j = int(parts[1].split('_', 1)[1])
          val = float(parts[2])
          if within_class:
            # mmseqs createdb permutes internal numeric IDs; canonicalize unordered FASTA IDs
            if i == j:
              continue
            if i > j:
              i, j = j, i
            idx = i * n1 - (i * (i + 1)) // 2 + (j - i - 1)
          else:
            idx = i * n2 + j
          if val > scores[idx]:
            scores[idx] = val

  return np.clip(scores, 0.0, 1.0)
