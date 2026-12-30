import os
import sys
import glob
import time
import hashlib
import argparse
import warnings
import numpy as np
import pandas as pd
import torch

warnings.filterwarnings('ignore', category=DeprecationWarning)
from esm.models.esmc import ESMC


def seq_hash(seq):
  return hashlib.sha256(seq.encode('utf-8')).hexdigest()


def remap_legacy_esmc_sd(sd):
  """Map EvolutionaryScale/esmc-600m-2024-12 .pth keys to esm>=3.5 EsmcForMaskedLM keys."""
  out = {}
  for k, v in sd.items():
    if k.startswith('sequence_head.'):
      nk = k.replace('sequence_head.', 'lm_head.', 1)
    else:
      nk = 'esmc.' + k
      nk = nk.replace('.layernorm_qkv.0.', '.layernorm_qkv.layer_norm_')
      nk = nk.replace('.layernorm_qkv.1.', '.layernorm_qkv.')
      nk = nk.replace('.ffn.0.', '.ffn.layer_norm_')
      nk = nk.replace('.ffn.1.weight', '.ffn.fc1_weight')
      nk = nk.replace('.ffn.3.weight', '.ffn.fc2_weight')
    out[nk] = v
  return out


def collect_unique_sequences(splits_dir):
  files = sorted(glob.glob(os.path.join(splits_dir, '*_folds.csv')))
  if not files:
    raise FileNotFoundError(f'No *_folds.csv files found in {splits_dir}')
  seen = {}
  for f in files:
    df = pd.read_csv(f).dropna(subset=['Sequence'])
    for s in df['Sequence'].astype(str):
      h = seq_hash(s)
      if h not in seen:
        seen[h] = s
  items = sorted(seen.items(), key=lambda kv: len(kv[1]))
  print(f'Collected {len(items)} unique sequences from {len(files)} split files '
        f'(min={len(items[0][1])}, max={len(items[-1][1])})', flush=True)
  return items


def build_batches(items, max_tokens=8192, max_batch=32):
  batches = []
  cur = []
  for item in items:
    seq_len = len(item[1]) + 2
    if cur and (len(cur) >= max_batch or (len(cur) + 1) * seq_len > max_tokens):
      batches.append(cur)
      cur = []
    cur.append(item)
    if seq_len > max_tokens:
      batches.append(cur)
      cur = []
  if cur:
    batches.append(cur)
  return batches


def main():
  parser = argparse.ArgumentParser(description='Extract mean-pooled ESM-C 600M embeddings for Swiss-Prot-only splits')
  parser.add_argument('--weights', type=str, default='models/esmc-600m-2024-12/data/weights/esmc_600m_2024_12_v0.pth')
  parser.add_argument('--splits-dir', type=str, default='datasets/swissprot_splits')
  parser.add_argument('--out-dir', type=str, default='saved_embeddings')
  parser.add_argument('--tag', type=str, default='swissprot', help='Output filename tag: esmc_600m_{tag}.npz')
  parser.add_argument('--max-tokens', type=int, default=8192)
  parser.add_argument('--max-batch', type=int, default=32)
  parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
  args = parser.parse_args()

  os.makedirs(args.out_dir, exist_ok=True)
  if not os.path.exists(args.weights):
    raise FileNotFoundError(f'Weights file not found: {args.weights}')

  items = collect_unique_sequences(args.splits_dir)

  t0 = time.time()
  print(f'Loading ESM-C 600M from {args.weights} onto {args.device}...', flush=True)
  model = ESMC(d_model=1152, n_heads=18, n_layers=36, use_flash_attn=False)
  sd = torch.load(args.weights, map_location='cpu')
  remapped = remap_legacy_esmc_sd(sd)
  model.load_state_dict(remapped, strict=True)
  del sd, remapped
  model = model.to(device=args.device, dtype=torch.bfloat16 if args.device.startswith('cuda') else torch.float32)
  model.eval()
  print(f'Model loaded strictly (368/368 tensors) in {time.time() - t0:.1f}s', flush=True)

  tokenizer = model.tokenizer
  pad_id = tokenizer.pad_token_id
  bos_id = tokenizer.cls_token_id
  eos_id = tokenizer.eos_token_id
  print(f'Tokenizer special IDs: pad={pad_id}, bos={bos_id}, eos={eos_id}', flush=True)

  batches = build_batches(items, max_tokens=args.max_tokens, max_batch=args.max_batch)
  print(f'Running inference across {len(batches)} length-sorted batches...', flush=True)

  n_total = len(items)
  emb_all = np.zeros((n_total, 1152), dtype=np.float32)
  meta_rows = []
  cursor = 0
  t_inf = time.time()

  with torch.inference_mode():
    for bi, batch in enumerate(batches):
      seqs = [s for _, s in batch]
      # Tokenize with BOS/EOS and right-pad to max length in batch
      enc = [tokenizer.encode(s, add_special_tokens=True) for s in seqs]
      # Sanity-check exact length on first batch
      if bi == 0:
        assert enc[0][0] == bos_id and enc[0][-1] == eos_id, f'Unexpected special tokens: {enc[0][:3]} ... {enc[0][-3:]}'
      max_l = max(len(x) for x in enc)
      input_ids = torch.full((len(enc), max_l), pad_id, dtype=torch.long, device=args.device)
      attn_mask = torch.zeros((len(enc), max_l), dtype=torch.bool, device=args.device)
      for i, toks in enumerate(enc):
        input_ids[i, :len(toks)] = torch.tensor(toks, dtype=torch.long, device=args.device)
        attn_mask[i, :len(toks)] = True

      if hasattr(model, 'esmc'):
        out = model.esmc(input_ids=input_ids, attention_mask=attn_mask)
      else:
        out = model(sequence_tokens=input_ids, sequence_id=attn_mask)
      # Support both EsmcForMaskedLM wrapper and direct ESMC output formats
      if hasattr(out, 'last_hidden_state'):
        hidden = out.last_hidden_state
      elif hasattr(out, 'embeddings'):
        hidden = out.embeddings
      elif isinstance(out, tuple):
        hidden = out[0]
      else:
        raise RuntimeError(f'Unexpected output type: {type(out)} / {dir(out)}')

      # Mean-pool over residue tokens ONLY (indices 1 .. len(toks)-2, excluding BOS & EOS & pad)
      for i, ((h, s), toks) in enumerate(zip(batch, enc)):
        vec = hidden[i, 1:len(toks) - 1, :].float().mean(dim=0).cpu().numpy()
        if not np.isfinite(vec).all():
          raise ValueError(f'Non-finite embedding for seq len={len(s)}, hash={h[:10]}')
        emb_all[cursor] = vec
        meta_rows.append({'seq_hash': h, 'row_idx': cursor, 'length': len(s)})
        cursor += 1

      if (bi + 1) % 25 == 0 or (bi + 1) == len(batches):
        el = time.time() - t_inf
        rate = cursor / max(el, 1e-6)
        eta = (n_total - cursor) / max(rate, 1e-6)
        print(f'  batch {bi + 1:4d}/{len(batches)} | {cursor:4d}/{n_total} seqs | {rate:5.1f} seq/s | elapsed {el:5.1f}s | ETA {eta:5.1f}s', flush=True)

  assert cursor == n_total
  npz_path = os.path.join(args.out_dir, f'esmc_600m_{args.tag}.npz')
  idx_path = os.path.join(args.out_dir, f'esmc_600m_{args.tag}_index.csv')
  np.savez_compressed(npz_path, embeddings=emb_all)
  pd.DataFrame(meta_rows).to_csv(idx_path, index=False)
  print(f'Saved {npz_path} ({os.path.getsize(npz_path) / 1e6:.2f} MB) and {idx_path}')
  print(f'Embedding stats: shape={emb_all.shape}, mean={emb_all.mean():.5f}, std={emb_all.std():.5f}, norm_mean={np.linalg.norm(emb_all, axis=1).mean():.4f}')


if __name__ == '__main__':
  main()
