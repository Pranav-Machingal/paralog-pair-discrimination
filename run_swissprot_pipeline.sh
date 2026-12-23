#!/bin/bash
set -e

export PYTHONUNBUFFERED=1
export PYTHONPATH="$(pwd):$PYTHONPATH"

# Dynamically resolve python interpreter without hardcoded paths
if [ -n "$CONDA_PREFIX" ] && [[ "$CONDA_PREFIX" == */envs/afs* ]] && [ -x "$CONDA_PREFIX/bin/python" ]; then
  PYTHON="$CONDA_PREFIX/bin/python -u"
elif command -v conda &> /dev/null && [ -x "$(conda info --base 2>/dev/null)/envs/afs/bin/python" ]; then
  PYTHON="$(conda info --base)/envs/afs/bin/python -u"
elif [ -n "$CONDA_PREFIX" ] && [ -x "$CONDA_PREFIX/bin/python" ]; then
  PYTHON="$CONDA_PREFIX/bin/python -u"
elif command -v python &> /dev/null; then
  PYTHON="python -u"
elif command -v python3 &> /dev/null; then
  PYTHON="python3 -u"
fi

# Ensure bin directory of active python is on PATH for clustalo and hmmer
PY_EXEC=$(echo "$PYTHON" | awk '{print $1}')
PY_BIN="$(dirname "$PY_EXEC")"
if [ -d "$PY_BIN" ]; then
  export PATH="$PY_BIN:$PATH"
fi

REDO_FLAG=""
PAIR_FLAG=""
DEVICE_FLAG=""
GPU_MIN_N_FLAG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --redo|-r)
      REDO_FLAG="--redo"
      shift
      ;;
    --gpu|-g)
      DEVICE_FLAG="--device auto"
      shift
      ;;
    --device)
      DEVICE_FLAG="--device $2"
      shift 2
      ;;
    --gpu-min-n)
      GPU_MIN_N_FLAG="--gpu-min-n $2"
      shift 2
      ;;
    --species|-s)
      # No-op: species-disjoint is now the default and only mode
      shift
      ;;
    --pair|-p)
      PAIR_FLAG="--pair $2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1"
      echo "Usage: ./run_swissprot_pipeline.sh [--redo|-r] [--gpu|-g] [--device auto|cpu|gpu] [--gpu-min-n <int>] [--pair <pair_name>]"
      exit 1
      ;;
  esac
done

LOGFILE="run_swissprot_pipeline.log"

echo "==========================================================" | tee -a "$LOGFILE"
echo "Starting Dedicated Swiss-Prot Pipeline (5-fold species-disjoint): $(date)" | tee -a "$LOGFILE"
if [ -n "$REDO_FLAG" ]; then
  echo "Mode: Force Recomputation (--redo)" | tee -a "$LOGFILE"
else
  echo "Mode: Normal (skipping already computed tasks)" | tee -a "$LOGFILE"
fi
if [ -n "$DEVICE_FLAG" ]; then
  echo "Hardware Device: $DEVICE_FLAG $GPU_MIN_N_FLAG" | tee -a "$LOGFILE"
fi
if [ -n "$PAIR_FLAG" ]; then
  echo "Target: $PAIR_FLAG" | tee -a "$LOGFILE"
fi
echo "==========================================================" | tee -a "$LOGFILE"

echo "=== Step 1: Generating 5-Fold Strict Species-Disjoint Splits on Swiss-Prot Data ===" | tee -a "$LOGFILE"
$PYTHON scripts/create_swissprot_splits.py $PAIR_FLAG 2>&1 | tee -a "$LOGFILE"

echo "=== Step 2: Training Models on Swiss-Prot Species-Disjoint Splits (5 Folds, Protocol A) ===" | tee -a "$LOGFILE"
$PYTHON scripts/train_swissprot_models.py --features profile_hmm aac 2oaac 3oaac dpc tpc $REDO_FLAG $DEVICE_FLAG $GPU_MIN_N_FLAG $PAIR_FLAG 2>&1 | tee -a "$LOGFILE"

echo "=== Step 3: Per-Fold Feature Importance Scoring (JAX MCI & SV for AAC, 2-OAAC, DPC, 3-OAAC, TPC) ===" | tee -a "$LOGFILE"
$PYTHON scripts/compute_feature_scores.py --dataset-mode swissprot --per-fold --features aac 2oaac dpc 3oaac tpc --backend jax --permutations 500 --seed 42 $REDO_FLAG $PAIR_FLAG 2>&1 | tee -a "$LOGFILE"

echo "=== Step 4: Per-Fold Top-K Classification (Top-3, 5, 7, 10 for AAC, 2-OAAC, DPC, 3-OAAC, TPC) ===" | tee -a "$LOGFILE"
$PYTHON scripts/train_topk.py --dataset-mode swissprot --features aac 2oaac dpc 3oaac tpc --k 3 5 7 10 --metric mci --seed 42 $REDO_FLAG $PAIR_FLAG 2>&1 | tee -a "$LOGFILE"
$PYTHON scripts/train_topk.py --dataset-mode swissprot --features aac 2oaac dpc 3oaac tpc --k 3 5 7 10 --metric sv --seed 42 $REDO_FLAG $PAIR_FLAG 2>&1 | tee -a "$LOGFILE"

RESULTS_OUT="saved_results/results_swissprot_only.csv, feature_importance_scores_swissprot_only.csv, topk_{mci,sv}_results_swissprot_only.csv"
MODELS_OUT="saved_classifiers_swissprot/, saved_classifiers_hmm_swissprot/, and saved_classifiers_topk_swissprot/"

echo "==========================================================" | tee -a "$LOGFILE"
echo "Swiss-Prot Pipeline Completed Successfully: $(date)" | tee -a "$LOGFILE"
echo "Results saved in: $RESULTS_OUT" | tee -a "$LOGFILE"
echo "Classifiers saved in: $MODELS_OUT" | tee -a "$LOGFILE"
echo "==========================================================" | tee -a "$LOGFILE"
