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

# Ensure bin directory of active python is on PATH for mmseqs, clustalo, hmmer
PY_EXEC=$(echo "$PYTHON" | awk '{print $1}')
PY_BIN="$(dirname "$PY_EXEC")"
if [ -d "$PY_BIN" ]; then
  export PATH="$PY_BIN:$PATH"
fi

REDO_FLAG=""
PAIR_FLAG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --redo|-r)
      REDO_FLAG="--redo"
      shift
      ;;
    --pair|-p)
      PAIR_FLAG="--pair $2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1"
      echo "Usage: ./run_pipeline.sh [--redo|-r] [--pair <pair_name>]"
      exit 1
      ;;
  esac
done

LOGFILE="run_pipeline.log"

echo "==========================================================" | tee -a "$LOGFILE"
echo "Starting Paralog Benchmark Pipeline: $(date)" | tee -a "$LOGFILE"
if [ -n "$REDO_FLAG" ]; then
  echo "Mode: Force Recomputation (--redo)" | tee -a "$LOGFILE"
else
  echo "Mode: Normal (skipping already computed tasks)" | tee -a "$LOGFILE"
fi
if [ -n "$PAIR_FLAG" ]; then
  echo "Target: $PAIR_FLAG" | tee -a "$LOGFILE"
fi
echo "==========================================================" | tee -a "$LOGFILE"

# Step 1: Profile HMM Baseline
echo "=== Step 1: Profile HMM Baseline (HMMER3, Protocol A) ===" | tee -a "$LOGFILE"
$PYTHON scripts/run_hmm.py --cv --threads 16 --seed 42 $REDO_FLAG $PAIR_FLAG 2>&1 | tee -a "$LOGFILE"

# Step 2: SVM Model Training (with coarse-to-fine C and alpha grid search)
echo "=== Step 2: Training SVM Models across 5-Fold Species-Disjoint CV (Protocol A) ===" | tee -a "$LOGFILE"
$PYTHON scripts/train_models.py --cv --seed 42 $REDO_FLAG $PAIR_FLAG 2>&1 | tee -a "$LOGFILE"

# Step 3: GPU-Accelerated Batched MCI & Shapley Value Computation
echo "=== Step 3: GPU Batched Feature Importance (JAXopt for AAC, 2-OAAC, DPC) ===" | tee -a "$LOGFILE"
$PYTHON scripts/compute_feature_scores.py --features aac 2oaac dpc --backend jax --permutations 500 --seed 42 $REDO_FLAG $PAIR_FLAG 2>&1 | tee -a "$LOGFILE"

# Step 4: Top-K Classifiers (Top-3, Top-5, Top-7, Top-10 for AAC, 2-OAAC, DPC)
echo "=== Step 4: Top-K Feature Classification (Top-3, 5, 7, 10 for AAC, 2-OAAC, DPC) ===" | tee -a "$LOGFILE"
$PYTHON scripts/train_topk.py --features aac 2oaac dpc --k 3 5 7 10 --metric mci --seed 42 $REDO_FLAG $PAIR_FLAG 2>&1 | tee -a "$LOGFILE"
$PYTHON scripts/train_topk.py --features aac 2oaac dpc --k 3 5 7 10 --metric sv --seed 42 $REDO_FLAG $PAIR_FLAG 2>&1 | tee -a "$LOGFILE"

echo "==========================================================" | tee -a "$LOGFILE"
echo "Pipeline Completed Successfully: $(date)" | tee -a "$LOGFILE"
echo "==========================================================" | tee -a "$LOGFILE"
