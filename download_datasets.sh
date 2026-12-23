#!/bin/bash
set -e
set -o pipefail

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
    --family|-f)
      PAIR_FLAG="--family $2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1"
      echo "Usage: ./download_datasets.sh [--redo|-r] [--pair <pair_name>] [--family <family_name>]"
      exit 1
      ;;
  esac
done

LOGFILE="download_datasets.log"

echo "==========================================================" | tee -a "$LOGFILE"
echo "Starting Dataset Download: $(date)" | tee -a "$LOGFILE"
if [ -n "$REDO_FLAG" ]; then
  echo "Mode: Redownload all datasets (--redo)" | tee -a "$LOGFILE"
else
  echo "Mode: Normal (skipping already downloaded datasets)" | tee -a "$LOGFILE"
fi
echo "==========================================================" | tee -a "$LOGFILE"

# Step 1: Download sequence datasets from UniProt
echo "=== Step 1: Fetching sequence datasets from UniProt ===" | tee -a "$LOGFILE"
$PYTHON scripts/download_datasets.py $REDO_FLAG $PAIR_FLAG 2>&1 | tee -a "$LOGFILE"

# Step 2: Generate 5-fold MMseqs2 cluster splits and species-matched tags
echo "=== Step 2: Generating MMseqs2 cluster splits & species tags ===" | tee -a "$LOGFILE"
$PYTHON scripts/run_cluster_splits.py 2>&1 | tee -a "$LOGFILE"

echo "==========================================================" | tee -a "$LOGFILE"
echo "Dataset Download & Splitting Complete: $(date)" | tee -a "$LOGFILE"
echo "==========================================================" | tee -a "$LOGFILE"
