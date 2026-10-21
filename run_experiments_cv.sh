#!/bin/bash
set -e

export PYTHONUNBUFFERED=1
PYTHON="/home/pmac/anaconda3/envs/afs/bin/python -u"
LOGFILE="run_cv.log"

echo "=== Resuming 5-Fold Cluster Cross-Validation Execution ===" | tee -a "$LOGFILE"
echo "Start time: $(date)" | tee -a "$LOGFILE"

# Step 1: SVM training for remaining pairs
echo "=== Running SVM 5-Fold Cluster Cross-Validation ===" | tee -a "$LOGFILE"
$PYTHON train_classifiers.py --cv 2>&1 | tee -a "$LOGFILE"

# Step 2: Profile HMM baseline for remaining pairs
echo "=== Running Profile HMM 5-Fold Cluster Cross-Validation ===" | tee -a "$LOGFILE"
$PYTHON run_hmm_baseline.py --cv --threads 16 2>&1 | tee -a "$LOGFILE"

echo "=== All Cluster CV Experiments Completed Successfully ===" | tee -a "$LOGFILE"
echo "End time: $(date)" | tee -a "$LOGFILE"
