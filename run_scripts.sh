#!/bin/bash

PAIR=""
REDO_FLAG=""

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --pair) PAIR="$2"; shift ;;
        --redo) REDO_FLAG="--redo" ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

PAIR_ARG=""
if [ -n "$PAIR" ]; then
    PAIR_ARG="--pair $PAIR"
else
    # Force refresh LCSS if needed by removing old caches (only if we run for ALL pairs)
    if [ "$REDO_FLAG" == "--redo" ]; then
        rm -rf saved_lcss/
    fi
fi

echo -e "## Downloading datasets ##\n"
python download_datasets.py --workers 20 $REDO_FLAG $PAIR_ARG

echo -e "\n ## Train classifiers for all features ##\n"
python train_classifiers.py $REDO_FLAG $PAIR_ARG

echo -e "\n ## LCSS score computation ##\n"
python compute_lcss.py --workers 20 $REDO_FLAG $PAIR_ARG

echo -e "\n ## Compute MCI and SV ##\n"
python compute_mci_sv.py --workers 20 $REDO_FLAG $PAIR_ARG
python compute_mci_sv.py --workers 20 --features 2oaac $REDO_FLAG $PAIR_ARG

echo -e "\n ## Compute top-k MCI classifier ##\n"
python train_topk_classifiers.py --k 10 --features aac $REDO_FLAG $PAIR_ARG
python train_topk_classifiers.py --k 7 --features aac $REDO_FLAG $PAIR_ARG
python train_topk_classifiers.py --k 5 --features aac $REDO_FLAG $PAIR_ARG
python train_topk_classifiers.py --k 3 --features aac $REDO_FLAG $PAIR_ARG

echo -e "\n ## Compute top-k SV classifier ##\n"
python train_topk_classifiers.py --k 10 --metric sv --features aac $REDO_FLAG $PAIR_ARG
python train_topk_classifiers.py --k 7 --metric sv --features aac $REDO_FLAG $PAIR_ARG
python train_topk_classifiers.py --k 5 --metric sv --features aac $REDO_FLAG $PAIR_ARG
python train_topk_classifiers.py --k 3 --metric sv --features aac $REDO_FLAG $PAIR_ARG

echo -e "\n ## Compute top-k AA-wise MCI 2-OAAC classifier ##\n"
python train_topk_classifiers.py --k 10 --features 2oaac $REDO_FLAG $PAIR_ARG
python train_topk_classifiers.py --k 7 --features 2oaac $REDO_FLAG $PAIR_ARG
python train_topk_classifiers.py --k 5 --features 2oaac $REDO_FLAG $PAIR_ARG
python train_topk_classifiers.py --k 3 --features 2oaac $REDO_FLAG $PAIR_ARG
python train_topk_classifiers.py --features 2oaac --k 2 $REDO_FLAG $PAIR_ARG

echo -e "\n ## Compute top-k AA-wise SV 2-OAAC classifier ##\n"
python train_topk_classifiers.py --k 10 --metric sv --features 2oaac $REDO_FLAG $PAIR_ARG
python train_topk_classifiers.py --k 7 --metric sv --features 2oaac $REDO_FLAG $PAIR_ARG
python train_topk_classifiers.py --k 5 --metric sv --features 2oaac $REDO_FLAG $PAIR_ARG
python train_topk_classifiers.py --k 3 --metric sv --features 2oaac $REDO_FLAG $PAIR_ARG
python train_topk_classifiers.py --features 2oaac --k 2 --metric sv $REDO_FLAG $PAIR_ARG

echo -e "\n ## Compute random-k classifier ##\n"
python train_randomk_classifiers.py --k 10 --features aac $REDO_FLAG $PAIR_ARG
python train_randomk_classifiers.py --k 7 --features aac $REDO_FLAG $PAIR_ARG
python train_randomk_classifiers.py --k 5 --features aac $REDO_FLAG $PAIR_ARG
python train_randomk_classifiers.py --k 3 --features aac $REDO_FLAG $PAIR_ARG

echo -e "\n ## Compute Profile HMM baseline ##\n"
python run_hmm_baseline.py $REDO_FLAG $PAIR_ARG