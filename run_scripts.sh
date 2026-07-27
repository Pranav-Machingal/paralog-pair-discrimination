#!/bin/bash

# Default split mode to cutoff if not provided
MODE=${1:-cutoff}
echo "Running in split mode: $MODE"

# download datasets
python download_datasets.py --workers 20 --split_mode $MODE

# train classifiers for different features
echo -e "\n ## Train classifiers for all the composition based features ##\n"
python train_classifiers.py --split_mode $MODE
echo -e "\n ## Train classifiers for 2-OAAC features ##\n"
python train_classifiers_2oaac.py --split_mode $MODE

# compute the lcss scores
echo -e "\n ## LCSS score computation ##\n"
python compute_lcss.py --workers 20 --split_mode $MODE

# compute MCI for AAC
echo -e "\n ## Compute MCI for AAC ##\n"
python compute_mci_sv.py --workers 20 --split_mode $MODE

# compute AA-wise MCI for 2-OAAC
echo -e "\n ## Compute AA-wise MCI for 2-OAAC ##\n"
python compute_2oaac_aa_mci_sv.py --workers 20 --split_mode $MODE

# compute top-k MCI AAC classifier
echo -e "\n ## Compute top-k MCI AAC classifier ##\n"
python train_topk_classifiers.py --k 10 --split_mode $MODE
python train_topk_classifiers.py --k 7 --split_mode $MODE
python train_topk_classifiers.py --k 5 --split_mode $MODE
python train_topk_classifiers.py --k 3 --split_mode $MODE


# compute top-k AA-wise MCI 2-OAAC classifier
echo -e "\n ## Compute top-k AA-wise MCI 2-OAAC classifier ##\n"
python train_2oaac_topk_classifiers.py --k 10 --split_mode $MODE
python train_2oaac_topk_classifiers.py --k 7 --split_mode $MODE
python train_2oaac_topk_classifiers.py --k 5 --split_mode $MODE
python train_2oaac_topk_classifiers.py --k 3 --split_mode $MODE
python train_2oaac_topk_classifiers.py --k 2 --split_mode $MODE