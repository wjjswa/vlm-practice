#!/bin/bash
#SBATCH --job-name=fvcr-prep
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# CPU only. Stage 0: manifests + ELA/FFT maps.
source "$SLURM_SUBMIT_DIR/config.sh"; activate
set -e
python prep_data.py --au_dir "$CASIA_AU" --tp_dir "$CASIA_TP" --gt_dir "$CASIA_GT" \
    --out_dir "$DATA_DIR" --n_train ${N_TRAIN:-1000} --n_test ${N_TEST:-150}
python make_tool_maps.py --data_dir "$DATA_DIR" --workers 8
