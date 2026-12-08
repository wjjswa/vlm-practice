#!/bin/bash
#SBATCH --job-name=fvcr-probe
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x-%A_%a.out
# Stage 1: three probe models in parallel (array task 0=none, 1=ela, 2=fft).
source "$SLURM_SUBMIT_DIR/config.sh"; activate
TOOLS=(none ela fft)
python probes.py --data_dir "$DATA_DIR" --model "$MODEL_DIR" --tool ${TOOLS[$SLURM_ARRAY_TASK_ID]} \
    --epochs 1 ${MAX_ITEMS:+--max_items $MAX_ITEMS}
