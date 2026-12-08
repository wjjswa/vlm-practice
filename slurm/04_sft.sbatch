#!/bin/bash
#SBATCH --job-name=fvcr-sft
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# Stage 3: LoRA SFT (vision + merger + LLM), then merge.
source "$SLURM_SUBMIT_DIR/config.sh"; activate
python sft.py --data_dir "$DATA_DIR" --model "$MODEL_DIR" --out_dir "$RUNS/sft" \
    --epochs ${EPOCHS:-2} --lr 2e-4 --r 32 ${MAX_ITEMS:+--max_items $MAX_ITEMS}
