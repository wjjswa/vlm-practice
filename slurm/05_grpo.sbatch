#!/bin/bash
#SBATCH --job-name=fvcr-grpo
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out
# Stage 4: GRPO on the LLM's LoRA, starting from the merged SFT model.
source "$SLURM_SUBMIT_DIR/config.sh"; activate
python grpo.py --data_dir "$DATA_DIR" --sft_model "$RUNS/sft/merged" --out_dir "$RUNS/grpo" \
    --steps ${STEPS:-150} --batch 4 --G 4 --lr 1e-5 --beta 0.04
