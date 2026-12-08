#!/bin/bash
#SBATCH --job-name=fvcr-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# Stage 5: evaluate base, SFT and GRPO on the same held-out test images.
#   sbatch -p $GPU_PARTITION --export=ALL,WHICH=base slurm/06_eval.sbatch   (WHICH = base | sft | grpo)
source "$SLURM_SUBMIT_DIR/config.sh"; activate
case "$WHICH" in
  base) python evaluate.py --data_dir "$DATA_DIR" --model "$MODEL_DIR" --name base ;;
  sft)  python evaluate.py --data_dir "$DATA_DIR" --model "$RUNS/sft/merged" --name sft ;;
  grpo) python evaluate.py --data_dir "$DATA_DIR" --model "$RUNS/sft/merged" \
            --adapter "$RUNS/grpo/adapter_step${STEPS:-150}" --name grpo ;;
  *) echo "set WHICH=base|sft|grpo"; exit 1 ;;
esac
