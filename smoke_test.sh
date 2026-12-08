#!/bin/bash
# Run the WHOLE pipeline on a handful of images inside one interactive GPU session, to catch errors
# in minutes instead of after hours. On the login node:
#   srun -p $GPU_PARTITION --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=01:00:00 --pty bash
#   bash smoke_test.sh
set -e
source ./config.sh; activate
D="$WORK/smoke_data"; R="$WORK/smoke_runs"
python prep_data.py --au_dir "$CASIA_AU" --tp_dir "$CASIA_TP" --gt_dir "$CASIA_GT" --out_dir "$D" --n_train 12 --n_test 4
python make_tool_maps.py --data_dir "$D" --workers 4
for t in none ela fft; do python probes.py --data_dir "$D" --model "$MODEL_DIR" --tool $t --grad_accum 4; done
python build_trajectories.py --data_dir "$D" --paper_mode --tau 0   # tau 0: keep everything, probes are barely trained here
python sft.py --data_dir "$D" --model "$MODEL_DIR" --out_dir "$R/sft" --epochs 1 --grad_accum 4
python grpo.py --data_dir "$D" --sft_model "$R/sft/merged" --out_dir "$R/grpo" --steps 2 --batch 2 --G 2 --save_every 2
python evaluate.py --data_dir "$D" --model "$R/sft/merged" --adapter "$R/grpo/adapter_step2" --name smoke
echo "SMOKE TEST PASSED"
