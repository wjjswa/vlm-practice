#!/bin/bash
#SBATCH --job-name=fvcr-traj
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Stage 2: CPU only. Add --paper_mode to always include the no-tool trajectory like the paper.
source "$SLURM_SUBMIT_DIR/config.sh"; activate
python build_trajectories.py --data_dir "$DATA_DIR" --tau 0.5 --K 2 ${TRAJ_FLAGS}
