#!/bin/bash
#SBATCH --job-name=fvcr-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
# The whole pipeline on 16 images, as a batch job (./fvcr smoke). Check with ./fvcr logs smoke
cd "$SLURM_SUBMIT_DIR"
bash smoke_test.sh
