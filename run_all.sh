#!/bin/bash
# Submit the whole pipeline with dependencies. Run from the project folder on the login node:
#   bash run_all.sh
# Each job starts only after the previous one succeeds. Check with: squeue -u $USER
set -e
source ./config.sh
mkdir -p logs results
P="-p $GPU_PARTITION"
# Optional: AFTER=<jobid> bash run_all.sh  -> the whole pipeline waits until that job (e.g. the smoke test) succeeds
DEP0=${AFTER:+--dependency=afterok:$AFTER}
prep=$(sbatch --parsable $DEP0 slurm/01_prep.sbatch)
base=$(sbatch --parsable $P --dependency=afterok:$prep --export=ALL,WHICH=base slurm/06_eval.sbatch)
probes=$(sbatch --parsable $P --dependency=afterok:$prep slurm/02_probes.sbatch)
traj=$(sbatch --parsable --dependency=afterok:$probes slurm/03_trajectories.sbatch)
sft=$(sbatch --parsable $P --dependency=afterok:$traj slurm/04_sft.sbatch)
sfte=$(sbatch --parsable $P --dependency=afterok:$sft --export=ALL,WHICH=sft slurm/06_eval.sbatch)
grpo=$(sbatch --parsable $P --dependency=afterok:$sft slurm/05_grpo.sbatch)
grpoe=$(sbatch --parsable $P --dependency=afterok:$grpo --export=ALL,WHICH=grpo slurm/06_eval.sbatch)
echo "submitted: prep=$prep base_eval=$base probes=$probes traj=$traj sft=$sft sft_eval=$sfte grpo=$grpo grpo_eval=$grpoe"
