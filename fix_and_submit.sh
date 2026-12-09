#!/bin/bash
# Install the cu128 PyTorch build, check it, then submit: a 1-minute GPU check, the smoke test,
# and the full pipeline after the smoke test. Survives the web shell disconnecting:
#   setsid nohup bash fix_and_submit.sh > logs/fix.log 2>&1 &
# Progress: logs/fix.log (also readable in Open OnDemand > Files).
set -e
cd "$(dirname "$0")"
mkdir -p logs
echo "== $(date) start"
source artemis_env.sh
python -c 'import torch,sys; sys.exit(0 if torch.version.cuda=="12.8" else 1)' 2>/dev/null || pip install -q --upgrade "torch>=2.7" torchvision --index-url https://download.pytorch.org/whl/cu128
# The login node has no GPU, so only check the build here; the GPU check job tests the real GPU.
python -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda); assert torch.version.cuda.startswith("12.8"), "not the cu128 build"'
echo "== GPU partitions now (first free one wins):"
sinfo -p short,general,gpu -o "%P %G %t %D" | grep -i gpu || true
# Several partitions in one job: Slurm starts it on whichever has a free GPU first.
P=short,general,gpu
chk=$(sbatch --parsable -p $P --time=00:10:00 slurm/00_check_gpu.sbatch)
smoke=$(sbatch --parsable -p $P slurm/07_smoke.sbatch)
echo "== gpu check job $chk, smoke job $smoke"
AFTER=$smoke bash run_all.sh
echo "== $(date) FIX_AND_SUBMIT DONE"
