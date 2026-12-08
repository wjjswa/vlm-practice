#!/bin/bash
#SBATCH --job-name=fvcr-check
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out
# Submit from the repo root:  sbatch slurm/00_check_gpu.sbatch
source "$SLURM_SUBMIT_DIR/config.sh"; activate
nvidia-smi
python - << 'PY'
import torch, transformers, peft
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("GPU", p.name, round(p.total_memory / 2**30, 1), "GB", "bf16", torch.cuda.is_bf16_supported())
print("transformers", transformers.__version__, "peft", peft.__version__)
PY
