#!/bin/bash
# Run ONCE on the Artemis LOGIN node (it has internet; compute nodes may not).
#   bash setup_env.sh
set -e
source "$(dirname "$0")/config.sh"
mkdir -p "$WORK" "$HF_HOME" "$DATA_DIR" "$RUNS" "$(dirname "$MODEL_DIR")"

# 1) Python >= 3.10. Find what Artemis offers with:  module avail python   (or: module spider python)
#    then load it, e.g.:  module load Python/3.11.3-GCCcore-12.3.0
#    (If modules are awkward, a Miniforge install in $WORK works too.)
python3 --version

# 2) Virtual environment on Lustre
python3 -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip

# 3) PyTorch with CUDA. The default Linux wheel bundles CUDA 12.x; it needs a recent NVIDIA driver.
#    Check the driver on a GPU node with nvidia-smi (slurm/00_check_gpu.sbatch) if torch can't see the GPU.
pip install torch torchvision
pip install -r "$PROJECT_DIR/requirements.txt"

# 4) Download the model weights to Lustre
python "$PROJECT_DIR/download_model.py"
echo "Environment ready in $VENV"
