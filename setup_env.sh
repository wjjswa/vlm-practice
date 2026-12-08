#!/bin/bash
# Run ONCE on the Artemis login node (it has internet):  bash setup_env.sh
# Same toolchain as carABL: CUDA/12.4.0 + Miniconda3/4.12.0 modules, one conda env.
set -e
source "$(dirname "$0")/config.sh"
mkdir -p "$WORK" "$HF_HOME" "$DATA_DIR" "$RUNS" "$(dirname "$MODEL_DIR")"

set +u
[[ $(type -t module) ]] || source /etc/profile.d/modules.sh 2>/dev/null || source /etc/profile.d/lmod.sh
module load CUDA/12.4.0
module load Miniconda3/4.12.0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | grep -q "^$FVCR_CONDA_ENV " || conda create -y -n "$FVCR_CONDA_ENV" python=3.11
conda activate "$FVCR_CONDA_ENV"
export PYTHONNOUSERSITE=1

pip install --upgrade pip
# cu128 wheels: run on both the A40 nodes (sm_86) and the Blackwell RTX PRO 6000 nodes (sm_120).
# The cu124 build has no sm_120 kernels and fails there with "no kernel image is available".
pip install --upgrade "torch>=2.7" torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r "$PROJECT_DIR/requirements.txt"
python "$PROJECT_DIR/download_model.py"
echo "Environment '$FVCR_CONDA_ENV' ready. Next: sbatch slurm/00_check_gpu.sbatch"
