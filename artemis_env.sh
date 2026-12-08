#!/usr/bin/env bash
# Source this from an Artemis shell or job script. Same pattern as carABL/scripts/artemis_env.sh,
# which already works on Artemis: modules -> Miniconda -> conda env, with the base-switch trick.
set +u
if ! type module >/dev/null 2>&1; then
    for init in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh; do
        [[ -r "$init" ]] && { source "$init"; break; }
    done
fi
type module >/dev/null 2>&1 || { echo "module command unavailable on this node" >&2; return 1; }
module load CUDA/12.4.0
module load Miniconda3/4.12.0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate base                     # sbatch can inherit a stale CONDA_PREFIX; switching via base rebuilds PATH
conda activate "${FVCR_CONDA_ENV:-fvcr}"
export PATH="$CONDA_PREFIX/bin:$PATH"
hash -r
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1               # logs appear live in logs/*.out
python -c 'import sys; assert sys.version_info >= (3, 10), "need Python >= 3.10"; print("Python", sys.version.split()[0], sys.prefix)'
