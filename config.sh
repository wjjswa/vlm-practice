# Edit the lines marked EDIT, then every script sources this file.

export PROJECT_DIR="$HOME/vlm-practice"                            # where this repo is cloned on Artemis
export WORK="/mnt/lustre/users/CHANGE_DEP/CHANGE_USER/fvcr"         # EDIT: your 2TB Lustre space

# CASIA v2 (download once, see README)                               # EDIT if your folders differ
export CASIA_AU="$WORK/raw/CASIA2/Au"
export CASIA_TP="$WORK/raw/CASIA2/Tp"
export CASIA_GT="$WORK/raw/CASIA2_GT"

export GPU_PARTITION="gpu"                                           # Artemis GPU partition (3-day limit), as in carABL

export MODEL_ID="Qwen/Qwen2.5-VL-3B-Instruct"
export MODEL_DIR="$WORK/models/Qwen2.5-VL-3B-Instruct"
export DATA_DIR="$WORK/data"
export RUNS="$WORK/runs"
export FVCR_CONDA_ENV="fvcr"                                        # conda env made by setup_env.sh
export HF_HOME="$WORK/hf_cache"
export FVCR_MAX_PIXELS=$((512*512))                                 # lower (e.g. 384*384) if you run out of GPU memory

# Compute nodes may have no internet: everything is downloaded on the login node first.
activate() {
  source "$PROJECT_DIR/artemis_env.sh"
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  cd "$PROJECT_DIR"
  mkdir -p logs results
}
