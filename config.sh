# Edit the lines marked EDIT, then every script sources this file.

export PROJECT_DIR="$HOME/mini_forgeryvcr"                         # EDIT: where you put this code
export WORK="/mnt/lustre/users/CHANGE_DEP/CHANGE_USER/fvcr"         # EDIT: your 2TB Lustre space

# CASIA v2 (download once, see README)                               # EDIT if your folders differ
export CASIA_AU="$WORK/raw/CASIA2/Au"
export CASIA_TP="$WORK/raw/CASIA2/Tp"
export CASIA_GT="$WORK/raw/CASIA2_GT"

export GPU_PARTITION="CHANGE_ME"                                     # EDIT: see `sinfo -o "%P %G %l"`

export MODEL_ID="Qwen/Qwen2.5-VL-3B-Instruct"
export MODEL_DIR="$WORK/models/Qwen2.5-VL-3B-Instruct"
export DATA_DIR="$WORK/data"
export RUNS="$WORK/runs"
export VENV="$WORK/venv"
export HF_HOME="$WORK/hf_cache"
export FVCR_MAX_PIXELS=$((512*512))                                 # lower (e.g. 384*384) if you run out of GPU memory

# Compute nodes may have no internet: everything is downloaded on the login node first.
activate() {
  source "$VENV/bin/activate"
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  cd "$PROJECT_DIR"
  mkdir -p logs results
}
