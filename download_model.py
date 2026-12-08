"""Download the base model to Lustre (run on the login node)."""
import os

from huggingface_hub import snapshot_download

path = snapshot_download(os.environ["MODEL_ID"], local_dir=os.environ["MODEL_DIR"])
print("model downloaded to", path)
