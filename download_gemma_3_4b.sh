#!/usr/bin/env bash
# Download google/gemma-3-4b-it from Hugging Face for use in TensorRT-LLM container.
# Requires: HF_TOKEN in environment (your Hugging Face token).
# Usage: ./download_gemma_3_4b.sh [output_directory]
# Example: HF_TOKEN=hf_xxx ./download_gemma_3_4b.sh /models/gemma-3-4b-it

set -e

REPO_ID="google/gemma-3-4b-it"
LOCAL_DIR="${1:-./gemma-3-4b-it}"

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "Error: HF_TOKEN is not set. Set your Hugging Face token and try again:"
  echo "  export HF_TOKEN=your_token_here"
  echo "  $0 $*"
  exit 1
fi

echo "Installing huggingface_hub if needed..."
pip install -q huggingface_hub

export REPO_ID LOCAL_DIR
echo "Downloading ${REPO_ID} to ${LOCAL_DIR} ..."
python3 - <<'PY'
import os
from huggingface_hub import snapshot_download

repo_id = os.environ["REPO_ID"]
local_dir = os.environ["LOCAL_DIR"]
token = os.environ["HF_TOKEN"]

snapshot_download(
    repo_id=repo_id,
    local_dir=local_dir,
    token=token,
)
print("Download complete.")
PY

echo "Done. Model saved to: ${LOCAL_DIR}"
