#!/bin/bash
# Serve Gemma 3 4B text-only with tensor parallelism across 2 GPUs.
# Usage:
#   ./run_serve_tp2.sh [checkpoint] [port]
# Env overrides:
#   TP_SIZE (default: 2)
#   CUDA_VISIBLE_DEVICES (default: 0,1)
#   MAX_NUM_TOKENS (default: 4096)
#   MAX_SEQ_LEN (default: 4096)
#   HOST (default: 0.0.0.0)

set -euo pipefail

CHECKPOINT="${1:-/workspace/gemma-3-4b-it-text}"
PORT="${2:-8000}"
TP_SIZE="${TP_SIZE:-2}"
VISIBLE_GPUS="${CUDA_VISIBLE_DEVICES:-0,1}"
MAX_NUM_TOKENS="${MAX_NUM_TOKENS:-4096}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}"
HOST="${HOST:-0.0.0.0}"

echo "Starting trtllm-serve with TP=${TP_SIZE} on GPUs ${VISIBLE_GPUS}"
echo "Checkpoint: ${CHECKPOINT}"
echo "Endpoint: http://${HOST}:${PORT}"
echo "KV cache limits: max_num_tokens=${MAX_NUM_TOKENS}, max_seq_len=${MAX_SEQ_LEN}"

exec env CUDA_VISIBLE_DEVICES="${VISIBLE_GPUS}" \
  trtllm-serve "${CHECKPOINT}" \
    --tp_size "${TP_SIZE}" \
    --max_num_tokens "${MAX_NUM_TOKENS}" \
    --max_seq_len "${MAX_SEQ_LEN}" \
    --host "${HOST}" \
    --port "${PORT}"
