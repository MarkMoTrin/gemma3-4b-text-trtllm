#!/bin/bash
# Serve Gemma 3 4B text-only with reduced KV cache so it fits on an ~80 GiB GPU.
# Usage: run inside the container from /workspace, or pass checkpoint path as first arg.

CHECKPOINT="${1:-/workspace/gemma-3-4b-it-text}"
exec trtllm-serve "$CHECKPOINT" --max_num_tokens 4096 --max_seq_len 4096 --host 0.0.0.0
