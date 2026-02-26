#!/bin/bash
# Benchmark Gemma 3 4B text-only with AIPerf: 150 input tokens, 50 output tokens.
# Run on the host (not inside the container). Requires: pip install aiperf
# Server must be running, e.g. on http://localhost:18000

set -e
URL="${1:-http://localhost:18000}"
MODEL="${2:-gemma-3-4b-it-text}"

echo "AIPerf benchmark: $MODEL at $URL"
echo "  ISL (input):  150 tokens (mean), 0 stddev"
echo "  OSL (output): 50 tokens (mean), 0 stddev"
echo ""

aiperf profile \
  --model "$MODEL" \
  --url "$URL" \
  --endpoint-type chat \
  --isl 150 \
  --prompt-input-tokens-stddev 0 \
  --osl 50 \
  --prompt-output-tokens-stddev 0 \
  --concurrency 4 \
  --request-count 50 \
  --streaming
