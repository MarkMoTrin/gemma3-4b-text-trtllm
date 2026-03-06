#!/bin/bash
# Benchmark Gemma 3 4B text-only with AIPerf.
# Run on the host (not inside the container). Requires: pip install aiperf
# Server must be running, e.g. on http://localhost:18000
#
# Usage:
#   ./run_aiperf_benchmark.sh [url] [model] [concurrency] [request_count]

set -euo pipefail
URL="${1:-http://localhost:18000}"
MODEL="${2:-gemma-3-4b-it-text}"
CONCURRENCY="${3:-4}"
REQUEST_COUNT="${4:-50}"

echo "AIPerf benchmark: $MODEL at $URL"
echo "  ISL (input):  150 tokens (mean), 0 stddev"
echo "  OSL (output): 50 tokens (mean), 0 stddev"
echo "  Concurrency:  ${CONCURRENCY}"
echo "  Requests:     ${REQUEST_COUNT}"
echo ""

aiperf profile \
  --model "$MODEL" \
  --url "$URL" \
  --endpoint-type chat \
  --isl 150 \
  --prompt-input-tokens-stddev 0 \
  --osl 50 \
  --prompt-output-tokens-stddev 0 \
  --concurrency "$CONCURRENCY" \
  --request-count "$REQUEST_COUNT" \
  --streaming
