#!/bin/bash
# Run AIPerf benchmark INSIDE the TensorRT-LLM container (server on localhost:8000).
# Usage:
#   1. Start container with server (detached): see README "Run container on a specific host port"
#   2. Then: docker exec -it <container_id> /workspace/run_aiperf_inside_container.sh
# Or from inside the container shell: ./run_aiperf_inside_container.sh
#
# Optional args:
#   ./run_aiperf_inside_container.sh [url] [model] [concurrency] [request_count]

set -euo pipefail
URL="${1:-http://localhost:8000}"
MODEL="${2:-gemma-3-4b-it-text}"
CONCURRENCY="${3:-4}"
REQUEST_COUNT="${4:-50}"

if ! command -v aiperf &>/dev/null; then
  echo "Installing aiperf..."
  pip install -q aiperf
fi

echo "AIPerf benchmark (inside container): $MODEL at $URL"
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
  --concurrency "${CONCURRENCY}" \
  --request-count "${REQUEST_COUNT}" \
  --streaming
