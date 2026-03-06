#!/bin/bash
# Run a benchmark sweep against a TP=2 server.
# Usage:
#   ./run_aiperf_benchmark_matrix.sh [url] [model]
# Env overrides:
#   CONCURRENCY_LIST="1 2 4 8"
#   REQUEST_COUNT=80
#   ISL=150
#   OSL=50

set -euo pipefail

URL="${1:-http://localhost:18000}"
MODEL="${2:-gemma-3-4b-it-text}"
CONCURRENCY_LIST="${CONCURRENCY_LIST:-1 2 4 8}"
REQUEST_COUNT="${REQUEST_COUNT:-80}"
ISL="${ISL:-150}"
OSL="${OSL:-50}"
RESULTS_DIR="artifacts/bench_tp2_$(date +%Y%m%d_%H%M%S)"

if ! command -v aiperf &>/dev/null; then
  echo "aiperf is not installed. Install it with: pip install aiperf"
  exit 1
fi

mkdir -p "${RESULTS_DIR}"

echo "Benchmark target: ${MODEL} at ${URL}"
echo "Results directory: ${RESULTS_DIR}"
echo "ISL=${ISL}, OSL=${OSL}, request_count=${REQUEST_COUNT}"
echo "Concurrencies: ${CONCURRENCY_LIST}"
echo ""

for concurrency in ${CONCURRENCY_LIST}; do
  log_file="${RESULTS_DIR}/c${concurrency}.log"
  echo "=== Running concurrency=${concurrency} ==="
  aiperf profile \
    --model "${MODEL}" \
    --url "${URL}" \
    --endpoint-type chat \
    --isl "${ISL}" \
    --prompt-input-tokens-stddev 0 \
    --osl "${OSL}" \
    --prompt-output-tokens-stddev 0 \
    --concurrency "${concurrency}" \
    --request-count "${REQUEST_COUNT}" \
    --streaming | tee "${log_file}"
  echo "Saved: ${log_file}"
  echo ""
done

echo "Done. Review logs under ${RESULTS_DIR}/"
