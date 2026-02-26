# Benchmark results

Results from [AIPerf](https://github.com/ai-dynamo/aiperf) against the Gemma 3 4B text-only server (TensorRT-LLM PyTorch backend).

## Run configuration

| Setting | Value |
|--------|--------|
| **Model** | gemma-3-4b-it-text (converted from google/gemma-3-4b-it VLM) |
| **Server** | `trtllm-serve` with `--max_num_tokens 4096 --max_seq_len 4096 --host 0.0.0.0` |
| **Input sequence length (ISL)** | 150 tokens (fixed) |
| **Output sequence length (OSL)** | 50 tokens (fixed) |
| **Concurrency** | 4 |
| **Request count** | 50 |
| **Streaming** | Yes |
| **Environment** | Inside Docker container (TensorRT-LLM 1.1.0), same container as server |

## Results (AIPerf 0.5.0)

| Metric | avg | min | max | p99 | std |
|--------|-----|-----|-----|-----|-----|
| **Time to first token (ms)** | 69.19 | 53.69 | 174.76 | 174.52 | 31.39 |
| **Time to second token (ms)** | 7.38 | 1.71 | 10.29 | 10.25 | 3.06 |
| **Request latency (ms)** | 524.78 | 503.61 | 631.74 | 631.64 | 31.14 |
| **Inter token latency (ms)** | 9.30 | 8.95 | 9.39 | 9.39 | 0.09 |
| **Request throughput (req/s)** | 7.31 | — | — | — | — |
| **Output token throughput (tokens/s)** | 365.35 | — | — | — | — |

- **Benchmark duration:** ~6.84 s  
- **Errors:** 0  
- **ISL (actual):** 150 tokens  
- **OSL (actual):** ~50 tokens (49.98 avg)

## How to reproduce

1. Start the server (see [README](README.md)).
2. Run the benchmark inside the same container:
   ```bash
   docker exec <container_id> /workspace/run_aiperf_inside_container.sh
   ```
   Or without TUI: `docker exec <container_id> /workspace/run_aiperf_inside_container.sh`

Raw AIPerf exports (JSON/CSV) are written under `artifacts/` (not committed). Re-run the script to regenerate them.
