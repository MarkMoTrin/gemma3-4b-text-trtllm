# H100 benchmark results

Results from [AIPerf](https://github.com/ai-dynamo/aiperf) against the Gemma 3 4B text-only server (TensorRT-LLM PyTorch backend) on a single NVIDIA H100 80GB.

## Run configuration

| Setting | Value |
|--------|--------|
| **GPU** | NVIDIA H100 80GB HBM3 (single GPU) |
| **Model** | gemma-3-4b-it-text (converted from google/gemma-3-4b-it VLM) |
| **Server** | `trtllm-serve` with `--max_num_tokens 4096 --max_seq_len 4096 --host 0.0.0.0` |
| **Input sequence length (ISL)** | 150 tokens (fixed) |
| **Output sequence length (OSL)** | 50 tokens (fixed) |
| **Concurrency** | 4 |
| **Request count** | 50 |
| **Streaming** | Yes |
| **Environment** | TensorRT-LLM 1.1.0 container |

## Results (AIPerf)

| Metric | avg | min | max | p99 | std |
|--------|-----|-----|-----|-----|-----|
| **Time to first token (ms)** | 65.65 | 44.17 | 263.95 | 263.85 | 58.33 |
| **Time to second token (ms)** | 4.80 | 1.51 | 6.15 | 6.13 | 1.67 |
| **Request latency (ms)** | 356.54 | 331.57 | 558.57 | 558.42 | 59.01 |
| **Inter token latency (ms)** | 5.94 | 5.74 | 6.09 | 6.05 | 0.06 |
| **Request throughput (req/s)** | 10.76 | — | — | — | — |
| **Output token throughput (tokens/s)** | 537.86 | — | — | — | — |

- **Benchmark duration:** 4.65 s
- **Errors:** 0
- **ISL (actual):** 150 tokens
- **OSL (actual):** 49.98 tokens (avg)
