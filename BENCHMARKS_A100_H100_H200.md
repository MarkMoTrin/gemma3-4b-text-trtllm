# A100 vs H100 vs H200 benchmark comparison

This document combines:

- A100 baseline data from `BENCHMARKS.md`
- H100 data from `BENCHMARKS_H100.md`
- New H200 data collected on this run

## Workload and setup

- Model: `gemma-3-4b-it-text` (converted from `google/gemma-3-4b-it`)
- Server flags: `--max_num_tokens 4096 --max_seq_len 4096 --host 0.0.0.0`
- Benchmark tool: [AIPerf](https://github.com/ai-dynamo/aiperf)
- ISL/OSL: 150/50 tokens
- Concurrency: 4
- Request count: 50
- Streaming: enabled

## Side-by-side metrics

| Metric | A100 baseline | H100 (single GPU) | H200 (single GPU) |
|--------|---------------|-------------------|-------------------|
| **Time to first token (ms), avg** | 69.19 | 65.65 | 62.17 |
| **Time to second token (ms), avg** | 7.38 | 4.80 | 4.25 |
| **Request latency (ms), avg** | 524.78 | 356.54 | 319.05 |
| **Inter token latency (ms), avg** | 9.30 | 5.94 | 5.24 |
| **Request throughput (req/s)** | 7.31 | 10.76 | 12.03 |
| **Output token throughput (tokens/s)** | 365.35 | 537.86 | 601.43 |
| **Errors** | 0 | 0 | 0 |

## H200 run details

| Setting | Value |
|--------|--------|
| **GPU** | NVIDIA H200 141GB (single GPU) |
| **Container** | `nvcr.io/nvidia/tensorrt-llm/release:1.1.0` |
| **Benchmark duration** | 4.16 s |
| **Model endpoint** | `http://localhost:8000` (inside container) |
| **AIPerf command** | `aiperf profile --model gemma-3-4b-it-text --url http://localhost:8000 --endpoint-type chat --isl 150 --prompt-input-tokens-stddev 0 --osl 50 --prompt-output-tokens-stddev 0 --concurrency 4 --request-count 50 --streaming` |

## Source data

- A100 baseline: `BENCHMARKS.md`
- H100 run: `BENCHMARKS_H100.md`
- H200 run artifacts:
  - `artifacts/gemma-3-4b-it-text-openai-chat-concurrency4/profile_export_aiperf.csv`
  - `artifacts/gemma-3-4b-it-text-openai-chat-concurrency4/profile_export_aiperf.json`
