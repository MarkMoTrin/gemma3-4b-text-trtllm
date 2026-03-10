# A100 vs H100 benchmark comparison

This document combines the existing A100-style baseline data from `BENCHMARKS.md` with H100 run data from `BENCHMARKS_H100.md`.

## Workload and setup

- Model: `gemma-3-4b-it-text` (converted from `google/gemma-3-4b-it`)
- Server flags: `--max_num_tokens 4096 --max_seq_len 4096 --host 0.0.0.0`
- Benchmark tool: [AIPerf](https://github.com/ai-dynamo/aiperf)
- ISL/OSL: 150/50 tokens
- Concurrency: 4
- Request count: 50
- Streaming: enabled

## Side-by-side metrics

| Metric | A100 baseline | H100 (single GPU) |
|--------|---------------|-------------------|
| **Time to first token (ms), avg** | 69.19 | 65.65 |
| **Time to second token (ms), avg** | 7.38 | 4.80 |
| **Request latency (ms), avg** | 524.78 | 356.54 |
| **Inter token latency (ms), avg** | 9.30 | 5.94 |
| **Request throughput (req/s)** | 7.31 | 10.76 |
| **Output token throughput (tokens/s)** | 365.35 | 537.86 |
| **Errors** | 0 | 0 |

## Source data

- A100 baseline: `BENCHMARKS.md`
- H100 run: `BENCHMARKS_H100.md`
