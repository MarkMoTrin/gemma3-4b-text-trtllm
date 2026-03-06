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

## TP=2 benchmark workflow

Use this repo's TP=2 scripts to run across two GPUs and capture a concurrency sweep:

```bash
# 1) Start server with tensor parallelism = 2
./run_serve_tp2.sh /workspace/gemma-3-4b-it-text 8000

# 2) From host (mapped to 18000) run benchmark matrix
./run_aiperf_benchmark_matrix.sh http://localhost:18000 gemma-3-4b-it-text
```

Logs are stored in `artifacts/bench_tp2_<timestamp>/c<concurrency>.log`.

## TP=2 result (latest run)

Run source: `docker exec -it gemma3-tp2 /workspace/run_aiperf_inside_container.sh`

Configuration:

- Endpoint: `http://localhost:8000` (inside container)
- Model: `gemma-3-4b-it-text`
- Tensor parallel: `--tp_size 2` with `CUDA_VISIBLE_DEVICES=0,1`
- ISL: 150, OSL: 50
- Concurrency: 4
- Request count: 50

| Metric | avg | min | max | p99 | std |
|--------|-----|-----|-----|-----|-----|
| **Time to first token (ms)** | 107.95 | 68.74 | 406.48 | 406.39 | 88.05 |
| **Time to second token (ms)** | 8.27 | 2.40 | 10.80 | 10.46 | 1.58 |
| **Request latency (ms)** | 537.39 | 472.03 | 838.24 | 838.21 | 88.43 |
| **Inter token latency (ms)** | 8.76 | 8.11 | 8.86 | 8.86 | 0.13 |
| **Request throughput (req/s)** | 7.16 | — | — | — | — |
| **Output token throughput (tokens/s)** | 358.16 | — | — | — | — |

- **Benchmark duration:** ~6.98 s
- **Errors:** 0
- **CSV export:** `/workspace/artifacts/gemma-3-4b-it-text-openai-chat-concurrency4/profile_export_aiperf.csv`
- **JSON export:** `/workspace/artifacts/gemma-3-4b-it-text-openai-chat-concurrency4/profile_export_aiperf.json`

## TP=1 vs TP=2 comparison (same workload)

All numbers below are from the same benchmark shape (ISL 150, OSL 50, concurrency 4, requests 50, streaming).

| Metric | TP=1 baseline | TP=2 | Delta (TP2-TP1) |
|--------|---------------|------|-----------------|
| **Time to first token (ms)** | 69.19 | 107.95 | +38.76 (+56.0%) |
| **Time to second token (ms)** | 7.38 | 8.27 | +0.89 (+12.1%) |
| **Request latency (ms)** | 524.78 | 537.39 | +12.61 (+2.4%) |
| **Inter token latency (ms)** | 9.30 | 8.76 | -0.54 (-5.8%) |
| **Request throughput (req/s)** | 7.31 | 7.16 | -0.15 (-2.1%) |
| **Output token throughput (tokens/s)** | 365.35 | 358.16 | -7.19 (-2.0%) |

Interpretation: for this workload on Gemma 3 4B, TP=2 was roughly flat to slightly worse in overall throughput/TTFT, while inter-token latency improved modestly.

## System topology (host)

Collected with `nvidia-smi topo -m`:

```text
        GPU0    GPU1    CPU Affinity    NUMA Affinity   GPU NUMA ID
GPU0     X      PHB     0-23            0               N/A
GPU1    PHB      X      0-23            0               N/A
```

Interpretation:

- `GPU0 <-> GPU1 = PHB` means traffic goes through the PCIe host bridge/CPU path.
- There is no `NV#` link shown between the two GPUs.
- This system does **not** have NVLink connectivity between `GPU0` and `GPU1`.

## Notes

- TP=2 on this host uses inter-GPU communication over PCIe (`PHB`), not NVLink.
- For a 4B model at this request shape, PCIe communication overhead can offset TP speedups.
- Expect TP scaling to improve more on systems where GPU-to-GPU links show `NV#` in `nvidia-smi topo -m`.
