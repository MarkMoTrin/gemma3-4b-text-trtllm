# Gemma 3 4B text-only for TensorRT-LLM

Deploy **google/gemma-3-4b-it** as **text-only** (no vision) with [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM): convert the VLM checkpoint to a text-only checkpoint and serve with `trtllm-serve`.

**Note:** The converted checkpoint (`gemma-3-4b-it-text/`, ~7GB) is not included in this repo. Generate it by running the conversion script (see below).

## Quick start

1. **Download the VLM** (e.g. with `./download_gemma_3_4b.sh` or from Hugging Face).
2. **Convert to text-only** (inside a TensorRT-LLM container with mounts):
   ```bash
   python convert_gemma3_4b_to_text_only.py /models/gemma-3-4b-it /workspace/gemma-3-4b-it-text
   ```
3. **Serve** (with memory limits for ~80GB GPU):
   ```bash
   trtllm-serve /workspace/gemma-3-4b-it-text --max_num_tokens 4096 --max_seq_len 4096 --host 0.0.0.0
   ```
   Or for **2-GPU tensor parallel**:
   ```bash
   ./run_serve_tp2.sh /workspace/gemma-3-4b-it-text 8000
   ```
4. **Benchmark** with [AIPerf](https://github.com/ai-dynamo/aiperf) (e.g. 150 in / 50 out tokens):
   ```bash
   docker exec <container_id> /workspace/run_aiperf_inside_container.sh
   ```
   For a concurrency sweep:
   ```bash
   ./run_aiperf_benchmark_matrix.sh http://localhost:18000 gemma-3-4b-it-text
   ```

## Contents

| File | Purpose |
|------|---------|
| `convert_gemma3_4b_to_text_only.py` | Converts VLM checkpoint → text-only (config + weights). |
| `download_gemma_3_4b.sh` | Downloads the model (e.g. from NGC). |
| `run_serve_low_mem.sh` | Serves with `--max_num_tokens 4096 --max_seq_len 4096 --host 0.0.0.0`. |
| `run_serve_tp2.sh` | Serves with `--tp_size 2` across 2 GPUs (defaults `CUDA_VISIBLE_DEVICES=0,1`). |
| `run_aiperf_inside_container.sh` | AIPerf benchmark (150 ISL, 50 OSL) inside the container. |
| `run_aiperf_benchmark.sh` | AIPerf benchmark from the host. |
| `run_aiperf_benchmark_matrix.sh` | Runs AIPerf at multiple concurrencies and stores logs under `artifacts/`. |
| [README_Gemma3_4B_TRTLLM.md](README_Gemma3_4B_TRTLLM.md) | Full documentation (config, serving, Docker, AIPerf). |

## Requirements

- Docker with GPU support
- [NVIDIA TensorRT-LLM container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/tensorrt-llm/release) (e.g. `nvcr.io/nvidia/tensorrt-llm/release:1.1.0`)
- Source model: **google/gemma-3-4b-it** (VLM) from Hugging Face or NGC

## License

Scripts and docs in this repo are provided as-is. The Gemma model is subject to [Google’s Gemma license](https://ai.google.dev/gemma/terms).
