# Deploying Gemma 3 4B (text-only) in TensorRT-LLM

## Goal

Deploy **google/gemma-3-4b-it** as **text-only** in TensorRT-LLM: drop the vision encoder and use only the TRT-LLM text model (Gemma3ForCausalLM).

## Where TensorRT-LLM lives

- **In the container**: Installed via pip, e.g.  
  `python3 -c "import tensorrt_llm; print(tensorrt_llm.__path__)"`  
  (often `/usr/local/lib/python3.*/site-packages/tensorrt_llm`).
- **On the host (for reference)**:  
  `/home/ubuntu/TensorRT-LLM`  
  You can mount this into the container if you need to change code or run from source.

## How Gemma 3 is implemented in TensorRT-LLM

| Component | Path (in repo) | Role |
|-----------|----------------|------|
| **Text-only model** | `tensorrt_llm/_torch/models/modeling_gemma3.py` | `Gemma3ForCausalLM` – no vision |
| **VLM (vision + text)** | `tensorrt_llm/_torch/models/modeling_gemma3vl.py` | `Gemma3VLM` / `Gemma3ForConditionalGeneration` – wraps text model + vision encoder + projector |
| **HF weight loading** | `tensorrt_llm/_torch/models/checkpoints/hf/gemma3_weight_mapper.py` | Maps both `Gemma3ForCausalLM` and `Gemma3ForConditionalGeneration` checkpoints into the TRT-LLM text model |
| **Gemma 3 1B tests** | `tests/unittest/_torch/modeling/test_modeling_gemma3.py` | 1B text config and parity with HF |
| **1B config (text)** | Same file: `GEMMA3_1B_CONFIG` | `model_type: "gemma3_text"`, `architectures: ["Gemma3ForCausalLM"]` |
| **27B config (VLM)** | Same file: `GEMMA3_27B_CONFIG` | `model_type: "gemma3"`, `architectures: ["Gemma3ForConditionalGeneration"]`, has `text_config` and `vision_config` |

The **4B instruct** checkpoint on Hugging Face is a **VLM** (Gemma3ForConditionalGeneration): it has `text_config` + `vision_config` and vision-related weights. To run it as text-only you must:

1. Build the **text-only** TRT-LLM model (`Gemma3ForCausalLM`) using the **text_config** of the 4B checkpoint.
2. Load only the **text** weights (ignore vision encoder and projector).

## Problem with pointing directly at the VLM checkpoint

If you point `trtllm-serve` (or the loader) at `/models/gemma-3-4b-it` as-is:

- The checkpoint’s `config.json` has `architectures: ["Gemma3ForConditionalGeneration"]`.
- The loader then builds the **VLM** (Gemma3VLM), which expects vision components and is not what you want for text-only.

So you need a **text-only** checkpoint (or equivalent) that:

- Has a config with `architectures: ["Gemma3ForCausalLM"]` and the 4B **text_config** (no `vision_config`).
- Contains only the **text** weights (same keys as in the VLM’s text decoder; vision/mm_projector keys removed or ignored).

## Approach: convert VLM → text-only checkpoint

Use the script in this folder:

```bash
# Inside the container, from /workspace
python convert_gemma3_4b_to_text_only.py /models/gemma-3-4b-it /workspace/gemma-3-4b-it-text
```

It will:

1. Read `config.json` from the VLM checkpoint.
2. Build a **text-only** config (from `text_config` + `architectures: ["Gemma3ForCausalLM"]`, `model_type: "gemma3_text"`).
3. Load the checkpoint’s safetensors, keep only keys that belong to the text decoder (and rename `model.model.*` → `model.*` if needed).
4. Write the new config and weights under `/workspace/gemma-3-4b-it-text`.

Then run TensorRT-LLM (e.g. `trtllm-serve`) with **checkpoint path** = `/workspace/gemma-3-4b-it-text` so that it builds `Gemma3ForCausalLM` and loads only the text weights.

## Serving (after conversion)

The text-only config has `max_position_embeddings: 131072`, so the server defaults to a very large KV cache and can **run out of GPU memory** (e.g. on an 80 GiB GPU). Limit memory by passing `--max_num_tokens` and `--max_seq_len`:

```bash
# Fits ~80 GiB GPU (recommended). Use --host 0.0.0.0 if running in Docker so the host can reach the server.
trtllm-serve /workspace/gemma-3-4b-it-text --max_num_tokens 4096 --max_seq_len 4096 --host 0.0.0.0

# Or stricter (smaller KV cache)
trtllm-serve /workspace/gemma-3-4b-it-text --max_num_tokens 2048 --max_seq_len 2048
```

Plain run (may OOM on single 80 GiB GPU):

```bash
trtllm-serve /workspace/gemma-3-4b-it-text
```

Or use the Python LLM API with the same checkpoint path and equivalent limits so that the loader sees the text-only config and model.

### Run container on a specific host port (e.g. 18000)

From the **host** (not inside the container):

```bash
# Stop any existing container using the image
docker ps -q --filter "ancestor=nvcr.io/nvidia/tensorrt-llm/release:1.1.0" | xargs -r docker stop

# Run on host port 18000 (container still uses 8000 inside); server starts automatically
docker run --rm -d --gpus all --ipc host --ulimit memlock=-1 --ulimit stack=67108864 \
  -p 18000:8000 \
  -v /path/to/gemma3-4b-deployment:/workspace \
  -v /path/to/models:/models \
  -w /workspace \
  nvcr.io/nvidia/tensorrt-llm/release:1.1.0 \
  trtllm-serve /workspace/gemma-3-4b-it-text --max_num_tokens 4096 --max_seq_len 4096 --host 0.0.0.0
```

Wait ~1–2 minutes for the model to load, then from the host:

```bash
curl -s http://localhost:18000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "gemma-3-4b-it-text", "messages": [{"role": "user", "content": "Say hello in one sentence."}], "max_tokens": 64}'
```

Replace `18000` with any free host port; replace `/path/to/...` with your actual paths.

### Benchmark with AIPerf

[AIPerf](https://github.com/ai-dynamo/aiperf) can measure throughput, latency, and token metrics against the OpenAI-compatible endpoint. Example: **150 input tokens, 50 output tokens**.

#### Inside the container (recommended)

With the server running in the same container (e.g. started with the detached `docker run` above), run the benchmark inside that container. The script installs `aiperf` via pip if missing and uses `http://localhost:8000`.

**From the host:**
```bash
# Replace <container_id> with the running container ID (docker ps)
docker exec -it <container_id> /workspace/run_aiperf_inside_container.sh
```

**Or from a shell inside the container** (e.g. after `docker exec -it <container_id> bash`):
```bash
cd /workspace && ./run_aiperf_inside_container.sh
```

Optional args: `./run_aiperf_inside_container.sh [URL] [MODEL]` (defaults: `http://localhost:8000`, `gemma-3-4b-it-text`).

#### On the host

**Install (on host):**
```bash
pip install aiperf
```

**Run benchmark (server must be up, e.g. on port 18000):**
```bash
./run_aiperf_benchmark.sh
# Or: ./run_aiperf_benchmark.sh http://localhost:18000 gemma-3-4b-it-text
```

**Direct `aiperf profile` (150 in, 50 out):**
```bash
aiperf profile --model gemma-3-4b-it-text --url http://localhost:18000 --endpoint-type chat \
  --isl 150 --prompt-input-tokens-stddev 0 --osl 50 --prompt-output-tokens-stddev 0 \
  --concurrency 4 --request-count 50 --streaming
```

Adjust `--concurrency`, `--request-count`, `--benchmark-duration`, or `--request-rate` as needed. See [AIPerf CLI options](https://github.com/ai-dynamo/aiperf/blob/main/docs/cli_options.md).

### Tensor parallel on 2 GPUs (TP=2)

To run the text-only model across two GPUs, set tensor parallel size to 2 and expose only two devices:

```bash
# Inside container (/workspace)
./run_serve_tp2.sh /workspace/gemma-3-4b-it-text 8000
```

Equivalent direct command:

```bash
CUDA_VISIBLE_DEVICES=0,1 trtllm-serve /workspace/gemma-3-4b-it-text \
  --tp_size 2 --max_num_tokens 4096 --max_seq_len 4096 --host 0.0.0.0 --port 8000
```

If your two target GPUs are different indices, set `CUDA_VISIBLE_DEVICES` first (for example `2,3`).

### TP=2 benchmark sweep

After the TP=2 server is healthy, run a multi-concurrency sweep:

```bash
./run_aiperf_benchmark_matrix.sh http://localhost:18000 gemma-3-4b-it-text
```

This writes per-concurrency logs to `artifacts/bench_tp2_<timestamp>/`.

## References in the repo

- **Gemma 3 1B (text)** example and config:  
  `TensorRT-LLM/tests/unittest/_torch/modeling/test_modeling_gemma3.py`  
  (`GEMMA3_1B_CONFIG`, `Gemma3ForCausalLM`, `Gemma3HfWeightMapper`).
- **Config / loader**:  
  `TensorRT-LLM/tensorrt_llm/_torch/model_config.py` (e.g. `from_pretrained`),  
  `TensorRT-LLM/tensorrt_llm/_torch/pyexecutor/model_loader.py` (builds model from config and loads weights).
- **AutoDeploy Gemma 3 1B**:  
  `TensorRT-LLM/examples/auto_deploy/model_registry/configs/gemma3_1b.yaml`  
  (only `max_seq_len: 511`; useful as a minimal reference).
