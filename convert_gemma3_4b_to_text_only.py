#!/usr/bin/env python3
"""
Convert a Gemma 3 VLM checkpoint (e.g. google/gemma-3-4b-it) to a text-only
checkpoint that TensorRT-LLM can load as Gemma3ForCausalLM.

Usage:
  python convert_gemma3_4b_to_text_only.py <input_checkpoint_dir> <output_dir>

Example (inside container with /models and /workspace mounted):
  python convert_gemma3_4b_to_text_only.py /models/gemma-3-4b-it /workspace/gemma-3-4b-it-text

Then run trtllm-serve (or LLM API) with checkpoint_path=<output_dir>.
"""

import argparse
import glob
import json
import os
import shutil


def load_config(input_dir: str) -> dict:
    config_path = os.path.join(input_dir, "config.json")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")
    with open(config_path, "r") as f:
        return json.load(f)


def build_text_only_config(config: dict) -> dict:
    """Build a config that describes the text-only Gemma3ForCausalLM."""
    if "text_config" in config:
        # VLM config: merge text_config with top-level and add required fields
        text = config["text_config"].copy()
        # Merge any top-level keys that belong to the text model
        for k, v in config.items():
            if k in ("text_config", "vision_config", "vision_tower", "mm_projector",
                     "boi_token_index", "eoi_token_index", "image_token_index",
                     "mm_tokens_per_image"):
                continue
            if k not in text:
                text[k] = v
        text["architectures"] = ["Gemma3ForCausalLM"]
        text["model_type"] = "gemma3_text"
        # Defaults expected by Gemma3TextConfig if missing.
        # Gemma 3 (1B and 4B) use head_dim 256; checkpoint k_norm/q_norm are size 256.
        # Gemma 3 4B uses 8 attention heads, 4 KV heads (GQA); o_proj in_features = 8*256 = 2048.
        head_dim = text.get("head_dim", 256)
        num_heads = text.get("num_attention_heads")
        num_kv_heads = text.get("num_key_value_heads")
        if num_heads is None:
            if text["hidden_size"] == 2560:
                num_heads = 8
            else:
                num_heads = text["hidden_size"] // head_dim
        if num_kv_heads is None and text["hidden_size"] == 2560:
            num_kv_heads = 4  # 4B uses GQA with 4 KV heads
        defaults = {
            "attention_bias": False,
            "attention_dropout": 0.0,
            "attn_logit_softcapping": None,
            "bos_token_id": 2,
            "eos_token_id": [1, 106],
            "final_logit_softcapping": None,
            "hidden_activation": "gelu_pytorch_tanh",
            "head_dim": head_dim,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "pad_token_id": 0,
            "query_pre_attn_scalar": text["hidden_size"] // 4,  # heuristic
            "rms_norm_eps": 1e-6,
            "rope_local_base_freq": 10000,
            "rope_theta": 1000000,
            "sliding_window_pattern": text.get("sliding_window", 4),
            "use_cache": True,
            "vocab_size": 262144,
            "max_position_embeddings": 131072,
        }
        for k, v in defaults.items():
            if k not in text or text[k] is None:
                text[k] = v
        if text.get("num_key_value_heads") is None:
            text["num_key_value_heads"] = num_kv_heads if num_kv_heads is not None else text.get("num_attention_heads")
        return text
    elif config.get("model_type") == "gemma3_text" and config.get("architectures") == ["Gemma3ForCausalLM"]:
        return config.copy()
    else:
        raise ValueError(
            "Unsupported config: expected Gemma 3 VLM (with text_config) or text-only gemma3_text."
        )


# HuggingFace Gemma3ForConditionalGeneration uses "language_model.model.*" for the text decoder.
TEXT_PREFIX = "language_model.model."


def text_decoder_key(key: str) -> bool:
    """True if this state_dict key belongs to the text decoder (not vision)."""
    if key.startswith(TEXT_PREFIX):
        if "vision" in key or "mm_projector" in key or "vision_tower" in key:
            return False
        return True
    # Also accept older naming
    if key.startswith("model.model."):
        return True
    if key.startswith("model.") and "vision" not in key and "mm_projector" not in key:
        return True
    return False


def rename_key(key: str) -> str:
    """Map HF key to TRT-LLM expected name (model.*)."""
    if key.startswith(TEXT_PREFIX):
        return "model." + key[len(TEXT_PREFIX) :]
    if key.startswith("model.model."):
        return "model." + key[len("model.model.") :]
    return key


def main():
    parser = argparse.ArgumentParser(
        description="Convert Gemma 3 VLM checkpoint to text-only for TensorRT-LLM."
    )
    parser.add_argument(
        "input_dir",
        type=str,
        help="Path to the VLM checkpoint (e.g. /models/gemma-3-4b-it)",
    )
    parser.add_argument(
        "output_dir",
        type=str,
        help="Path to write the text-only checkpoint (e.g. /workspace/gemma-3-4b-it-text)",
    )
    args = parser.parse_args()

    input_dir = os.path.abspath(args.input_dir)
    output_dir = os.path.abspath(args.output_dir)
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    os.makedirs(output_dir, exist_ok=True)

    # 1. Config
    config = load_config(input_dir)
    text_config = build_text_only_config(config)
    out_config_path = os.path.join(output_dir, "config.json")
    with open(out_config_path, "w") as f:
        json.dump(text_config, f, indent=2)
    print(f"Wrote {out_config_path}")

    # 2. Weights: load all safetensors, keep only text decoder keys
    try:
        import safetensors.torch as safetensors
    except ImportError:
        raise ImportError("safetensors is required: pip install safetensors")

    weight_files = sorted(glob.glob(os.path.join(input_dir, "*.safetensors")))
    if not weight_files:
        raise FileNotFoundError(f"No .safetensors files in {input_dir}")

    text_weights = {}
    for path in weight_files:
        tensors = safetensors.load_file(path)
        for k, v in tensors.items():
            if text_decoder_key(k):
                new_k = rename_key(k)
                text_weights[new_k] = v

    if not text_weights:
        raise RuntimeError(
            "No text decoder weights found. Check that the checkpoint has keys like "
            "'language_model.model.embed_tokens' or 'model.embed_tokens'."
        )
    print(f"Collected {len(text_weights)} text decoder tensors.")

    # VLM checkpoints add extra token embeddings (e.g. image tokens); text-only uses vocab_size.
    vocab_size = text_config.get("vocab_size", 262144)
    for key in list(text_weights.keys()):
        t = text_weights[key]
        if not hasattr(t, "shape") or len(t.shape) < 2:
            continue
        # embed_tokens.weight and lm_head.weight have shape (num_embeddings, hidden_size)
        if "embed_tokens" in key or "lm_head" in key:
            if t.shape[0] > vocab_size:
                text_weights[key] = t[:vocab_size].clone()
                print(f"Sliced {key} from {t.shape[0]} to {vocab_size} rows.")

    # Save in one file (or shard if very large)
    out_safetensors = os.path.join(output_dir, "model.safetensors")
    safetensors.save_file(text_weights, out_safetensors)
    print(f"Wrote {out_safetensors}")

    # 3. Copy tokenizer and generation config so the checkpoint is self-contained
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
    ):
        src = os.path.join(input_dir, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(output_dir, name))
            print(f"Copied {name}")

    print("Done. Use the output directory as the checkpoint path for trtllm-serve or LLM().")


if __name__ == "__main__":
    main()
