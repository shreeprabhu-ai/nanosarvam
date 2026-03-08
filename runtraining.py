"""
nanosarvam — training launcher
Edit the CONFIG section below and run: python runtraining.py
"""

import os
import subprocess
import sys

# Load .env file if present
_env_path = os.path.join(os.path.dirname(__file__), ".env")
if os.path.exists(_env_path):
    with open(_env_path) as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip())

# ---------------------------------------------------------------------------
# CONFIG — edit these values before running
# ---------------------------------------------------------------------------

CONFIG = {
    # --- dataset ---
    "dataset":        "openai/gsm8k",
    "dataset_name":   "main",
    "train_split":    "train",
    "val_split":      "test",
    "text_template":  "Question: {question}\nAnswer: {answer}",
    "text_field":     "text",        # ignored when text_template is set
    "max_samples":    None,          # None = use all train examples
    "max_val_samples": 200,
    "hf_token":       None,          # set if using a gated dataset

    # --- tokenizer ---
    "tokenizer":      "EleutherAI/gpt-neo-125M",

    # --- model ---
    "tiny":           True,          # ~300M param model (fits 6 GB VRAM)
    "max_seq_len":    512,

    # --- training ---
    "epochs":         5,
    "batch_size":     1,
    "accumulation_steps": 16,
    "lr":             1e-4,
    "num_workers":    0,

    # --- memory optimisation ---
    "use_fp16":       True,
    "use_8bit_adam":  False,
    "grad_checkpoint": True,

    # --- checkpointing ---
    "save_dir":       "./checkpoints",
    "save_every":     500,
    "resume_from":    None,          # path to a .pt file to resume from

    # --- wandb ---
    "wandb_project":  "nanosarvam",
    "wandb_run_name": None,          # None = auto-generated
    "wandb_api_key":  os.environ.get("WANDB_API_KEY"),
    "log_every":      10,
}

# ---------------------------------------------------------------------------
# Build command
# ---------------------------------------------------------------------------

def build_command(cfg: dict) -> list[str]:
    cmd = [sys.executable, "train.py"]

    # flags (bool True = include flag, False = omit)
    for flag in ("tiny", "use_fp16", "use_8bit_adam", "grad_checkpoint"):
        if cfg.get(flag):
            cmd.append(f"--{flag}")

    # key-value args
    kv_args = [
        "dataset", "dataset_name", "train_split", "val_split",
        "text_template", "text_field", "max_samples", "max_val_samples",
        "hf_token", "tokenizer", "max_seq_len", "epochs", "batch_size",
        "accumulation_steps", "lr", "num_workers", "save_dir", "save_every",
        "resume_from", "wandb_project", "wandb_run_name", "wandb_api_key",
        "log_every",
    ]
    for key in kv_args:
        value = cfg.get(key)
        if value is not None:
            cmd += [f"--{key}", str(value)]

    return cmd


if __name__ == "__main__":
    cmd = build_command(CONFIG)

    print("=" * 60)
    print("nanosarvam — training launcher")
    print("=" * 60)
    print("Command:")
    print("  " + " \\\n  ".join(cmd))
    print("=" * 60)

    subprocess.run(cmd)
