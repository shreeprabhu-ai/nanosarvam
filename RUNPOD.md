# Running nanosarvam on RunPod

## 1. Create a Pod

1. Go to [runpod.io](https://runpod.io) and click **Deploy**
2. Choose a GPU — recommended for the tiny (~300M) model:
   | GPU | VRAM | Notes |
   |-----|------|-------|
   | RTX 4090 | 24 GB | Best value, ~4× faster than 3060 |
   | RTX 3090 | 24 GB | Good option |
   | A100 40GB | 40 GB | Fastest, most expensive |
   | RTX 4080 | 16 GB | Budget option |
3. Select template: **RunPod PyTorch 2.x** (has CUDA pre-installed)
4. Set **Container Disk**: 20 GB minimum
5. Set **Volume Disk**: 20 GB (persists between restarts)
6. Click **Deploy On-Demand**

---

## 2. Connect to the Pod

Once the pod is running, click **Connect → Start Web Terminal** or use SSH:

```bash
ssh root@<pod-ip> -p <port> -i ~/.ssh/id_rsa
```

---

## 3. Clone the Repo

```bash
git clone https://github.com/cneuralnetwork/nanosarvam.git
cd nanosarvam
```

---

## 4. Install Dependencies

RunPod PyTorch templates already have CUDA + PyTorch. Just install the remaining packages:

```bash
pip install transformers datasets huggingface_hub wandb tqdm bitsandbytes
```

> **Note:** Do NOT reinstall torch — the template version already has CUDA support.

Verify CUDA is available:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 5. Configure the Training Run

Create a `.env` file with your API key (never commit this file):

```bash
echo "WANDB_API_KEY=your_wandb_api_key_here" > .env
```

Edit `runtraining.py` and update the `CONFIG` section:

```python
CONFIG = {
    "dataset":        "openai/gsm8k",
    "dataset_name":   "main",
    "train_split":    "train",
    "val_split":      "test",
    "text_template":  "Question: {question}\nAnswer: {answer}",
    "max_val_samples": 200,

    "tokenizer":      "EleutherAI/gpt-neo-125M",

    "tiny":           True,
    "max_seq_len":    512,

    "epochs":         5,
    "batch_size":     1,
    "accumulation_steps": 16,
    "lr":             1e-4,
    "num_workers":    4,       # RunPod can handle more workers than Windows

    "use_fp16":       True,
    "grad_checkpoint": True,

    "save_dir":       "./checkpoints",
    "save_every":     500,

    "wandb_api_key":  os.environ.get("WANDB_API_KEY"),  # loaded from .env
}
```

---

## 6. Run Training

```bash
python runtraining.py
```

To keep training running after you disconnect:

```bash
nohup python runtraining.py > run.log 2>&1 &
tail -f run.log
```

Or use `tmux`:

```bash
tmux new -s train
python runtraining.py
# Detach with Ctrl+B then D
# Reattach with: tmux attach -t train
```

---

## 7. Monitor Training

- **W&B dashboard:** https://wandb.ai/rickprab-new-horizons-primary-care/nanosarvam
- **Live log:**
  ```bash
  tail -f checkpoints/training_*.log
  ```

---

## 8. Download the Trained Model

After training completes, download `final_model.pt` to your local machine:

```bash
# From your local machine
scp -P <port> root@<pod-ip>:/root/nanosarvam/checkpoints/final_model.pt ./checkpoints/
```

Or use RunPod's built-in file browser under **Connect → File Browser**.

---

## 9. Generate Text

```bash
python generate.py \
  --prompt "Question: Janet has 3 apples and buys 5 more. How many does she have?\nAnswer:" \
  --max_new_tokens 200 \
  --temperature 0.7
```

---

## Tips for RunPod

- **Spot pods** are ~3× cheaper but can be interrupted — use `--resume_from` to continue from a checkpoint
- **Save checkpoints to the volume** (`/workspace/`) not the container disk — volume persists if the pod restarts
- Change `"save_dir"` to `"/workspace/checkpoints"` to use persistent storage
- Stop the pod when not training to avoid charges — your volume is retained
