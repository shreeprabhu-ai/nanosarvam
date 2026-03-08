@echo off
cd /d "%~dp0"

call venv\Scripts\activate

python train.py ^
  --tiny ^
  --use_fp16 ^
  --grad_checkpoint ^
  --num_workers 0 ^
  --dataset openai/gsm8k ^
  --dataset_name main ^
  --train_split train ^
  --val_split test ^
  --text_template "Question: {question}\nAnswer: {answer}" ^
  --epochs 5 ^
  --max_val_samples 200 ^
  --wandb_api_key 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

pause
