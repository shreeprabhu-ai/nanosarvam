"""
nanosarvam — generation script
Load a trained checkpoint and sample text.
"""

import argparse
import torch
from transformers import AutoTokenizer

from model import CustomMoEModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="nanosarvam — generate text from a trained checkpoint",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=str, default="./checkpoints/final_model.pt",
                        help="Path to the .pt checkpoint file")
    parser.add_argument("--tokenizer", type=str, default="EleutherAI/gpt-neo-125M",
                        help="Hugging Face tokenizer (must match the one used during training)")
    parser.add_argument("--prompt", type=str, default="Once upon a time",
                        help="Text prompt to condition generation on")
    parser.add_argument("--max_new_tokens", type=int, default=200,
                        help="Maximum number of new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="Sampling temperature (1.0 = neutral, <1.0 = sharper, >1.0 = more random)")
    parser.add_argument("--top_k", type=int, default=50,
                        help="Keep only the top-k tokens at each step (0 = disabled)")
    parser.add_argument("--top_p", type=float, default=0.95,
                        help="Nucleus sampling: keep tokens whose cumulative prob <= top_p (1.0 = disabled)")
    parser.add_argument("--repetition_penalty", type=float, default=1.1,
                        help="Penalise tokens that already appear in the context (1.0 = disabled)")
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def apply_repetition_penalty(logits: torch.Tensor, input_ids: torch.Tensor, penalty: float) -> torch.Tensor:
    """Down-scale logits for tokens already present in the context."""
    for token_id in input_ids[0].unique():
        if logits[0, token_id] > 0:
            logits[0, token_id] /= penalty
        else:
            logits[0, token_id] *= penalty
    return logits


def sample_next_token(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
    """Sample one token from logits using temperature + top-k + top-p (nucleus)."""
    logits = logits / max(temperature, 1e-8)

    # Top-k filtering
    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        kth_value = torch.topk(logits, top_k).values[..., -1, None]
        logits = logits.masked_fill(logits < kth_value, float("-inf"))

    # Top-p (nucleus) filtering
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        # Remove tokens once cumulative prob exceeds top_p (shift by 1 to keep the token that pushed it over)
        sorted_indices_to_remove = cumulative_probs - torch.softmax(sorted_logits, dim=-1) > top_p
        sorted_logits[sorted_indices_to_remove] = float("-inf")
        logits = sorted_logits.scatter(-1, sorted_indices, sorted_logits)

    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def generate(
    model: CustomMoEModel,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    eos_token_id: int,
) -> torch.Tensor:
    for _ in range(max_new_tokens):
        # Trim context to model's max sequence length
        ctx = input_ids[:, -model.args.max_seq_len:]
        logits = model(ctx)[:, -1, :]  # [1, vocab_size]

        if repetition_penalty != 1.0:
            logits = apply_repetition_penalty(logits, input_ids, repetition_penalty)

        next_token = sample_next_token(logits, temperature, top_k, top_p)
        input_ids = torch.cat([input_ids, next_token], dim=1)

        if next_token.item() == eos_token_id:
            break

    return input_ids


def main() -> None:
    args = parse_args()

    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    config = ckpt["config"]

    model = CustomMoEModel(config).to(args.device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Model loaded ({sum(p.numel() for p in model.parameters()):,} params) on {args.device}")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    tokenizer.pad_token = tokenizer.eos_token

    input_ids = tokenizer(args.prompt, return_tensors="pt").input_ids.to(args.device)

    print(f"\nPrompt: {args.prompt!r}")
    print(f"Settings: temp={args.temperature}, top_k={args.top_k}, top_p={args.top_p}, "
          f"rep_penalty={args.repetition_penalty}\n")
    print("-" * 60)

    output_ids = generate(
        model=model,
        input_ids=input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        eos_token_id=tokenizer.eos_token_id,
    )

    generated = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    print(generated)
    print("-" * 60)


if __name__ == "__main__":
    main()
