"""Make the trained model write a story.

Examples:
    python generate.py
    python generate.py --prompt "Once upon a time, a little fox"
    python generate.py --checkpoint checkpoints/leaky/latest.pt --prompt "One day"
    python generate.py --temperature 0.7 --max-new-tokens 150

Uses the KV-cached sampler (identical output to the naive one, but faster).
"""
import argparse
import json
from pathlib import Path

import torch

from config import Config
from model import GPT


def load_model(ckpt, device):
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    raw = state["config"]
    if isinstance(raw, str):
        cfg = Config(**json.loads(raw))
    else:
        cfg = Config(**{k: v for k, v in raw.items() if k in Config.__annotations__})
    model = GPT(cfg).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=None,
                   help="default: checkpoints/clean/latest.pt, else checkpoints/leaky/latest.pt")
    p.add_argument("--tokenizer", default="data/tokenizer.json")
    p.add_argument("--prompt", default="Once upon a time")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--min-new-tokens", type=int, default=30,
                   help="suppress end-of-story until this many tokens (stops 3-word stories)")
    p.add_argument("--temperature", type=float, default=0.85)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--show-tokens", action="store_true",
                   help="print how the prompt was tokenized (diagnoses junk continuations)")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    ckpt = args.checkpoint
    if ckpt is None:
        for candidate in ("checkpoints/clean/latest.pt", "checkpoints/leaky/latest.pt"):
            if Path(candidate).exists():
                ckpt = candidate
                break
    if ckpt is None or not Path(ckpt).exists():
        raise SystemExit(
            "No checkpoint found. Train one first:\n"
            "  python train.py --run clean --tokens-seen 20000000\n"
            "or point at one explicitly with --checkpoint <path>")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg = load_model(ckpt, device)

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    eos_id = tok.token_to_id("<|endoftext|>")

    # Trailing/duplicate whitespace tokenizes to repeated bare-space tokens, a context
    # the model barely saw in training -> it emits letter soup. Normalise, and say so.
    prompt = args.prompt
    normalised = " ".join(prompt.split()) if prompt.strip() else prompt
    if prompt.endswith(" ") and not prompt.endswith("  "):
        normalised = prompt  # single trailing space is fine and helps continuation
    elif normalised != prompt:
        print(f"note: prompt had irregular whitespace, normalised to {normalised!r}")
        prompt = normalised

    ids = tok.encode(prompt).ids
    if not ids:
        raise SystemExit(f"Prompt {prompt!r} encoded to zero tokens; try other characters.")
    if args.show_tokens:
        print(f"prompt tokens: {tok.encode(prompt).tokens}")
        if len(ids) >= 2 and ids[-1] == ids[-2]:
            print("  ^ the prompt ends in a repeated token (often a bare space); this is a")
            print("    context the model rarely saw, and it tends to answer with letter soup.")

    torch.manual_seed(args.seed)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    print(f"checkpoint: {ckpt}")
    print(f"model: {model.count_parameters():,} params, {cfg.n_layer} layers, "
          f"context {cfg.block_size} | device: {device.type}\n")

    with torch.inference_mode():
        out = model.generate_with_cache(
            idx, args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k if args.top_k > 0 else None,
            top_p=args.top_p,
            eos_token_id=eos_id,
            min_new_tokens=args.min_new_tokens)

    print("-" * 70)
    print(tok.decode(out[0].tolist()).strip())
    print("-" * 70)
    print(f"{out.size(1) - idx.size(1)} new tokens | "
          f"temp {args.temperature} top-k {args.top_k} top-p {args.top_p}")


if __name__ == "__main__":
    main()
