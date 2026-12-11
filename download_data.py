"""Download TinyStories with story boundaries preserved (fixes blocker #1).

The original wrote `example["text"] + "\\n"` per Hugging Face example. Because a
TinyStories example contains internal blank lines, the on-disk file no longer
encoded story boundaries, and the next script split stories into paragraphs.

Here each story is written as:

    <story text with internal newlines collapsed>
    <|endoftext|>
    <blank line>

so the boundary is explicit in the file and cannot be lost.
"""
import argparse
from pathlib import Path

EOS = "<|endoftext|>"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-stories", type=int, default=100_000)
    p.add_argument("--out", default="data/tinystories_raw.txt")
    p.add_argument("--shuffle-buffer", type=int, default=10_000,
                   help="shuffle stream buffer; avoids taking a contiguous, possibly biased slice")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    from datasets import load_dataset

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    print(f"Streaming roneneldan/TinyStories (shuffle buffer {args.shuffle_buffer:,})...")
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    try:
        ds = ds.shuffle(buffer_size=args.shuffle_buffer, seed=args.seed)
    except Exception as e:  # older datasets versions may not support shuffling streams
        print(f"  (stream shuffle unavailable: {e}; continuing in dataset order)")

    n = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for ex in ds:
            # Keep paragraph breaks ("\n\n") intact: they are what the original
            # pipeline wrongly split on, and the leaky reproduction needs them.
            paras = [" ".join(p.split()) for p in ex["text"].split("\n") if p.strip()]
            if not paras:
                continue
            f.write("\n\n".join(paras) + f"\n{EOS}\n")
            n += 1
            if n % 10_000 == 0:
                print(f"  ...{n:,} stories")
            if n >= args.num_stories:
                break
    print(f"Done. Wrote {n:,} stories to {args.out} ({EOS}-separated)")


if __name__ == "__main__":
    main()
