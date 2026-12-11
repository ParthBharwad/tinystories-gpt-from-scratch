"""Build train/val token files for two pipelines: LEAKY (original) and CLEAN (fixed).

Controlled comparison. Both pipelines are built from the SAME `--n-stories`
stories, so they contain the SAME total text and the SAME tokens. They differ
only in the two things the original repo got wrong:

  BOUNDARY:  leaky explodes stories into paragraphs and shuffles the GLOBAL
             paragraph pool before splitting, so paragraphs of one story land in
             both train and val (leakage). clean shuffles whole stories and
             splits them, so every story is entirely on one side.
  EOS:       leaky appends EOS after every paragraph (teaches ~50-word stories).
             clean appends EOS only at real story ends.

That isolation is what makes "the leaky run looks better" attributable to the
bug rather than to a difference in corpus size, token budget, or ordering.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

EOS = "<|endoftext|>"


def read_stories(path):
    """Split a raw file into whole stories, normalising spaces but PRESERVING
    the paragraph breaks ("\\n\\n") that the leaky reproduction must split on."""
    raw = Path(path).read_text(encoding="utf-8")
    stories = []
    for s in raw.split(EOS):
        paras = [" ".join(p.split()) for p in s.split("\n") if p.strip()]
        if paras:
            stories.append("\n\n".join(paras))
    return stories


def explode(story):
    """Split a story into its (non-empty) paragraphs."""
    return [p.strip() for p in story.split("\n") if p.strip()] or [story]


def build_items(stories, pipeline, seed, val_frac):
    """Return (train_items, val_items, unit, train_src, val_src).

    `train_src` / `val_src` are the SOURCE STORY index of each item. They are the
    ground truth for contamination: a val item is contaminated if its source
    story also appears in train.
    """
    rng = random.Random(seed)
    if pipeline == "clean":
        order = list(range(len(stories)))
        rng.shuffle(order)
        n_val = int(len(stories) * val_frac)
        tr, va = order[n_val:], order[:n_val]
        return ([stories[i] for i in tr], [stories[i] for i in va], "story", tr, va)

    # LEAKY: reproduce the original bug. Explode first, then shuffle the global
    # paragraph pool, then split -- so sibling paragraphs straddle the boundary.
    pool = [(si, p) for si, s in enumerate(stories) for p in explode(s)]
    rng.shuffle(pool)
    n_val = int(len(pool) * val_frac)
    tr, va = pool[n_val:], pool[:n_val]
    return ([p for _, p in tr], [p for _, p in va], "paragraph",
            [si for si, _ in tr], [si for si, _ in va])


def encode_items(tk, items, out_path, eos_id):
    total = 0
    with open(out_path, "wb") as f:
        for i in range(0, len(items), 1000):
            enc = tk.encode_batch(items[i:i + 1000])
            parts = [np.asarray(e.ids + [eos_id], dtype=np.uint16) for e in enc]
            ids = np.concatenate(parts)
            ids.tofile(f)
            total += len(ids)
    return total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/tinystories_raw.txt")
    p.add_argument("--tokenizer", default="data/tokenizer.json")
    p.add_argument("--pipeline", choices=["leaky", "clean"], required=True)
    p.add_argument("--n-stories", type=int, default=4000)
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-split-out", default="data/tokenizer_train.txt")
    p.add_argument("--only-split-text", action="store_true",
                   help="write only the train-split text (used to fit the tokenizer)")
    args = p.parse_args()

    stories = read_stories(args.raw)[:args.n_stories]
    train, val, unit, train_src, val_src = build_items(
        stories, args.pipeline, args.seed, args.val_frac)
    prefix = Path("data") / args.pipeline

    if args.only_split_text:
        Path(args.train_split_out).write_text("\n".join(train), encoding="utf-8")
        print(f"{len(train):,} train-split {unit}s -> {args.train_split_out} "
              f"({len(val):,} held out); fit the tokenizer on this file only")
        return

    tk = Tokenizer.from_file(args.tokenizer)
    eos_id = tk.token_to_id(EOS)
    if eos_id is None:
        raise ValueError(f"tokenizer is missing {EOS}")
    assert tk.get_vocab_size() <= 65536, "uint16 files require vocab <= 65536"

    # Always write TRAIN-split text only, so the tokenizer never sees val text.
    train_text = [p for s in train for p in explode(s)] if unit == "paragraph" else train
    Path(f"{prefix}_tokenizer_train.txt").write_text("\n".join(train_text), encoding="utf-8")

    n_train = encode_items(tk, train, f"{prefix}_train.bin", eos_id)
    n_val = encode_items(tk, val, f"{prefix}_val.bin", eos_id)

    # Ground-truth provenance for the contamination analysis.
    Path(f"{prefix}_train_src.json").write_text(json.dumps(train_src), encoding="utf-8")
    Path(f"{prefix}_val_src.json").write_text(json.dumps(val_src), encoding="utf-8")

    stats = {
        "pipeline": args.pipeline,
        "item_unit": unit,
        "n_stories_source": len(stories),
        "n_train_items": len(train),
        "n_val_items": len(val),
        "eos": "after every item" if unit == "paragraph" else "at story end",
        "train_tokens": int(n_train),
        "val_tokens": int(n_val),
        "mean_tokens_per_item": round(n_train / max(1, len(train)), 1),
        "val_frac": args.val_frac,
        "seed": args.seed,
        "vocab_size": tk.get_vocab_size(),
    }
    out = Path(f"results/data_stats_{args.pipeline}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
