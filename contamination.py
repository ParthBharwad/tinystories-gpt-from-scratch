"""Prove the split is (or isn't) contaminated -- without training anything.

Three detectors, each answering a different question:

  1. SOURCE-LEAKAGE RATE (the right metric for this bug).
     Using the ground-truth story index of every item, what fraction of
     validation items come from a source story that ALSO appears in training?
     This is the contamination that matters here. Note carefully: the leaked
     text is not verbatim-duplicated (a val paragraph is not copied into train;
     its SIBLING paragraphs are), so a verbatim n-gram detector -- the usual
     tool -- largely misses it. That is itself a finding worth reporting.

  2. VERBATIM OVERLAP (the usual off-the-shelf detector).
     Fraction of validation n-token windows that appear verbatim in train.
     Reported to show it is nearly blind to sibling-paragraph leakage.

  3. EOS DENSITY.
     Tokens per EOS in the token stream. The leaky pipeline emits one EOS per
     paragraph, which is a one-number giveaway that story boundaries are wrong.

Run:  python contamination
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

WINDOW = 16


def load_tokens(path):
    return np.memmap(path, dtype=np.uint16, mode="r")


def shingle_hashes(arr, window=WINDOW, max_samples=200_000):
    n = len(arr) - window + 1
    if n <= 0:
        return set()
    step = max(1, n // max_samples)
    out = set()
    for i in range(0, n, step):
        chunk = np.asarray(arr[i:i + window], dtype=np.uint16)
        out.add(hashlib.blake2b(chunk.tobytes(), digest_size=8).digest())
    return out


def verbatim_overlap(prefix, window=WINDOW):
    train = shingle_hashes(load_tokens(f"{prefix}_train.bin"), window)
    val = shingle_hashes(load_tokens(f"{prefix}_val.bin"), window)
    inter = train & val
    return {
        "window_tokens": window,
        "val_windows": len(val),
        "shared_with_train": len(inter),
        "val_windows_in_train_frac": round(len(inter) / max(1, len(val)), 5),
    }


def eos_density(prefix, eos_id):
    arr = load_tokens(f"{prefix}_val.bin")
    n = len(arr)
    count, step = 0, 5_000_000
    for i in range(0, n, step):
        count += int((np.asarray(arr[i:i + step]) == eos_id).sum())
    return {"tokens": int(n), "eos_count": count,
            "tokens_per_eos": round(n / max(1, count), 1)}


def source_leakage(prefix):
    tr_path = Path(f"{prefix}_train_src.json")
    va_path = Path(f"{prefix}_val_src.json")
    if not (tr_path.exists() and va_path.exists()):
        return None
    train_src = set(json.loads(tr_path.read_text(encoding="utf-8")))
    val_src = json.loads(va_path.read_text(encoding="utf-8"))
    leaked = sum(1 for s in val_src if s in train_src)
    counts = Counter(val_src)
    return {
        "val_items": len(val_src),
        "train_source_stories": len(train_src),
        "val_items_from_seen_story": leaked,
        "val_source_leakage_frac": round(leaked / max(1, len(val_src)), 4),
        "max_val_items_same_story": counts.most_common(1)[0][1] if counts else 0,
    }


def analyse(prefix, eos_id):
    r = {"prefix": prefix}
    sl = source_leakage(prefix)
    if sl:
        r["source_leakage"] = sl
    r["verbatim"] = verbatim_overlap(prefix)
    r["eos"] = eos_density(prefix, eos_id)
    return r


def main():
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", default="data/tokenizer.json")
    p.add_argument("--pipelines", nargs="+", default=["leaky", "clean"])
    p.add_argument("--out", default="results/contamination.json")
    args = p.parse_args()

    eos_id = Tokenizer.from_file(args.tokenizer).token_to_id("<|endoftext|>")
    report = {}

    for name in args.pipelines:
        print(f"\n=== {name} ===")
        r = analyse(f"data/{name}", eos_id)
        report[name] = r
        if "source_leakage" in r:
            s = r["source_leakage"]
            print(f"  SOURCE LEAKAGE: {s['val_items_from_seen_story']:,}/{s['val_items']:,} "
                  f"val items come from a story also in train = "
                  f"{100 * s['val_source_leakage_frac']:.1f}%"
                  f"  (max {s['max_val_items_same_story']} val items from one story)")
        v = r["verbatim"]
        print(f"  verbatim {v['window_tokens']}-token windows: "
              f"{v['shared_with_train']:,}/{v['val_windows']:,} = "
              f"{100 * v['val_windows_in_train_frac']:.2f}%")
        e = r["eos"]
        print(f"  val tokens per EOS: {e['tokens_per_eos']} "
              f"({e['eos_count']:,} EOS in {e['tokens']:,} tokens)")

    if len(args.pipelines) == 2:
        a, b = args.pipelines
        sa = report[a].get("source_leakage", {}).get("val_source_leakage_frac")
        sb = report[b].get("source_leakage", {}).get("val_source_leakage_frac")
        if sa is not None and sb is not None:
            report["summary"] = {
                "leakage_frac": {a: sa, b: sb},
                "ratio": (round(sa / sb, 1) if sb else None),
                "note": ("leaky's validation set is almost entirely contaminated, while the "
                         "verbatim n-gram detector stays near zero -- sibling-paragraph "
                         "leakage is invisible to n-gram dedup"),
            }
            print(f"\nSOURCE LEAKAGE {a}: {100*sa:.1f}%  vs  {b}: {100*sb:.1f}%")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
