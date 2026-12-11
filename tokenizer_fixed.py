"""Byte-level BPE tokenizer that actually round-trips (fixes blocker #2).

The original script passed no `initial_alphabet`, so BPE only kept bytes it had
observed: uppercase letters and rare punctuation were silently DELETED
("Hello world!" -> "ello world", and "O" alone encoded to zero tokens).

Passing `initial_alphabet=pre_tokenizers.ByteLevel.alphabet()` forces all 256
byte symbols into the vocabulary, which is what makes byte-level BPE lossless.
"""
import argparse
import sys

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SAMPLE = "Once upon a time, Tim had a little red ball."


def build_tokenizer(corpus_lines, vocab_size):
    tk = Tokenizer(models.BPE(unk_token=None))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # <-- the fix
    )
    tk.train_from_iterator(corpus_lines, trainer=trainer)
    return tk


def assert_lossless(tk, verbose=True):
    """Fail loudly if any input does not decode back to itself."""
    probes = [
        SAMPLE,
        "Hello, World!",           # uppercase + punctuation
        "O",                       # single capital letter
        "AAA BBB CCC",
        "Şükrü café naïve — 😀",   # non-ASCII
        "  double  spaces  ",
        "\n\nnewlines\n\n",
    ]
    bad = []
    for s in probes:
        ids = tk.encode(s).ids
        if not ids:
            bad.append((s, "<empty>"))
            continue
        back = tk.decode(ids)
        if back != s:
            bad.append((s, back))
    if bad:
        msg = "\n".join(f"  {a!r} -> {b!r}" for a, b in bad)
        raise AssertionError(f"Tokenizer is NOT lossless:\n{msg}")
    if verbose:
        print(f"  round-trip check passed on {len(probes)} probes (vocab {tk.get_vocab_size()})")
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/tinystories_raw.txt")
    p.add_argument("--tokenizer-out", default="data/tokenizer.json")
    p.add_argument("--vocab-size", type=int, default=8000)
    p.add_argument("--train-split-out", default="data/tokenizer_train.txt",
                   help="text the tokenizer is fit on; must be TRAIN only (no val stories)")
    args = p.parse_args()

    lines = [ln for ln in open(args.train_split_out, encoding="utf-8") if ln.strip()]
    print(f"Training tokenizer on {len(lines):,} stories from {args.train_split_out}")
    tk = build_tokenizer(lines, args.vocab_size)
    tk.save(args.tokenizer_out)
    print(f"Saved {args.tokenizer_out}")
    try:
        assert_lossless(tk)
    except AssertionError as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
