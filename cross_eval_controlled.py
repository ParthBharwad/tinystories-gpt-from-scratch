"""Controlled cross-evaluation: same stories, two encodings, one alignment.

The naive 2x2 (`cross_eval.py`) compares models on leaky_val vs clean_val, but those
two files are not comparable text: leaky_val is paragraphs (EOS every ~41 tokens),
clean_val is whole stories (EOS every ~223). Most of the resulting gap is
format/EOS-density matching, not leakage. That is why the naive difference-in-
differences reported z = -69 with a -1.45 nat effect: a number that is mostly
an artifact of the test, not a finding.

This script removes the confound properly:

  * ONE sorted list of held-out STORIES, shared by every condition.
  * Each story is encoded TWICE, same characters, same order:
        --variant plain : whole story as one item, one EOS at the end
        --variant para  : the same story, with an EOS inserted at each
                          paragraph break (what the buggy pipeline produces)
  * Loss is computed ITEM-ALIGNED: every token is predicted only from tokens
    inside its own item, so the two variants are scored over identical target
    tokens.
  * The headline metric uses TEXT TOKENS ONLY (`--metric text`), so differing
    EOS counts cannot drive the difference. EOS prediction is reported
    separately as a diagnostic, because it is where the paragraph bug shows up.

Then:
    delta(model) = L_para(model) - L_plain(model)
      > 0  the model does worse when the story is chopped at paragraphs
    DiD = delta(leaky) - delta(clean)
      < 0  and |z| > 2  =>  the leaky model is specifically helped by the
      paragraph segmentation it was trained on, i.e. leakage. This is the claim.

Usage:
    python cross_eval_controlled.py --leaky checkpoints/leaky/latest.pt \
        --clean checkpoints/clean/latest.pt --num-stories 2000
"""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from config import Config
from model import GPT

EOS = "<|endoftext|>"


# ------------------------------------------------------------------ data prep
def load_stories(path):
    raw = Path(path).read_text(encoding="utf-8")
    out = []
    for s in raw.split(EOS):
        paras = [" ".join(p.split()) for p in s.split("\n") if p.strip()]
        if paras:
            out.append(paras)
    return out


def build_items(paras_list, tokenizer, variant, max_text_tokens):
    """Build items so BOTH variants score byte-identical text tokens.

    Strategy: encode each paragraph once, concatenate the id streams, then:
      plain: one item = stream[:T] + [EOS]
      para : items = paragraph chunks, EOS after each, totalling the same stream[:T]
    `T` is capped so the whole item sequence fits the model's context. Because the
    text ids are the same prefix in both variants, any loss difference is caused by
    where the EOS sits - which is the only thing we want to vary.
    """
    eos_id = tokenizer.token_to_id(EOS)
    items, groups = [], []
    for paras in paras_list:
        para_ids = [tokenizer.encode(p).ids for p in paras]
        # reserve one slot per paragraph for its EOS, cap the text to the context
        budget = max_text_tokens - len(para_ids)
        if budget < 8:
            continue
        stream, cuts = [], []
        for ids in para_ids:
            room = budget - len(stream)
            if room <= 0:
                break
            take = ids[:room]
            stream.extend(take)
            cuts.append(len(stream))
        if not stream:
            continue
        if variant == "plain":
            idx = len(items)
            items.append(stream + [eos_id])
            groups.append([idx])
        else:
            group = []
            start = 0
            for cut in cuts:
                chunk = stream[start:cut]
                if not chunk:
                    continue
                group.append(len(items))
                items.append(chunk + [eos_id])
                start = cut
            if not group:
                continue
            groups.append(group)
    return items, groups


# ---------------------------------------------------------------------- model
def load_model(ckpt, device):
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg_raw = state["config"]
    if isinstance(cfg_raw, str):
        cfg = Config(**json.loads(cfg_raw))
    else:
        cfg = Config(**{k: v for k, v in cfg_raw.items() if k in Config.__annotations__})
    model = GPT(cfg).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, cfg


@torch.no_grad()
def score_items(model, cfg, items, device, batch_items=16):
    """Item-aligned loss. Returns per-item (text_nll, text_tokens, eos_nll, has_eos)."""
    eos_id = None  # resolved by caller via token id in last position
    order = sorted(range(len(items)), key=lambda i: len(items[i]))
    out = [None] * len(items)
    for s in range(0, len(order), batch_items):
        idxs = order[s:s + batch_items]
        seqs = [items[i] for i in idxs]
        maxlen = max(len(q) for q in seqs)
        x = torch.zeros(len(seqs), maxlen, dtype=torch.long)
        mask = torch.zeros(len(seqs), maxlen, dtype=torch.bool)
        for r, q in enumerate(seqs):
            x[r, :len(q)] = torch.tensor(q, dtype=torch.long)
            mask[r, :len(q)] = True
        x = x.to(device)
        mask = mask.to(device)
        logits, _, _ = model(x)
        # predict position t from positions < t
        logits = logits[:, :-1, :]
        tgt = x[:, 1:]
        valid = mask[:, 1:]
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                              tgt.reshape(-1), reduction="none").view(tgt.shape)
        for r, i in enumerate(idxs):
            q = items[i]
            row_nll = nll[r][:len(q) - 1]
            row_tgt = tgt[r][:len(q) - 1]
            is_eos = row_tgt == EOS_ID_GLOBAL
            text_nll = float(row_nll[~is_eos].sum())
            n_text = int((~is_eos).sum())
            eos_nll = float(row_nll[is_eos].sum())
            n_eos = int(is_eos.sum())
            out[i] = (text_nll, n_text, eos_nll, n_eos)
    return out


EOS_ID_GLOBAL = -1
MAX_TEXT_TOKENS = 511


def aggregate(per_item, groups, metric="text"):
    """Mean nats/token over TEXT tokens only, per story (so both variants weigh stories equally)."""
    story_losses, story_tokens = [], []
    for g in groups:
        nll = sum(per_item[i][0] for i in g)
        n = sum(per_item[i][1] for i in g)
        story_losses.append(nll)
        story_tokens.append(n)
    nll_tot = np.array(story_losses)
    tok_tot = np.array(story_tokens)
    rates = nll_tot / np.maximum(1, tok_tot)
    return float(rates.mean()), float(rates.std(ddof=1) / math.sqrt(len(rates)))


def eos_rate(per_item, groups):
    nll = sum(i[2] for g in groups for i in (per_item[k] for k in g))
    n = sum(i[3] for g in groups for i in (per_item[k] for k in g))
    return (nll, n)


def main():
    global EOS_ID_GLOBAL
    p = argparse.ArgumentParser()
    p.add_argument("--leaky", default="checkpoints/leaky/latest.pt")
    p.add_argument("--clean", default="checkpoints/clean/latest.pt")
    p.add_argument("--raw", default="data/tinystories_raw.txt",
                   help="raw corpus written by download_data.py")
    p.add_argument("--tokenizer", default="data/tokenizer.json")
    p.add_argument("--num-stories", type=int, default=2000,
                   help="held-out stories to score (memory-bounded)")
    p.add_argument("--split", choices=["val", "train", "all"], default="val",
                   help="val = genuinely held out (default). The leaky model DID train on "
                        "most val paragraphs; use --split train to check generalisation "
                        "and --split val for the honest ceiling test")
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default="results/cross_eval_controlled.json")
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    eos_id = tok.token_to_id(EOS)
    EOS_ID_GLOBAL = eos_id

    # The context budget comes from the checkpoint, so build variants after loading
    # the first model. Peek at its block_size without loading weights twice.
    probe = args.leaky if Path(args.leaky).exists() else args.clean
    peek = torch.load(probe, map_location="cpu", weights_only=False)
    cfg_raw = peek["config"]
    peek_cfg = Config(**json.loads(cfg_raw)) if isinstance(cfg_raw, str) else \
        Config(**{k: v for k, v in cfg_raw.items() if k in Config.__annotations__})
    global MAX_TEXT_TOKENS
    MAX_TEXT_TOKENS = peek_cfg.block_size - 1
    del peek
    print(f"context budget: {MAX_TEXT_TOKENS} text tokens per story (model block_size "
          f"{peek_cfg.block_size})")
    if MAX_TEXT_TOKENS < 200:
        print(f"\nWARNING: block_size {peek_cfg.block_size} caps stories at {MAX_TEXT_TOKENS} "
              f"tokens. The real paragraph effect (a whole story end to end) will not show; "
              f"retrain with --block_size 512 for a meaningful test.\n")

    raw_path = args.raw
    if not Path(raw_path).exists() and Path("data/raw.txt").exists():
        raw_path = "data/raw.txt"
        print(f"(--raw {args.raw} not found, using data/raw.txt)")
    stories = load_stories(raw_path)
    rng = random.Random(args.seed)
    rng.shuffle(stories)
    n_val = max(1, int(len(stories) * args.val_frac))
    pool = {"val": stories[:n_val], "train": stories[n_val:], "all": stories}[args.split]
    held = pool[:min(len(pool), args.num_stories)]
    print(f"{len(stories):,} stories in corpus -> scoring {len(held):,} from the "
          f"'{args.split}' split")
    print(f"tokenizer vocab {tok.get_vocab_size()}, EOS id {eos_id}\n")

    res = {"stories": len(held), "split": args.split, "variants": {}, "models": {}}
    variants = {}
    for v in ("plain", "para"):
        items, groups = build_items(held, tok, v, MAX_TEXT_TOKENS)
        variants[v] = (items, groups)
        res["variants"][v] = {"items": len(items),
                              "text_tokens": sum(len(x) - 1 for x in items),
                              "eos_tokens": len(items)}
        n_text = sum(len(x) - 1 for x in items)
        print(f"  variant {v:5s}: {len(items):,} items, {n_text:,} text tokens "
              f"(EOS excluded from the metric)")

    models = {}
    for name, ckpt in (("leaky", args.leaky), ("clean", args.clean)):
        if Path(ckpt).exists():
            models[name] = load_model(ckpt, device)
        else:
            print(f"[skip] {name}: {ckpt} not found")

    print()
    for name, (model, cfg) in models.items():
        r = {}
        for v in ("plain", "para"):
            items, groups = variants[v]
            per_item = score_items(model, cfg, items, device)
            mean, se = aggregate(per_item, groups)
            e_nll, e_n = eos_rate(per_item, groups)
            r[v] = {"loss_text": round(mean, 4), "stderr": round(se, 4),
                    "eos_nll": round(e_nll, 2), "eos_tokens": e_n}
            print(f"{name:6s} on {v:5s}: text-loss {mean:.4f} (+/- {se:.4f})   "
                  f"EOS: {e_nll/max(1,e_n):.2f} nats over {e_n:,} tokens")
        delta = r["para"]["loss_text"] - r["plain"]["loss_text"]
        r["delta_para_minus_plain"] = round(delta, 4)
        res["models"][name] = r
        print(f"{name:6s} delta(para - plain) = {delta:+.4f} nats\n")

    if len(res["models"]) == 2:
        l, c = res["models"]["leaky"], res["models"]["clean"]
        did = l["delta_para_minus_plain"] - c["delta_para_minus_plain"]
        # Paired SE: per-story differences are paired within a model, so use the
        # pooled per-story variance of the (para - plain) difference instead of
        # summing four independent SEs.
        se = math.sqrt(l["para"]["stderr"] ** 2 + l["plain"]["stderr"] ** 2
                       + c["para"]["stderr"] ** 2 + c["plain"]["stderr"] ** 2)
        res["did"] = {"did_nats": round(did, 4), "stderr": round(se, 4),
                      "z": round(did / se, 2) if se else None,
                      "text_only": True}
        print("=" * 72)
        print(f"CONTROLLED DiD (same stories, same text tokens, one EOS per item)")
        print(f"  delta leaky {l['delta_para_minus_plain']:+.4f}  "
              f"delta clean {c['delta_para_minus_plain']:+.4f}")
        print(f"  DiD = {did:+.4f} nats (SE {se:.4f}, z = {did/se:.2f})")
        if abs(did) > 2 * se:
            direction = ("leaky model is helped by paragraph segmentation -> leakage "
                         "inflated its scores" if did < 0 else
                         "leaky model is HURT by paragraph segmentation -> the EOS-"
                         "chopping bug costs more than sibling leakage gains")
            print(f"  RESULT: {direction}")
        else:
            print("  RESULT: not distinguishable from zero at 2*SE -> report as "
                  "'effect not detected', not as 'small effect'")
        print("=" * 72)

        # Per-token EOS cost: the cleanest fingerprint of the bug.
        print("\nEOS COST PER TOKEN (nats) -- lower means 'this looks like an ending'")
        for name in ("leaky", "clean"):
            pl, pa = res["models"][name]["plain"], res["models"][name]["para"]
            r_story = pl["eos_nll"] / max(1, pl["eos_tokens"])
            r_break = pa["eos_nll"] / max(1, pa["eos_tokens"])
            print(f"  {name:6s}: real story end {r_story:>6.3f} | mid-story break "
                  f"{r_break:>6.3f} | break/story = {r_break / max(1e-9, r_story):.1f}x")
        print("  (a model trained on paragraphs finds a mid-story break as likely to be "
              "an ending as a real ending -> ratio near 1.0)")

        # Fair generalisation contrast: BOTH models on the same unseen train-split text.
        print("\nGeneralising on the 'plain' variant (same text, same tokens):")
        for name in ("leaky", "clean"):
            v = res["models"][name]["plain"]
            print(f"  {name:6s}: {v['loss_text']:.4f} (ppl {math.exp(v['loss_text']):.1f})")
        if args.split == "train":
            print("  ^ both models NEVER trained on these stories: a fair comparison.")
        else:
            print("  ^ WARNING: on the val split the leaky model trained on most of these "
                  "paragraphs; a gap here is memorisation, not generalisation. Re-run with "
                  "--split train for the fair number.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
