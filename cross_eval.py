"""The strongest version of the leakage claim: one model, two validation sets.

Instead of comparing two models' val curves (which confounds leakage with
overfitting), evaluate a *single* checkpoint on both held-out sets:

    own val   -- the val file from the pipeline the model was trained on
    clean val -- the story-level clean val file, which the leaky model has
                 never legitimately seen

For the CLEAN model the two numbers should be about equal. For the LEAKY model,
`own val` is far lower than `clean val` -- and that difference is the optimism
caused by leakage, measured within a single model, with no seed spread and no
overfitting confound. That difference is the headline number.

Usage:
    python cross_eval.py --leaky checkpoints/leaky/latest.pt \
                         --clean checkpoints/clean/latest.pt \
                         --tokenizer data/tokenizer.json
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from config import Config
from model import GPT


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
    return model, cfg, state.get("meta", {})


@torch.no_grad()
def eval_on(model, cfg, path, device, batch_size=16, iters=50, seed=1234):
    """Fixed, seed-reproducible estimate so both models see identical batches."""
    data = np.memmap(path, dtype=np.uint16, mode="r")
    n_tokens = len(data)
    if n_tokens < cfg.block_size + 2:
        raise ValueError(f"{path} has {n_tokens} tokens, too few for block {cfg.block_size}")
    g = np.random.default_rng(seed)  # same draws for every model -> paired comparison
    starts = g.integers(0, n_tokens - cfg.block_size - 1, size=batch_size * iters)
    losses = []
    for i in range(iters):
        batch = starts[i * batch_size:(i + 1) * batch_size]
        x = np.stack([data[s:s + cfg.block_size] for s in batch]).astype(np.int64)
        y = np.stack([data[s + 1:s + 1 + cfg.block_size] for s in batch]).astype(np.int64)
        x = torch.from_numpy(x).to(device)
        y = torch.from_numpy(y).to(device)
        with torch.autocast(device_type=device.type,
                            dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, loss, _ = model(x, y)
        losses.append(loss.float().item())
    m = float(np.mean(losses))
    se = float(np.std(losses) / math.sqrt(len(losses)))
    return {"val_loss": round(m, 4), "stderr": round(se, 4),
            "perplexity": round(math.exp(m), 2), "tokens": int(n_tokens)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--leaky", default="checkpoints/leaky/latest.pt")
    p.add_argument("--clean", default="checkpoints/clean/latest.pt")
    p.add_argument("--leaky-val", default="data/leaky_val.bin")
    p.add_argument("--clean-val", default="data/clean_val.bin")
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default="results/cross_eval.json")
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    valsets = {"leaky_val": args.leaky_val, "clean_val": args.clean_val}
    models = {"leaky": args.leaky, "clean": args.clean}

    # Evaluate EVERY model on EVERY val set -> a 2x2 matrix. A single model on two
    # sets would confound leakage with genuine difficulty differences between the
    # two sets; the matrix plus a difference-in-differences controls for that.
    matrix, cfg_used = {}, {}
    for mname, ckpt in models.items():
        if not Path(ckpt).exists():
            print(f"[skip] model '{mname}': {ckpt} not found")
            continue
        model, cfg, meta = load_model(ckpt, device)
        cfg_used[mname] = cfg
        steps = meta.get("step", "?")
        toks = meta.get("tokens_seen", "?")
        print(f"\n=== model: {mname} ({Path(ckpt).name}, step {steps}, {toks} tokens) ===")
        matrix[mname] = {}
        for vname, vpath in valsets.items():
            r = eval_on(model, cfg, vpath, device, iters=args.iters)
            matrix[mname][vname] = r
            print(f"  on {vname:10s}: {r['val_loss']:.4f} "
                  f"(+/- {r['stderr']:.4f}, ppl {r['perplexity']:,})")

    results = {"matrix": matrix}

    if len(matrix) == 2 and all(len(v) == 2 for v in matrix.values()):
        l, c = matrix["leaky"], matrix["clean"]
        # Difference-in-differences: does the LEAKY model gain specifically on the
        # leaky val set, relative to how the CLEAN model does on that same set?
        did = ((l["leaky_val"]["val_loss"] - l["clean_val"]["val_loss"])
               - (c["leaky_val"]["val_loss"] - c["clean_val"]["val_loss"]))
        # Paired standard error of the DiD, from the four per-eval stderrs.
        se = math.sqrt(sum(matrix[m][v]["stderr"] ** 2
                           for m in matrix for v in matrix[m]))
        results["did"] = {
            "did_nats": round(did, 4),
            "did_stderr": round(se, 4),
            "z": round(did / se, 2) if se else None,
            "interpretation": (
                "negative = the leaky model is relatively better on the contaminated "
                "val set than the clean model is on that same set, i.e. leakage inflated "
                "its own-val score"),
        }
        print(f"\n{'='*70}")
        print(f"Difference-in-differences: {did:+.4f} nats  (SE {se:.4f}, z = {did/se:.2f})")
        sig = abs(did) > 2 * se
        print(f"  statistically distinguishable from 0 at 2*SE: {'YES' if sig else 'NO'}")
        if not sig:
            print("  -> at this scale the leakage effect is not measurable; report it as")
            print("     'not detected', not as 'small'.")
        print(f"{'='*70}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
