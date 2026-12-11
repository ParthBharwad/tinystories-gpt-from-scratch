"""Trainer for the leaky-vs-clean experiment.

Both runs get the SAME seed, SAME architecture, SAME step count. The only
intended difference is the data pipeline. Because the leaky pipeline produces
much shorter items (paragraphs) it also produces more tokens per story; we
therefore match on *tokens seen* (--tokens-seen) rather than on steps, so
"the leaky run looked better" cannot be dismissed as "the leaky run saw more
text". Tokens-per-step is logged so you can audit this.

Outputs, per run:
    results/{run}/metrics.jsonl   one JSON record per log/eval line
    results/{run}/summary.json    final losses, tokens seen, timings
    checkpoints/{run}/latest.pt   last state (includes a JSON config string)

Works on CPU (slow) and CUDA. Designed so a reviewer can re-run it anywhere.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from config import Config
from model import GPT


# --------------------------------------------------------------------- utils
def _safe_console():
    """Never let a cp1252 console kill a multi-hour run over an unprintable char."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_tokens(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run prepare_data.py first")
    data = np.memmap(path, dtype=np.uint16, mode="r")
    if len(data) < 2:
        raise ValueError(f"{path} has fewer than 2 tokens")
    return data


def get_batch(data, batch_size, block_size, device):
    hi = len(data) - block_size - 1
    if hi <= 1:
        raise ValueError(f"data has {len(data)} tokens, too few for block_size {block_size}")
    starts = np.random.randint(0, hi, size=batch_size)
    x = np.stack([data[s:s + block_size] for s in starts]).astype(np.int64, copy=False)
    y = np.stack([data[s + 1:s + 1 + block_size] for s in starts]).astype(np.int64, copy=False)
    return (torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(y).to(device, non_blocking=True))


def get_lr(step, cfg):
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / max(1, cfg.warmup_steps)
    if step >= cfg.max_steps:
        return cfg.learning_rate * cfg.min_lr_ratio
    prog = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    return cfg.learning_rate * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio)
                                * 0.5 * (1 + math.cos(math.pi * prog)))


def lr_for_token_budget(cfg, tokens_seen, tokens_total):
    """Cosine schedule driven by tokens, not steps, so runs are comparable."""
    frac = min(1.0, tokens_seen / max(1, tokens_total))
    if frac * tokens_total < cfg.warmup_steps * cfg.micro_batch_size * cfg.grad_accum_steps * cfg.block_size:
        return cfg.learning_rate * min(1.0, max(1e-8, frac * 20))
    return cfg.learning_rate * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio)
                                * 0.5 * (1 + math.cos(math.pi * frac)))


@torch.no_grad()
def estimate_loss(model, data, cfg, device, amp_dtype, micro, iters):
    was_training = model.training
    model.eval()
    losses = torch.zeros(iters)
    for k in range(iters):
        x, y = get_batch(data, micro, cfg.block_size, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype,
                            enabled=(device.type == "cuda")):
            _, loss, _ = model(x, y)
        losses[k] = loss.float().item()
    model.train(was_training)
    return float(losses.mean())


def save_checkpoint(path, step, model, optimizer, cfg, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": json.dumps(vars(cfg)),   # JSON string, not a pickled dict
        "meta": meta,
    }, tmp)
    tmp.replace(path)


# ---------------------------------------------------------------------- main
def main():
    _safe_console()
    defaults = Config()
    p = argparse.ArgumentParser()
    for name, value in vars(defaults).items():
        if isinstance(value, bool):
            p.add_argument(f"--{name}", action=argparse.BooleanOptionalAction, default=value)
        elif isinstance(value, int):
            p.add_argument(f"--{name}", type=int, default=value)
        elif isinstance(value, float):
            p.add_argument(f"--{name}", type=float, default=value)
        else:
            p.add_argument(f"--{name}", type=str, default=value)
    p.add_argument("--run", required=True, help="name, e.g. leaky / clean")
    p.add_argument("--pipeline", default=None, help="data prefix; default data/{run}")
    p.add_argument("--tokens-seen", type=int, default=2_000_000,
                   help="stop when this many training tokens have been consumed (both runs)")
    p.add_argument("--eval-every-tokens", type=int, default=100_000)
    p.add_argument("--eval-iters", type=int, default=20)
    p.add_argument("--device", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--demo", action="store_true",
                   help="tiny config for CPU smoke runs: verifies the harness, NOT the science")
    args = p.parse_args()

    cfg = Config(**{k: getattr(args, k) for k in vars(defaults)})
    if args.demo:
        cfg.n_layer, cfg.n_embd, cfg.n_head = 2, 64, 4
        # only shrink the context if the user didn't ask for something specific
        if cfg.block_size == Config().block_size:
            cfg.block_size = 128
    seed_everything(cfg.seed)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if cfg.dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
            print("WARNING: no bf16 support; falling back to float16")
            cfg.dtype = "float16"
    amp_dtype = torch.bfloat16 if cfg.dtype == "bfloat16" else torch.float16
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    prefix = args.pipeline or f"data/{args.run}"
    run_dir = Path("results") / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    ckpt_dir = Path("checkpoints") / args.run

    train_data = load_tokens(f"{prefix}_train.bin")
    val_data = load_tokens(f"{prefix}_val.bin")

    print(f"run={args.run}  device={device}  amp={cfg.dtype if use_amp else 'fp32'}")
    print(f"  tokens: train={len(train_data):,} val={len(val_data):,}")
    print(f"  budget: {args.tokens_seen:,} training tokens | micro {cfg.micro_batch_size} "
          f"x accum {cfg.grad_accum_steps} x block {cfg.block_size}")

    model = GPT(cfg).to(device)
    model.use_checkpointing = cfg.use_grad_checkpointing
    n_params = model.count_parameters()
    print(f"  parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    try:
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                      betas=(0.9, 0.95), weight_decay=cfg.weight_decay,
                                      fused=(device.type == "cuda"))
    except (RuntimeError, TypeError):
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                      betas=(0.9, 0.95), weight_decay=cfg.weight_decay)

    micro, accum = cfg.micro_batch_size, cfg.grad_accum_steps
    tokens_per_step = micro * accum * cfg.block_size
    effective_sequences = micro * accum
    total_steps = max(1, args.tokens_seen // tokens_per_step)
    cfg.max_steps = total_steps  # keeps the LR schedule definitions coherent

    start_step, tokens_seen = 0, 0
    best_val = float("inf")
    if args.resume and (ckpt_dir / "latest.pt").exists():
        state = torch.load(ckpt_dir / "latest.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = state["step"] + 1
        tokens_seen = state["meta"].get("tokens_seen", 0)
        best_val = state["meta"].get("best_val", best_val)
        print(f"  resumed from step {start_step} ({tokens_seen:,} tokens)")

    t0 = time.time()
    model.train()
    log_every = cfg.log_every

    def record(obj):
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj) + "\n")

    if start_step == 0:
        record({"event": "start", "run": args.run, "params": n_params,
                "tokens_budget": args.tokens_seen, "tokens_per_step": tokens_per_step,
                "train_tokens": int(len(train_data)), "val_tokens": int(len(val_data)),
                "device": str(device), "dtype": cfg.dtype if use_amp else "fp32",
                "micro": micro, "accum": accum, "seed": cfg.seed, "time": time.time()})

    for step in range(start_step, total_steps):
        lr = get_lr(step, cfg)
        for g in optimizer.param_groups:
            g["lr"] = lr

        while True:
            optimizer.zero_grad(set_to_none=True)
            try:
                step_loss = 0.0
                for _ in range(accum):
                    x, y = get_batch(train_data, micro, cfg.block_size, device)
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        _, loss, _ = model(x, y)
                        scaled = loss / accum
                    scaler.scale(scaled).backward()
                    step_loss += scaled.detach().float().item()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                break
            except torch.cuda.OutOfMemoryError:
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                if micro <= 1:
                    raise RuntimeError("OOM at micro_batch_size=1; reduce --block_size or "
                                       "enable --use_grad_checkpointing")
                old = micro
                micro = max(1, micro // 2)
                accum = math.ceil(effective_sequences / micro)
                tokens_per_step = micro * accum * cfg.block_size
                print(f"\nOOM: micro {old}->{micro}, accum->{accum}, "
                      f"tokens/step now {tokens_per_step}")
                total_steps = max(1, (args.tokens_seen - tokens_seen) // tokens_per_step) + step

        tokens_seen += tokens_per_step

        if step % log_every == 0:
            record({"event": "log", "step": step, "total_steps": total_steps,
                    "loss": round(step_loss, 5), "lr": lr, "tokens_seen": tokens_seen,
                    "micro": micro, "accum": accum,
                    "tokens_per_sec": round(tokens_seen / max(1e-9, time.time() - t0), 1),
                    "elapsed_s": round(time.time() - t0, 1)})
            print(f"step {step:5d}/{total_steps} | loss {step_loss:.4f} | lr {lr:.2e} | "
                  f"{tokens_seen/1e6:.2f}M tokens | {time.time()-t0:.0f}s")

        # token-based eval cadence so both runs are evaluated at matched token counts
        crossed = (tokens_seen // args.eval_every_tokens
                   > (tokens_seen - tokens_per_step) // args.eval_every_tokens)
        if step > 0 and crossed:
            val_loss = estimate_loss(model, val_data, cfg, device, amp_dtype, micro, args.eval_iters)
            train_loss = estimate_loss(model, train_data, cfg, device, amp_dtype, micro,
                                       max(4, args.eval_iters // 2))
            record({"event": "eval", "step": step, "tokens_seen": tokens_seen,
                    "val_loss": round(val_loss, 5), "train_loss": round(train_loss, 5),
                    "gap": round(val_loss - train_loss, 5),
                    "perplexity": round(math.exp(val_loss), 2),
                    "elapsed_s": round(time.time() - t0, 1)})
            print(f"  EVAL step {step} | tokens {tokens_seen/1e6:.2f}M | "
                  f"train {train_loss:.4f} | val {val_loss:.4f} | ppl {math.exp(val_loss):.1f}")
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(ckpt_dir / "best.pt", step, model, optimizer, cfg,
                                {"best_val": best_val, "tokens_seen": tokens_seen})

    final_val = estimate_loss(model, val_data, cfg, device, amp_dtype, micro, args.eval_iters)
    final_train = estimate_loss(model, train_data, cfg, device, amp_dtype, micro,
                               max(4, args.eval_iters // 2))
    wall = time.time() - t0
    summary = {
        "run": args.run, "pipeline": prefix, "params": n_params,
        "steps": total_steps, "tokens_seen": tokens_seen,
        "tokens_budget": args.tokens_seen,
        "final_train_loss": round(final_train, 5),
        "final_val_loss": round(final_val, 5),
        "final_val_ppl": round(math.exp(final_val), 2),
        "best_val_loss": round(best_val, 5),
        "wall_clock_s": round(wall, 1),
        "tokens_per_sec": round(tokens_seen / max(1e-9, wall), 1),
        "device": str(device), "dtype": cfg.dtype if use_amp else "fp32",
        "micro": micro, "accum": accum, "seed": cfg.seed,
    }
    # Record the ENDPOINT as an eval so the plotted curve and the summary table
    # can never disagree about where the run finished.
    record({"event": "eval", "step": total_steps, "tokens_seen": tokens_seen,
            "val_loss": round(final_val, 5), "train_loss": round(final_train, 5),
            "gap": round(final_val - final_train, 5),
            "perplexity": round(math.exp(final_val), 2),
            "endpoint": True, "elapsed_s": round(wall, 1)})
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_checkpoint(ckpt_dir / "latest.pt", total_steps - 1, model, optimizer, cfg,
                    {"best_val": best_val, "tokens_seen": tokens_seen})
    record({"event": "end", **summary})
    print("\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
