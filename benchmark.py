"""Benchmark: naive (full-prefix) decoding vs. KV-cached decoding.

Produces exactly what an interviewer will ask for:
  * tokens/sec, mean +- std over N repeats, per implementation
  * per-token latency as a function of position (shows O(T^2) vs O(T))
  * identical-output verification (the cache must not change the math)

Correctness first: `--verify` asserts both samplers produce the SAME tokens
under greedy decoding (temperature=0), which is the setting where any cache bug
becomes visible immediately. Only then are timings trusted.

Run:
  python benchmark --checkpoint checkpoints/clean/latest.pt \
      --tokenizer data/tokenizer.json --repeats 3 --new-tokens 200
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from config import Config
from model import GPT


def load_model(ckpt, device):
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg_dict = state["config"]
    if isinstance(cfg_dict, str):
        cfg = Config(**json.loads(cfg_dict))
    else:
        cfg = Config(**{k: v for k, v in cfg_dict.items() if k in Config.__annotations__})
    model = GPT(cfg).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, cfg


@torch.no_grad()
def time_naive(model, idx, n, repeats):
    times = []
    for _ in range(repeats):
        if idx.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.generate(idx.clone(), n, temperature=1.0, top_k=50, top_p=0.95)
        if idx.device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return times


@torch.no_grad()
def time_cached(model, idx, n, repeats):
    times = []
    for _ in range(repeats):
        if idx.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.generate_with_cache(idx.clone(), n, temperature=1.0, top_k=50, top_p=0.95)
        if idx.device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return times


@torch.no_grad()
def verify_equivalence(model, idx, n):
    """Greedy decoding must be token-identical with and without the cache."""
    a = model.generate(idx.clone(), n, temperature=0.0)
    b = model.generate_with_cache(idx.clone(), n, temperature=0.0)
    same = torch.equal(a, b)
    return same, a[0, idx.size(1):].tolist(), b[0, idx.size(1):].tolist()


@torch.no_grad()
def latency_curve(model, idx, n, cached, bucket=25):
    """Time each decode step, bucketed by position -> the O(T^2) shape."""
    positions, latencies = [], []
    if not cached:
        for step in range(n):
            if idx.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model.generate(idx, 1, temperature=1.0, top_k=50, top_p=0.95)
            if idx.device.type == "cuda":
                torch.cuda.synchronize()
            latencies.append(time.perf_counter() - t0)
            positions.append(idx.size(1))
            idx = out
    else:
        logits, _, caches = model(idx, kv_caches=[None] * model.config.n_layer)
        cur = idx.size(1)
        for step in range(n):
            if logits is None:
                break
            if idx.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            nxt = model._sample_next(logits[:, -1, :], 1.0, 50, 0.95, None, 0, 0)
            idx = torch.cat((idx, nxt), dim=1)
            cur += 1
            if cur >= model.config.block_size:
                break
            logits, _, caches = model(nxt, kv_caches=caches, pos_offset=cur - 1)
            if idx.device.type == "cuda":
                torch.cuda.synchronize()
            latencies.append(time.perf_counter() - t0)
            positions.append(cur)
    # bucket
    curves = []
    for i in range(0, len(latencies), bucket):
        p = positions[i:i + bucket]
        l = latencies[i:i + bucket]
        curves.append({"position": int(sum(p) / len(p)),
                       "ms_per_token": round(1000 * sum(l) / len(l), 2)})
    return curves


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/clean/latest.pt")
    p.add_argument("--tokenizer", default="data/tokenizer.json")
    p.add_argument("--prompt", default="Once upon a time")
    p.add_argument("--new-tokens", type=int, default=200)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=1,
                   help="sequences decoded in parallel; a KV cache helps far more as this grows")
    p.add_argument("--device", default=None)
    p.add_argument("--skip-curve", action="store_true")
    p.add_argument("--out", default="results/benchmark.json")
    p.add_argument("--logs", default="results/benchmark_raw.txt")
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg = load_model(args.checkpoint, device)
    print(f"device={device} params={model.count_parameters():,} "
          f"context={cfg.block_size} layers={cfg.n_layer} n_embd={cfg.n_embd}")

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(args.prompt).ids
    if not ids:
        raise SystemExit(f"prompt {args.prompt!r} encoded to zero tokens")
    idx = torch.tensor([ids], dtype=torch.long, device=device).repeat(args.batch_size, 1)
    if args.batch_size > 1:
        print(f"batch size {args.batch_size} (identical prompts; batch 1 is the worst case "
              f"for a KV cache)")
    n = min(args.new_tokens, cfg.block_size - idx.size(1) - 1)
    print(f"prompt={args.prompt!r} -> {len(ids)} tokens; generating {n} tokens, "
          f"{args.repeats} repeats\n")

    same, ref_a, ref_b = verify_equivalence(model, idx, min(n, 60))
    print(f"correctness: greedy outputs identical with/without cache = {same}")
    if not same:
        print(f"  naive : {ref_a[:20]}")
        print(f"  cached: {ref_b[:20]}")
        raise SystemExit("KV cache changes the output -- fix before benchmarking")

    raw = []
    for label, fn in (("naive", time_naive), ("cached", time_cached)):
        times = fn(model, idx, n, args.repeats)
        raw.append((label, times))
        mean = statistics.mean(times)
        sd = statistics.pstdev(times)
        print(f"{label:>7}: {n / mean:8.1f} tok/s | {1000 * mean / n:6.2f} ms/token "
              f"| mean {mean:.3f}s +- {sd:.3f}s | runs {[round(t,3) for t in times]}")

    t_naive = statistics.mean(raw[0][1])
    t_cached = statistics.mean(raw[1][1])
    speedup = t_naive / t_cached
    print(f"\nspeedup: {speedup:.2f}x  "
          f"({1000*t_naive/n:.1f} ms/token -> {1000*t_cached/n:.1f} ms/token)")
    if args.batch_size > 1:
        rows = n * args.batch_size
        print(f"  throughput at batch {args.batch_size}: "
              f"{rows/t_naive:,.0f} -> {rows/t_cached:,.0f} tokens/s")

    cache_mb = model.kv_cache_bytes(batch_size=1, seq_len=cfg.block_size,
                                    dtype=torch.bfloat16) / 2**20
    print(f"KV cache size (batch 1, ctx {cfg.block_size}, bf16): {cache_mb:.2f} MB")

    result = {
        "device": str(device),
        "batch_size": args.batch_size,
        "params": model.count_parameters(),
        "context": cfg.block_size,
        "new_tokens": n,
        "repeats": args.repeats,
        "correctness_identical_greedy": bool(same),
        "naive": {"mean_s": round(t_naive, 4),
                  "tok_per_s": round(n / t_naive, 1),
                  "ms_per_token": round(1000 * t_naive / n, 2),
                  "runs_s": [round(t, 4) for t in raw[0][1]]},
        "throughput_tokens_per_s": {
            "naive": round(n * args.batch_size / t_naive, 1),
            "cached": round(n * args.batch_size / t_cached, 1)},
        "cached": {"mean_s": round(t_cached, 4),
                   "tok_per_s": round(n / t_cached, 1),
                   "ms_per_token": round(1000 * t_cached / n, 2),
                   "runs_s": [round(t, 4) for t in raw[1][1]]},
        "speedup_x": round(speedup, 2),
        "kv_cache_mb_bf16_ctx": round(cache_mb, 2),
    }

    if not args.skip_curve:
        print("\nmeasuring per-token latency vs. position (this takes a while)...")
        result["curve_naive"] = latency_curve(model, idx, n, cached=False)
        result["curve_cached"] = latency_curve(model, idx, n, cached=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    Path(args.logs).write_text(
        "raw benchmark log\n"
        f"device={device}\nparams={result['params']}\nnew_tokens={n}\nrepeats={args.repeats}\n"
        + "\n".join(f"{label}: {[round(t,4) for t in ts]}" for label, ts in raw)
        + f"\nspeedup={speedup:.3f}x\n", encoding="utf-8")
    print(f"\nWrote {args.out} and {args.logs}")


if __name__ == "__main__":
    main()
