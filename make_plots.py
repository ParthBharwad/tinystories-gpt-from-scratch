"""Turn results/ JSONL + JSON into the two plots the artifact is built on.

  1. plots/val_loss_leaky_vs_clean.png -- the headline: same tokens seen, the
     leaky run looks better and is wrong.
  2. plots/kv_cache_latency.png -- per-token latency vs. position, naive vs cached.
  3. plots/contamination.png -- verbatim val/train overlap per pipeline.

Also writes results/summary.md: a markdown table you can paste into the README.
Pure matplotlib (no seaborn), embeds nothing external, works headless.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path("results")
PLOTS = Path("plots")


def read_jsonl(path):
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def evals(run):
    recs = [r for r in read_jsonl(RES / run / "metrics.jsonl") if r.get("event") == "eval"]
    return recs


def plot_val_loss(runs=("leaky", "clean")):
    PLOTS.mkdir(exist_ok=True)
    colors = {"leaky": "#d1495b", "clean": "#00798c"}
    labels = {"leaky": "leaky split (original bug: paragraph-level split + EOS per paragraph)",
              "clean": "clean split (story-level, fixed)"}
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
    plotted = False
    for run in runs:
        recs = evals(run)
        if not recs:
            print(f"  (no eval records for run '{run}', skipping)")
            continue
        scale, unit = (1e6, "M") if recs[-1]["tokens_seen"] >= 2e6 else (1e3, "k")
        x = [r["tokens_seen"] / scale for r in recs]
        y = [r["val_loss"] for r in recs]
        ax.plot(x, y, marker="o", ms=4, lw=2, color=colors.get(run), label=labels.get(run, run))
        ax.annotate(f"{y[-1]:.3f}", (x[-1], y[-1]), textcoords="offset points",
                    xytext=(6, 0), color=colors.get(run), fontsize=9, va="center")
        plotted = True
    if not plotted:
        print("  nothing to plot yet")
        plt.close(fig)
        return None

    # shade the (optimistic) gap if both exist
    a, b = evals(runs[0]), evals(runs[1])
    if a and b:
        n = min(len(a), len(b))
        s2, u2 = (1e6, "M") if a[-1]["tokens_seen"] >= 2e6 else (1e3, "k")
        ax.fill_between([a[i]["tokens_seen"] / s2 for i in range(n)],
                        [a[i]["val_loss"] for i in range(n)],
                        [b[i]["val_loss"] for i in range(n)],
                        color="#999999", alpha=0.15,
                        label="optimism from leakage")

    ax.set_xlabel(f"training tokens seen ({unit})")
    ax.set_ylabel("validation cross-entropy (nats/token)")
    ax.set_title("Same model, same seed, same tokens - only the data split differs")
    ax.grid(alpha=0.25, ls=":")
    ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
    fig.tight_layout()
    out = PLOTS / "val_loss_leaky_vs_clean.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out}")
    return out


def plot_kv_latency():
    path = RES / "benchmark.json"
    if not path.exists():
        print("  (no benchmark.json, skipping latency plot)")
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if "curve_naive" not in data or "curve_cached" not in data:
        return None
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
    for key, color, label in (("curve_naive", "#d1495b", "naive (re-runs full prefix)"),
                              ("curve_cached", "#00798c", "KV cache (one token per step)")):
        pts = data[key]
        ax.plot([p["position"] for p in pts], [p["ms_per_token"] for p in pts],
                marker="o", ms=3, lw=2, color=color, label=label)
    ax.set_xlabel("sequence position")
    ax.set_ylabel("latency per generated token (ms)")
    ax.set_title(f"Per-token latency vs. position - {data.get('speedup_x', '?')}x overall")
    ax.grid(alpha=0.25, ls=":")
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = PLOTS / "kv_cache_latency.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out}")
    return out


def plot_contamination():
    path = RES / "contamination.json"
    if not path.exists():
        print("  (no contamination.json, skipping)")
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    names, source, verbatim = [], [], []
    for k, v in data.items():
        if isinstance(v, dict) and "verbatim" in v:
            names.append(k)
            source.append(100 * v.get("source_leakage", {}).get("val_source_leakage_frac", 0))
            verbatim.append(100 * v["verbatim"]["val_windows_in_train_frac"])
    if not names:
        return None

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    x = range(len(names))
    w = 0.36
    b1 = ax.bar([i - w / 2 for i in x], source, w, label="val items from a story seen in train",
                color="#d1495b")
    b2 = ax.bar([i + w / 2 for i in x], verbatim, w,
                label="val 16-token windows verbatim in train", color="#8d99ae")
    for bars in (b1, b2):
        for b in bars:
            ax.annotate(f"{b.get_height():.1f}%" if b.get_height() > 1 else f"{b.get_height():.2f}%",
                        (b.get_x() + b.get_width() / 2, b.get_height()),
                        textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names)
    ax.set_ylabel("% of validation set contaminated")
    ax.set_title("Leakage is invisible to n-gram dedup: sibling paragraphs, not copies")
    ax.legend(fontsize=7.5, loc="upper center")
    ax.grid(axis="y", alpha=0.25, ls=":")
    fig.tight_layout()
    out = PLOTS / "contamination.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out}")
    return out


def write_summary():
    """Compare at the LAST MATCHED eval, and label demo-scale runs honestly."""
    rows = {}
    for run in ("leaky", "clean"):
        p = RES / run / "summary.json"
        if p.exists():
            rows[run] = json.loads(p.read_text(encoding="utf-8"))
    if not rows:
        return

    def last_eval(run):
        recs = evals(run)
        return recs[-1] if recs else None

    lines = ["| run | tokens seen | val loss (end) | val ppl | best val | wall clock |",
             "|---|---|---|---|---|---|"]
    for run, r in rows.items():
        lines.append(f"| `{run}` | {r['tokens_seen']:,} | {r['final_val_loss']:.4f} | "
                     f"{r['final_val_ppl']:.1f} | {r['best_val_loss']:.4f} | "
                     f"{r['wall_clock_s']:.0f}s |")

    if len(rows) == 2:
        a, b = last_eval("leaky"), last_eval("clean")
        if a and b:
            d = a["val_loss"] - b["val_loss"]
            lines += ["",
                      f"At the last matched eval ({a['tokens_seen']:,} tokens): "
                      f"leaky **{a['val_loss']:.4f}** vs clean **{b['val_loss']:.4f}** "
                      f"-> leaky is {abs(d):.4f} nats "
                      f"{'LOWER (looks better, and is wrong)' if d < 0 else 'HIGHER'}."]

    # Honesty guard: never let a CPU demo run masquerade as the real result.
    if all(r.get("device") == "cpu" for r in rows.values()):
        lines += ["",
                  "> **WARNING:** these numbers come from a `--demo`-scale CPU run "
                  "(0.6M params, ~120k tokens, 2 eval points). They verify the harness "
                  "end-to-end and are *not* the experiment. Run the commands in "
                  "`docs/RUNBOOK.md` on a GPU for a result worth quoting."]
    (RES / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  wrote {RES/'summary.md'}")


def main():
    print("plots:")
    plot_val_loss()
    plot_kv_latency()
    plot_contamination()
    print("summary:")
    write_summary()


if __name__ == "__main__":
    main()
