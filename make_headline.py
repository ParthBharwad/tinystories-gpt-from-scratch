"""Build the one figure the README leads with: three panels from results/*.json.

  A. Contamination: 99.1% of val items come from a story seen in training, while
     verbatim n-gram overlap stays at ~0.15% -- the leak is invisible to dedup.
  B. What the model learned: per-token cost of an EOS at a real ending vs a
     mid-story paragraph break. The leaky model cannot tell them apart.
  C. Controlled effect on identical text: loss(para) - loss(plain) per model,
     with the difference-in-differences.

Run:  python make_headline.py     (writes plots/headline.png)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES, PLOTS = Path("results"), Path("plots")
RED, TEAL, GREY = "#c1443c", "#0f7b7b", "#8d99ae"


def load(name, default=None):
    p = RES / name
    if not p.exists():
        print(f"  (missing {p}, panel skipped)")
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    cont = load("contamination.json", {})
    ctrl = load("cross_eval_controlled.json", {})
    PLOTS.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=150)

    # ---------------------------------------------------------------- panel A
    ax = axes[0]
    if cont:
        src = [100 * cont[m]["source_leakage"]["val_source_leakage_frac"] for m in ("leaky", "clean")]
        ver = [100 * cont[m]["verbatim"]["val_windows_in_train_frac"] for m in ("leaky", "clean")]
        x = np.arange(2)
        w = 0.36
        b1 = ax.bar(x - w / 2, src, w, color=RED, label="val items from a story seen in train")
        b2 = ax.bar(x + w / 2, ver, w, color=GREY, label="val 16-token windows verbatim in train")
        for bars in (b1, b2):
            for b in bars:
                h = b.get_height()
                ax.annotate(f"{h:.2f}%" if h < 10 else f"{h:.1f}%",
                            (b.get_x() + b.get_width() / 2, h), textcoords="offset points",
                            xytext=(0, 3), ha="center", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(["leaky split\n(original)", "clean split\n(fixed)"])
        ax.set_ylabel("% of validation set contaminated")
        ax.set_title("A. The leak, and the detector that misses it", fontsize=10.5)
        ax.legend(fontsize=7.5, loc="upper center")
        ax.grid(axis="y", alpha=0.25, ls=":")
        ax.set_ylim(0, 118)

    # ---------------------------------------------------------------- panel B
    ax = axes[1]
    if ctrl:
        names = ["leaky", "clean"]
        story = [ctrl["models"][m]["plain"]["eos_nll"] / ctrl["models"][m]["plain"]["eos_tokens"]
                 for m in names]
        brk = [ctrl["models"][m]["para"]["eos_nll"] / ctrl["models"][m]["para"]["eos_tokens"]
               for m in names]
        x = np.arange(2)
        w = 0.36
        b1 = ax.bar(x - w / 2, story, w, color=TEAL, label="at a real story end")
        b2 = ax.bar(x + w / 2, brk, w, color=RED, label="at a mid-story paragraph break")
        for bars in (b1, b2):
            for b in bars:
                ax.annotate(f"{b.get_height():.2f}",
                            (b.get_x() + b.get_width() / 2, b.get_height()),
                            textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8.5)
        for i, m in enumerate(names):
            r = brk[i] / story[i]
            ax.annotate(f"{r:.1f}x", (i, max(story[i], brk[i])), textcoords="offset points",
                        xytext=(0, 18), ha="center", fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(["leaky model", "clean model"])
        ax.set_ylabel("EOS cost per token (nats)\nlower = 'looks like an ending'")
        ax.set_title("B. The leaky model can't tell a break from an ending", fontsize=10.5)
        ax.legend(fontsize=7.5, loc="upper left")
        ax.grid(axis="y", alpha=0.25, ls=":")
        ax.set_ylim(0, max(brk) * 1.45)

    # ---------------------------------------------------------------- panel C
    ax = axes[2]
    if ctrl:
        d_l = ctrl["models"]["leaky"]["delta_para_minus_plain"]
        d_c = ctrl["models"]["clean"]["delta_para_minus_plain"]
        did = ctrl["did"]
        bars = ax.bar(["leaky", "clean"], [d_l, d_c], 0.5, color=[RED, TEAL])
        for b, v in zip(bars, [d_l, d_c]):
            ax.annotate(f"{v:+.4f}", (b.get_x() + b.get_width() / 2, v),
                        textcoords="offset points",
                        xytext=(0, 4 if v >= 0 else -14), ha="center", fontsize=9.5)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_ylabel("loss(paragraphs) - loss(whole story)\nnats/token")
        ax.set_title("C. Same stories, same text tokens,\nonly the EOS placement differs", fontsize=10.5)
        ax.grid(axis="y", alpha=0.25, ls=":")
        ax.annotate(f"DiD = {did['did_nats']:+.4f} nats\nz = {did['z']:.2f}",
                    xy=(0.5, 0.06), xycoords="axes fraction", ha="center", fontsize=10.5,
                    bbox=dict(boxstyle="round,pad=0.45", fc="#fff3cd", ec="#c9a227"))
        ax.set_ylim(min(d_l, d_c) * 1.35, max(d_l, d_c) * 1.9)

    fig.suptitle("A story-level split bug that standard contamination tooling does not catch",
                 fontsize=12.5, y=1.00)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = PLOTS / "headline.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
