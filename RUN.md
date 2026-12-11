# RUN — Windows, PowerShell, from your existing folder

You already have `data\` and `checkpoints\clean\`. Empty PowerShell in the project folder
(`C:\Users\parth_p\Downloads\tinystories-gpt-fixed\tinystories-gpt-fixed`).

---

## Step 0 — sanity check the new code (30 s)

```powershell
python tests\test_pipeline.py
```

Expect `11/11 passed`. If not, stop here.

---

## Step 1 — confirm the tokenizer on disk is the fixed one

```powershell
python -c "from tokenizers import Tokenizer; t=Tokenizer.from_file('data/tokenizer.json'); print(t.decode(t.encode('Hello World! Şükrü').ids))"
```

Must print `Hello World! Şükrü` with the capitals intact. If it prints `ello orld` you are
still on the broken tokenizer and everything downstream is worthless.

---

## Step 2 — fresh data at a size that fixes the overfitting

Skip this if you're keeping the 8k vocab and old files — but you **should not**, for two
reasons: your `best_val 2.16 → final 2.33` says the model overfit, and a smaller model needs
a smaller vocab to stay balanced.

```powershell
# 2a. more stories (100k ~ 23M tokens; takes a few minutes, ~50 MB)
python download_data.py --num-stories 100000

# 2b. story-level split text, then a 4k vocab fitted on TRAIN ONLY
python prepare_data.py --pipeline clean --n-stories 100000 --only-split-text
python tokenizer_fixed.py --vocab-size 4000

# 2c. build both pipelines' token files
python prepare_data.py --pipeline clean --n-stories 100000
python prepare_data.py --pipeline leaky --n-stories 100000
```

Check the two runs got comparable data — `train_tokens` should be close, but
`item_unit` must differ (`story` vs `paragraph`):

```powershell
type results\data_stats_clean.json
type results\data_stats_leaky.json
```

---

## Step 3 — the contamination number (no training, 2 min)

```powershell
python contamination.py
```

Want to see: leaky `SOURCE LEAKAGE` ≈ 99%, clean ≈ 0%, and `verbatim` low in **both**.

---

## Step 4 — train both arms, SAME everything except the pipeline

Smaller model so it stops overfitting at this data size:

```powershell
python train.py --run leaky --n_layer 4 --n_embd 256 --n_head 4 --vocab_size 4000 `
    --tokens-seen 20000000 --eval-every-tokens 2000000

python train.py --run clean --n_layer 4 --n_embd 256 --n_head 4 --vocab_size 4000 `
    --tokens-seen 20000000 --eval-every-tokens 2000000
```

`--vocab_size` **must** match the tokenizer you built in 2b. Each arm is roughly 15–25 min on
a 4060. Interrupted? Re-run the same command with `--resume`.

> PowerShell line continuation is a backtick `` ` `` at end of line, **no trailing space**.
> Safer: just put it all on one line.

---

## Step 5 — the two evaluations that make the claim

```powershell
python cross_eval.py
```

This is the headline. You want the difference-in-differences to be negative and
`|z| > 2`. It prints `statistically distinguishable from 0 at 2*SE: YES/NO` — if NO, the
honest writeup is "leakage effect not detected at this scale", and you don't get to say
otherwise.

```powershell
python benchmark.py --checkpoint checkpoints\clean\latest.pt --new-tokens 500 --repeats 5
```

Also run it batched — batch 1 is the *worst* case for a cache, so quoting only that number
undersells it. Measured here: 1.42x at batch 1, **1.90x at batch 8**:

```powershell
python benchmark.py --checkpoint checkpoints\clean\latest.pt --new-tokens 500 --repeats 5 --batch-size 1
python benchmark.py --checkpoint checkpoints\clean\latest.pt --new-tokens 500 --repeats 5 --batch-size 8
```

Report both. The second run overwrites `results\benchmark.json`, so rename it in between
(`Move-Item results\benchmark.json results\benchmark_bs1.json`).

---

## Step 5c — make it write a story

```powershell
python generate.py --prompt "Once upon a time, a little fox"
```

Defaults to `checkpoints\clean\latest.pt`. Other knobs:

```powershell
python generate.py --checkpoint checkpoints\leaky\latest.pt --prompt "One day"   # the buggy model
python generate.py --temperature 0.7 --max-new-tokens 150                          # safer, shorter
python generate.py --temperature 1.1 --top-k 0                                     # wilder
```

The leaky model will tend to stop after one paragraph — that is the bug you measured, visible
by eye.

---

## Step 6 — figures + summary table

```powershell
python make_plots.py
```

Writes `plots\val_loss_leaky_vs_clean.png`, `plots\kv_cache_latency.png`,
`plots\contamination.png`, and `results\summary.md`. Open the PNGs before you quote anything.

---

## Order-of-operations gotcha

`make_plots.py` reads whatever is in `results\`. If you still have the **old**
`results\clean\` from the 8k-vocab run, the plot will mix two different experiments. Clear it
when you change the model or vocab:

```powershell
Remove-Item -Recurse -Force results\leaky, results\clean, checkpoints\leaky, checkpoints\clean
```

`results\contamination.json` and `data_stats_*.json` are cheap to regenerate, so wipe those too
if in doubt.

---

## What "done" looks like

| artifact | file | what it must show |
|---|---|---|
| contamination | `results\contamination.json` | leaky ~99% vs clean 0%, verbatim low in both |
| the claim | `results\cross_eval.json` | negative DiD, \|z\| > 2 |
| the curve | `plots\val_loss_leaky_vs_clean.png` | leaky's own-val curve *below* clean's |
| kv cache | `results\benchmark.json` | speedup + latency-vs-position curve |
| table | `results\summary.md` | last matched eval, seed stated, device stated |

---

## One-arm-only fallback

If you only ever run the **clean** arm (no leaky comparison), the project still works as a
portfolio piece, but the headline changes to:

> "Trained a 29.5M transformer from random init; fixed a tokenizer that silently dropped
>  capital letters and a story split that leaked 99% of validation."

That's a weaker claim than the measured DiD, so only fall back to it if the second arm is truly
impossible.

---

## Step 5b — the CONTROLLED evaluation (use this one, not `cross_eval.py`)

`cross_eval.py` compares models on leaky_val vs clean_val. Those files are not comparable
text (paragraphs vs whole stories, EOS every 41 vs 223 tokens), so most of its gap is
format-matching, not leakage. On a real run it reported **z = −69 with a −1.45 nat effect** —
a number that is mostly an artifact.

```powershell
python cross_eval_controlled.py --num-stories 2000
```

This scores the same held-out stories twice, encoded two ways from the same text tokens:

- `plain` — whole story, one EOS at the end
- `para`  — same story, EOS at every paragraph break

The metric counts **text tokens only**, so EOS density cannot drive the difference.
`delta = loss(para) - loss(plain)` per model; `DiD = delta(leaky) - delta(clean)`.

| DiD | verdict |
|---|---|
| < 0, \|z\| > 2 | leaky model is specifically helped by paragraph segmentation → leakage inflated its scores. **This is the claim.** |
| ≈ 0, \|z\| < 2 | effect not detected at this scale. Say so. |
| > 0, \|z\| > 2 | the EOS-chopping bug hurts more than sibling leakage helps |

**Requires `--block_size 512`.** At 256 the test silently truncates each story to ~255
tokens, which is close to a single paragraph, so the test has no power. The script warns you
if this is the case.

### Interpreting the EOS table (the bug's fingerprint)

```
EOS COST PER TOKEN (nats) -- lower means 'this looks like an ending'
  leaky : real story end  0.625 | mid-story break  0.547 | break/story = 0.9x
  clean : real story end  0.849 | mid-story break  5.857 | break/story = 6.9x
```

Read it as: "how surprised is the model to find a story-end token here?"

- **clean model, 6.9x** — it is ~5 nats more surprised by an EOS mid-story than at a real
  ending. Correct behaviour: it learned that endings belong at the end.
- **leaky model, 0.9x** — it finds a mid-story paragraph break *slightly more likely* to be
  an ending than an actual ending. It never learned what "end of story" means.

That single ratio is the cleanest, most portable evidence of the bug: it needs no
cross-model comparison, no seed spread, and no statistics.

### Always report `--split` with the number

`--split val` (default) measures the leaky model partly on paragraphs it trained on, so a
low loss there is a **memorisation ceiling**, not generalisation. Quote `--split train` when
you want the fair comparison.
