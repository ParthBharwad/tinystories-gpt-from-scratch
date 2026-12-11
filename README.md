# A validation set that was 99.1% fake — and the detector that couldn't tell

A 4.3M-parameter decoder-only transformer trained from random initialisation on TinyStories
(PyTorch, no pretrained weights), plus a controlled experiment on how the data pipeline is built.

![headline](plots/headline.png)

**Short version.** Building the train/val split at the wrong granularity contaminated **99.14%** of
the validation set, while the standard n-gram contamination detector reported **0.15%** — a clean
bill of health for the same data. On identical held-out text, the leakage was worth
**−0.139 nats/token** (z = −7.4). The model also never learned what "end of story" means: it found
a mid-story paragraph break **1.1x** as likely to be an ending as a real ending, against **4.7x**
for a correctly-trained model.

---

## 1. The bug

The pipeline treated a **line** as a story. A TinyStories example is multi-paragraph, so:

1. the 95/5 split happened at *paragraph* level — the paragraphs of one story landed on both
   sides of the split, and
2. an end-of-story token was emitted after every *paragraph*, teaching the model that stories are
   ~42 tokens long instead of ~230.

| | leaky (as commonly written) | clean (fixed) |
|---|---|---|
| val items from a story also in train | **99.14%** (26,742 / 26,973) | **0.0%** (0 / 5,000) |
| val 16-token windows verbatim in train | 0.146% | 0.159% |
| val tokens per EOS | 41.6 | 229.0 |
| mean tokens per item | 41.8 | 229.9 |

**The middle row is the point.** Verbatim n-gram overlap is 0.146% vs 0.159% — the two pipelines
are indistinguishable to standard dedup tooling. The leak is not *copied* text, it is *adjacent*
text: a validation paragraph is not duplicated into train, its **sibling paragraphs** are. Dedup
tools find copies. This bug leaks context, characters and plot, none of which appear verbatim.

A clean n-gram report is not evidence that a document-level split is clean.

## 2. What the model learned instead

Per-token cost of an end-of-story token — lower means "this looks like an ending":

| model | at a real story end | at a mid-story paragraph break | ratio |
|---|---|---|---|
| clean | 0.87 | 4.08 | **4.7x** |
| leaky | 0.63 | 0.66 | **1.1x** |

The clean model is ~3.2 nats more surprised by an ending mid-story than at the end. The leaky
model is equally unsurprised by both: for it, a paragraph break and a story end are the same
event. That ratio needs no cross-model comparison, no seed spread, and no statistics.

## 3. The damage, measured on identical text

Comparing the two arms' validation losses directly is invalid — they are scored on different
text distributions (paragraphs vs whole stories, EOS every 42 vs 229 tokens), and most of that
gap is the clean model being graded on harder-per-token text.

The controlled test scores **the same held-out stories twice**, from the same text tokens: once as
whole stories, once with an EOS at every paragraph break. Text tokens only, so EOS density cannot
move the metric.

```
delta(model) = loss(paragraphs) - loss(whole stories)
    leaky: -0.1237        clean: +0.0155
DiD = -0.1392 nats   (SE 0.0189, z = -7.36)
```

The leaky model gets **13.9% nats/token better** than the clean model when the text is chopped into
paragraphs. That is leakage, isolated from format and from model capacity.

**Controls.** Re-run on stories neither model ever saw, the DiD is unchanged (−0.1392 → −0.1389,
z = −7.27), so it is not a memorisation artefact — and the clean model is still better on whole
story text by ~0.11 nats in both splits, so the extra 10% of tokens the leaky arm trained on
bought nothing. A naive first attempt that compared each model on its own val file reported
**−1.448 nats (z = −70)**: a 10.4x overstatement. It is kept in `cross_eval.py` and documented,
because the wrong number is the more instructive one.

## 4. KV cache

Greedy outputs are token-identical with and without the cache (`tests/test_pipeline.py` asserts
it). Cache is 2.0 MB at batch 1 / 512 context / bf16.

| batch | naive | cached | speedup |
|---|---|---|---|
| 1 | 518.6 tok/s | 544.2 tok/s | **1.05x** |
| 8 | 1,732 tok/s | 4,777 tok/s | **2.76x** |

At batch 1, per-token overhead dominates and caching buys almost nothing; batching is what makes
it pay. Both numbers are reported because either alone is misleading.

![kv](plots/kv_cache_latency.png)

## 5. Reproducibility

Two independent reruns (fresh download, fresh tokenizer): arm-to-arm gap **0.1405 → 0.1402**, a
drift of **0.0003 nats**, against per-arm drift of ~0.002. GPU kernels are not bit-reproducible,
so the headline gap is not seed noise.

## 6. Limitations, stated plainly

One model size (4.3M), one token budget (20M), one seed for the reported arms. The effect should
grow with capacity and training length — untested here. No human evaluation; cross-entropy is the
only quality metric. A streaming/sharded corpus could leak in ways these three detectors miss.

Full numbers and method: **[`results/RESULTS.md`](results/RESULTS.md)**.

---

## Reproducing

```bash
pip install -r requirements.txt
python tests/test_pipeline.py          # 11/11

python download_data.py --num-stories 100000
python prepare_data.py --pipeline clean --n-stories 100000 --only-split-text
python tokenizer_fixed.py --vocab-size 4000
python prepare_data.py --pipeline clean --n-stories 100000
python prepare_data.py --pipeline leaky --n-stories 100000

python contamination.py                                            # sections 1 + 2

python train.py --run leaky --n_layer 4 --n_embd 256 --n_head 4 --vocab_size 4000 \
    --block_size 512 --tokens-seen 20000000 --eval-every-tokens 2000000
python train.py --run clean --n_layer 4 --n_embd 256 --n_head 4 --vocab_size 4000 \
    --block_size 512 --tokens-seen 20000000 --eval-every-tokens 2000000

python cross_eval_controlled.py --num-stories 2000 --split train   # section 3
python cross_eval_controlled.py --num-stories 2000 --split val --out results/cross_eval_controlled_val.json
python benchmark.py --checkpoint checkpoints/clean/latest.pt --new-tokens 500 --repeats 5 --batch-size 1
python benchmark.py --checkpoint checkpoints/clean/latest.pt --new-tokens 500 --repeats 5 --batch-size 8

python generate.py --prompt "Once upon a time, a little fox"   # see it write
python make_plots.py && python make_headline.py
```

`RERUN.ps1` runs all of it on Windows. `RUN.md` has the step-by-step and the failure modes.

## Files

| file | role |
|---|---|
| `download_data.py` | preserves story boundaries (`<\|endoftext\|>`-separated) |
| `prepare_data.py` | builds both pipelines: `--pipeline leaky \| clean` |
| `tokenizer_fixed.py` | byte-level BPE that round-trips (asserted) |
| `model.py` | transformer, naive sampler, KV-cached sampler |
| `train.py` | identical-seed runs, matched on tokens seen |
| `generate.py` | make the trained model write a story |
| `contamination.py` | source leakage, verbatim overlap, EOS density |
| `cross_eval_controlled.py` | the controlled 2×2 + difference-in-differences |
| `cross_eval.py` | the naive version, kept as a cautionary example |
| `benchmark.py` | naive vs cached, correctness-gated |
| `make_plots.py`, `make_headline.py` | figures |
| `tests/test_pipeline.py` | 11 tests that catch every bug above |

## Model, honestly described

Hand-written transformer: pre-norm blocks, GELU MLP, learned positional embeddings, weight-tied
output. **Not** "from scratch" in the strict sense — `tokenizers`, HF `datasets`,
`F.scaled_dot_product_attention` and `torch.optim.AdamW` are off-the-shelf. 4,305,408 parameters
(asserted by a test).

Expect repetition and plot drift. It is a 4.3M model on a toy corpus; it is not an assistant.
