# validation split contamination in a TinyStories training run

I trained a 4.3M parameter transformer on TinyStories and found the validation split was built at
the wrong granularity. 99.14% of validation items came from a story the model also trained on. A
standard n-gram contamination detector reported 0.146% on the same data.

![three panels: contamination rates, end-of-story token costs, controlled loss difference](plots/headline.png)

Model: 4,305,408 parameters, 4 layers, 512 context, 4000 token BPE vocabulary, 20M training tokens,
one RTX 4060 Laptop, seed 42.

## what went wrong

The downloader wrote one Hugging Face example per line. A TinyStories example contains several
paragraphs separated by blank lines, so writing it per line did not preserve story boundaries. The
preparation script then split the file on newlines and treated each paragraph as a story.

That had two effects.

The 95/5 split happened at paragraph level, so paragraphs from one story ended up on both sides of
it.

An end-of-story token was appended after every paragraph, so the model was trained to believe
stories end after about 42 tokens instead of about 230.

| | leaky split | clean split |
|---|---|---|
| validation items whose source story is in train | 99.14% (26,742 / 26,973) | 0.00% (0 / 5,000) |
| validation 16-token windows verbatim in train | 0.146% | 0.159% |
| validation tokens per end-of-story token | 41.6 | 229.0 |
| mean tokens per item | 41.8 | 229.9 |

The second row is the part worth keeping. On verbatim overlap the two pipelines are
indistinguishable, 0.146% against 0.159%. Nothing was copied between the halves; the sibling
paragraphs of each validation story were in the training half. N-gram deduplication looks for
copied text and does not find adjacency, so a clean report from it does not show the split is
clean.

## what the model learned

Cost in nats of an end-of-story token at two positions, lower meaning the model expected a story
to end there:

| model | real story end | mid-story paragraph break | ratio |
|---|---|---|---|
| clean | 0.87 | 4.08 | 4.7x |
| leaky | 0.63 | 0.66 | 1.1x |

The clean model is about 3.2 nats more surprised by an ending in the middle of a story than at the
end. The leaky model is not surprised by either, so it never learned the difference. This
comparison needs no statistical test, and the generated samples show it: the leaky model stops
after one paragraph.

## the size of the effect

Comparing the two arms' validation losses directly does not work. They are scored on different
text: paragraphs with an end-of-story token every 42 tokens, against whole stories with one every
229. Most of the gap that comes out is the clean model being graded on harder text.

The controlled test scores the same held-out stories twice from the same text tokens, once as
whole stories and once with an end-of-story token at each paragraph break. The metric counts text
tokens only, so the number of end-of-story tokens cannot move it.

```
delta(model) = loss(paragraphs) - loss(whole stories)
    leaky: -0.1259          clean: +0.0151
difference-in-differences = -0.1410 nats   (SE 0.0188, z = -7.50)
```

The leaky model gains 0.14 nats per token more than the clean model when the text is broken at
paragraphs. Three independent reruns gave -0.1392, -0.1407 and -0.1410, a spread of 0.002 nats.
Restricting to stories neither model saw left it at -0.1407, so memorisation is not the
explanation.

An earlier version of this measurement compared each model on its own validation file and reported
-1.448 nats with z = -70. That number is mostly format matching rather than leakage, and it
overstates the effect by about 10x. It is still in the repository as `cross_eval.py`, labelled as a
worked example of the wrong measurement.

## baselines

Cross-entropy on the same clean validation tokens:

| model | cross-entropy | perplexity | context |
|---|---|---|---|
| unigram (token frequencies) | 6.03 | 415 | none |
| bigram (previous token) | 3.96 | 53 | one token |
| this model | 2.74 | 15.4 | up to 512 |

The model removes 54.6% of the unigram's loss and 31.0% of the bigram's. That is real structure
learning, and unremarkable for 4.3M parameters.

## KV cache

Cached decoding produces token-identical greedy output to uncached decoding, which
`tests/test_pipeline.py` asserts. Over 500 generated tokens the uncached path goes from about 1.7ms
to 8.2ms per token, and the cached path stays near 1.6ms.

![per-token latency against sequence position, naive and cached](plots/kv_cache_latency.png)

The aggregate speedup figure is not reliable yet. Repeated benchmarks gave 1.05x, 1.34x, 1.55x and
2.76x at different batch sizes because the harness timed the two implementations one after the
other with no warm-up, so the arm that ran second was penalised. `benchmark.py` now warms up,
interleaves the arms and reports a median, and it prints a warning when an arm varies by more than
1.5x. The repository does not quote a speedup until that is rerun.

## limitations

One seed for the reported training arms, one model size, one token budget of 20M. The effect should
grow with model size and training length, and that is untested here. The measurement is
cross-entropy only, with no human evaluation. All three contamination detectors assume the whole
dataset is on disk, so a streaming or sharded corpus could leak in ways they would miss.

`CANONICAL.md` holds the number list. Where a figure appears elsewhere and disagrees, that file
wins. `EXPLAIN.md` is a plain-language version written for someone who has not read the code.

## reproducing

```
pip install -r requirements.txt
python tests/test_pipeline.py

python download_data.py --num-stories 100000
python prepare_data.py --pipeline clean --n-stories 100000 --only-split-text
python tokenizer_fixed.py --vocab-size 4000
python prepare_data.py --pipeline clean --n-stories 100000
python prepare_data.py --pipeline leaky --n-stories 100000

python contamination.py

python train.py --run leaky --n_layer 4 --n_embd 256 --n_head 4 --vocab_size 4000 --block_size 512 --tokens-seen 20000000 --eval-every-tokens 2000000
python train.py --run clean --n_layer 4 --n_embd 256 --n_head 4 --vocab_size 4000 --block_size 512 --tokens-seen 20000000 --eval-every-tokens 2000000

python cross_eval_controlled.py --num-stories 2000 --split train
python cross_eval_controlled.py --num-stories 2000 --split val --out results/cross_eval_controlled_val.json
python baseline.py --vocab-size 4000 --model-val-loss 2.7355

python make_plots.py
python make_headline.py
```

On Windows, `RERUN.ps1` runs the sequence. `RUN.md` has the step-by-step version and the failure
modes I hit.

## files

| file | role |
|---|---|
| `download_data.py` | writes stories separated by an end-of-story token, keeping paragraph breaks |
| `prepare_data.py` | builds either pipeline with `--pipeline leaky` or `--pipeline clean` |
| `tokenizer_fixed.py` | byte-level BPE over the full 256 byte alphabet, with a round-trip assertion |
| `model.py` | transformer, naive sampler, KV-cached sampler |
| `train.py` | two arms with identical configuration, matched on tokens seen |
| `contamination.py` | source leakage, verbatim overlap, end-of-story token density |
| `cross_eval_controlled.py` | the controlled 2x2 comparison and the difference-in-differences |
| `cross_eval.py` | the naive version, kept as a worked example of the wrong measurement |
| `baseline.py` | unigram and bigram floors |
| `benchmark.py` | cached against uncached decoding |
| `generate.py` | sample from a checkpoint |
| `make_plots.py`, `make_headline.py` | figures |
| `tests/test_pipeline.py` | 11 tests |

## what this is not

Not an assistant and not instruction-following. Prompt it with something unlike a children's story
and the output degrades. It repeats itself after about a paragraph.

The transformer is written by hand. The tokenizer, the dataset loader, the attention kernel and the
optimiser are off-the-shelf, so "from scratch" overstates it. What is hand-written is the module
code and the experiment.

MIT licence.
