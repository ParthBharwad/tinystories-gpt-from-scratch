# RERUN.ps1 -- full pipeline, start to finish, for Windows PowerShell
#
# Usage: put this file in the folder that has data\ and checkpoints\ (your trained
# models), then run:   powershell -ExecutionPolicy Bypass -File RERUN.ps1
#
# Stops on the first error so you don't waste 20 minutes on a broken run.
# Total time on an RTX 4060: about 10-15 minutes (mostly the two training runs).

$ErrorActionPreference = 'Stop'
Set-Location -Path $PSScriptRoot

function Step($n, $msg) { Write-Host "`n=== [$n] $msg ===" -ForegroundColor Cyan }
function Check($path) {
    if (-not (Test-Path $path)) { throw "Missing $path -- run this script from the folder that has data\ and checkpoints\" }
}

# ----------------------------------------------------------------- config
$VOCAB      = 4000
$STORIES    = 100000
$N_LAYER    = 4
$N_EMBD     = 256
$N_HEAD     = 4
$BLOCK      = 512          # REQUIRED for cross_eval_controlled (whole stories must fit)
$TOKENS     = 20000000
$EVAL_EVERY = 2000000

Write-Host "vocab=$VOCAB stories=$STORIES model=${N_LAYER}L/${N_EMBD}d block=$BLOCK tokens=$TOKENS"

# ----------------------------------------------------------------- 1. tests
Step 1 "tests (must be 11/11)"
python tests\test_pipeline.py
if ($LASTEXITCODE -ne 0) { throw "tests failed -- stop here" }

# ----------------------------------------------------------------- 2. data
Step 2 "data: download, split, tokenizer, both pipelines"
python download_data.py --num-stories $STORIES
python prepare_data.py --pipeline clean --n-stories $STORIES --only-split-text
python tokenizer_fixed.py --vocab-size $VOCAB
python prepare_data.py --pipeline clean --n-stories $STORIES
python prepare_data.py --pipeline leaky --n-stories $STORIES

Step 2b "verify tokenizer is lossless (capitals + unicode)"
python -c "from tokenizers import Tokenizer; t=Tokenizer.from_file('data/tokenizer.json'); s='Hello World! Sukru'; print(t.decode(t.encode(s).ids))"

# ----------------------------------------------------------------- 3. contamination
Step 3 "contamination (no training, ~2 min)"
python contamination.py

# ----------------------------------------------------------------- 4. clear old runs
Step 4 "clearing old checkpoints/results so plots can't mix experiments"
Remove-Item -Recurse -Force results\leaky, results\clean, checkpoints\leaky, checkpoints\clean -ErrorAction SilentlyContinue

# ----------------------------------------------------------------- 5. train both arms
Step 5 "training LEAKY arm (~5 min)"
python train.py --run leaky --n_layer $N_LAYER --n_embd $N_EMBD --n_head $N_HEAD `
    --vocab_size $VOCAB --block_size $BLOCK `
    --tokens-seen $TOKENS --eval-every-tokens $EVAL_EVERY

Step 5 "training CLEAN arm (~5 min)"
python train.py --run clean --n_layer $N_LAYER --n_embd $N_EMBD --n_head $N_HEAD `
    --vocab_size $VOCAB --block_size $BLOCK `
    --tokens-seen $TOKENS --eval-every-tokens $EVAL_EVERY

# ----------------------------------------------------------------- 6. the claim
Step 6a "CONTROLLED eval on genuinely unseen stories (the fair number)"
python cross_eval_controlled.py --num-stories 2000 --split train

Step 6b "CONTROLLED eval on the val split (leaky's memorisation ceiling)"
python cross_eval_controlled.py --num-stories 2000 --split val --out results\cross_eval_controlled_val.json

Step 6c "naive 2x2 (kept only to show why it is misleading)"
python cross_eval.py

# ----------------------------------------------------------------- 7. benchmark
Step 7 "KV cache benchmark, batch 1 and batch 8"
python benchmark.py --checkpoint checkpoints\clean\latest.pt --new-tokens 500 --repeats 5 --batch-size 1
Move-Item results\benchmark.json results\benchmark_bs1.json -Force
python benchmark.py --checkpoint checkpoints\clean\latest.pt --new-tokens 500 --repeats 5 --batch-size 8

# ----------------------------------------------------------------- 8. figures
Step 8 "plots and summary table"
python make_plots.py

# ----------------------------------------------------------------- done
Write-Host "`n================ DONE ================" -ForegroundColor Green
Write-Host "Read these four, in this order:"
Write-Host "  results\contamination.json         leaky ~99% vs clean 0%"
Write-Host "  results\cross_eval_controlled.json DiD + z (the headline)"
Write-Host "  results\benchmark.json             KV cache speedup"
Write-Host "  results\summary.md                 final table"
Write-Host "`nPlots: plots\val_loss_leaky_vs_clean.png, kv_cache_latency.png, contamination.png"
Write-Host "`nSanity checks:"
Write-Host "  - clean arm val loss should be DESCENDING at the end (not drifting up = not overfitting)"
Write-Host "  - leaky EOS break/story ratio near 1.0x, clean near 5-7x"
