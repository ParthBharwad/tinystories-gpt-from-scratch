"""Central configuration for the small language model project.

Edit values here, or override them from the command line in train.py
(every field has a matching --flag).
"""
from dataclasses import dataclass


@dataclass
class Config:
    # ----- model architecture -----
    n_layer: int = 8          # number of transformer blocks
    n_embd: int = 512         # hidden size
    n_head: int = 8           # attention heads (head_dim = 512 / 8 = 64)
    block_size: int = 512     # context length (max sequence length)
    vocab_size: int = 8000    # BPE vocabulary size
    dropout: float = 0.0      # 0.0 is fine for a single short training run
    bias: bool = False        # modern GPTs omit biases in Linear layers

    # ----- data -----
    train_bin: str = "data/train.bin"
    val_bin: str = "data/val.bin"
    tokenizer_path: str = "tokenizer.json"

    # ----- training -----
    micro_batch_size: int = 16     # sequences per forward/backward pass
    grad_accum_steps: int = 2      # effective batch = 16 x 2 = 32 seqs = 16k tokens
    max_steps: int = 3000          # total optimizer steps (~49M tokens, ~2.5 epochs)
    learning_rate: float = 6e-4
    min_lr_ratio: float = 0.1      # cosine decay to 10% of peak LR
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    dtype: str = "bfloat16"        # "bfloat16" (recommended on Ada) or "float16"
    use_grad_checkpointing: bool = False
    seed: int = 42

    # ----- logging / checkpointing -----
    log_every: int = 10
    eval_every: int = 250
    eval_iters: int = 50
    save_every: int = 500
    ckpt_dir: str = "checkpoints"
    keep_last: int = 3             # rolling checkpoints kept on disk

    # ----- generation defaults -----
    gen_temperature: float = 0.8
    gen_top_k: int = 50
    gen_top_p: float = 0.95
    gen_max_new_tokens: int = 200
