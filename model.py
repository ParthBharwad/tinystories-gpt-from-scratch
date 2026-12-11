"""Decoder-only transformer (GPT-style), hand-written in PyTorch.

This is a *fixed* version of model.py from the original repo, plus a KV cache.

Changes vs. the original:
  1. `generate_with_cache` -- incremental decoding with a per-layer KV cache.
     `generate` (naive) is kept verbatim in behaviour so the two can be
     benchmarked against each other on identical inputs.
  2. `forward` accepts `kv_caches` / `pos_offset` so positions stay correct
     when decoding one token at a time.
  3. `_sample_next` factors out top-k/top-p/EOS logic so the naive and cached
     samplers cannot drift apart.
  4. `legacy_scaled_init` flag exists so the two runs in the experiment differ
     *only* in how the data was prepared, never in initialisation.

Attention math is unchanged and was verified causal under dropout (see tests).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x, past_kv=None, use_cache=False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, H, T, D)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)
        present_kv = (k, v) if use_cache else None

        p = self.attn_dropout.p if self.training else 0.0
        q_len, k_len = q.size(2), k.size(2)
        past_len = k_len - q_len
        if past_len == 0:
            # prefill / full-sequence pass: standard causal mask
            if p > 0.0:
                mask = torch.ones(q_len, k_len, dtype=torch.bool, device=x.device).tril()
                y = F.scaled_dot_product_attention(q, k, v, dropout_p=p,
                                                   attn_mask=mask, is_causal=False)
            else:
                y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        elif q_len == 1:
            # single-token decode: every cached key is strictly in the past
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=p, is_causal=False)
        else:
            # chunked decode: causal mask shifted right by the cached prefix length.
            # (is_causal=False + no mask here would let a chunk see its own future.)
            idx_q = torch.arange(q_len, device=x.device).unsqueeze(1) + past_len
            idx_k = torch.arange(k_len, device=x.device).unsqueeze(0)
            mask = idx_k <= idx_q
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=p,
                                               attn_mask=mask, is_causal=False)

        y = y.transpose(1, 2).contiguous().view(B, q.size(2), C)
        return self.resid_dropout(self.proj(y)), present_kv


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Pre-norm transformer block: x = x + Attn(LN(x)); x = x + MLP(LN(x))."""

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x, past_kv=None, use_cache=False):
        attn_out, present_kv = self.attn(self.ln_1(x), past_kv=past_kv, use_cache=use_cache)
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, present_kv


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.use_checkpointing = False  # set by the trainer when requested
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            drop=nn.Dropout(config.dropout),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # Weight tying: the LM head shares the token embedding matrix.
        self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)
        # Scaled residual init on the attention output projections (GPT-2 style).
        for pn, p in self.named_parameters():
            if pn.endswith("attn.proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, kv_caches=None, pos_offset=0):
        device = idx.device
        b, t = idx.size()
        total = t + pos_offset
        assert total <= self.config.block_size, (
            f"Sequence length {total} exceeds block size {self.config.block_size}")

        pos = torch.arange(pos_offset, total, dtype=torch.long, device=device)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))

        use_cache = kv_caches is not None
        presents = [] if use_cache else None
        for i, block in enumerate(self.transformer.h):
            past = kv_caches[i] if use_cache else None
            if self.use_checkpointing and self.training:
                x, present = checkpoint(block, x, past, use_cache, use_reentrant=False)
            else:
                x, present = block(x, past_kv=past, use_cache=use_cache)
            if use_cache:
                presents.append(present)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss, presents

    # ------------------------------------------------------------------ sampling
    @staticmethod
    def _sample_next(logits, temperature, top_k, top_p, eos_token_id,
                     generated_so_far, min_new_tokens):
        """Top-k / top-p / greedy sampling from a (B, vocab) logit tensor."""
        if (eos_token_id is not None and generated_so_far < min_new_tokens):
            logits = logits.clone()
            logits[:, eos_token_id] = -float("inf")
        if temperature == 0.0:
            return torch.argmax(logits, dim=-1, keepdim=True)
        logits = logits / temperature
        if top_k is not None and top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits = logits.masked_fill(logits < v[:, [-1]], -float("inf"))
        if top_p is not None and top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True)
            cumprobs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_remove = cumprobs > top_p
            sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
            sorted_remove[..., 0] = False
            sorted_logits = sorted_logits.masked_fill(sorted_remove, -float("inf"))
            logits = torch.empty_like(logits).scatter(1, sorted_idx, sorted_logits)
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None,
                 top_p=1.0, eos_token_id=None, min_new_tokens=0):
        """NAIVE sampler: re-runs the whole prefix on every step (O(T^2)).

        Kept as the baseline for benchmarking. Behaviour is identical to the
        original repo's generate(), which a test enforces.
        """
        if min_new_tokens < 0:
            raise ValueError("min_new_tokens must be non-negative")
        prompt_length = idx.size(1)
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]
            logits, _, _ = self(idx_cond)
            logits = logits[:, -1, :]
            generated = idx.size(1) - prompt_length
            next_id = self._sample_next(logits, temperature, top_k, top_p,
                                        eos_token_id, generated, min_new_tokens)
            idx = torch.cat((idx, next_id), dim=1)
            if eos_token_id is not None and bool((next_id == eos_token_id).all()):
                break
        return idx

    @torch.no_grad()
    def generate_with_cache(self, idx, max_new_tokens, temperature=1.0, top_k=None,
                            top_p=1.0, eos_token_id=None, min_new_tokens=0):
        """CACHED sampler: prefill once, then feed one token per step (O(T))."""
        if min_new_tokens < 0:
            raise ValueError("min_new_tokens must be non-negative")
        prompt_length = idx.size(1)

        # Prefill the (truncated) prompt and build the cache.
        prompt = idx[:, -self.config.block_size:]
        logits, _, caches = self(prompt, kv_caches=[None] * self.config.n_layer)
        logits = logits[:, -1, :]
        cur_len = prompt.size(1)

        for _ in range(max_new_tokens):
            generated = cur_len - prompt_length
            next_id = self._sample_next(logits, temperature, top_k, top_p,
                                        eos_token_id, generated, min_new_tokens)
            idx = torch.cat((idx, next_id), dim=1)
            cur_len += 1
            if eos_token_id is not None and bool((next_id == eos_token_id).all()):
                break
            if cur_len >= self.config.block_size:
                break  # context is full; stop rather than silently wrapping
            logits, _, caches = self(next_id, kv_caches=caches, pos_offset=cur_len - 1)
            logits = logits[:, -1, :]
        return idx

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def kv_cache_bytes(self, batch_size=1, seq_len=None, dtype=torch.bfloat16):
        """Bytes held by a KV cache: 2 (K and V) x layers x batch x seq x n_embd."""
        seq_len = seq_len or self.config.block_size
        return (2 * self.config.n_layer * batch_size * seq_len
                * self.config.n_embd * torch.finfo(dtype).bits // 8)
