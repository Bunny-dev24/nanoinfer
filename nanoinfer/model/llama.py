import torch
import torch.nn as nn
from .layers import RMSNorm, Block, rope_cos_sin


class CausalLM(nn.Module):
    """Pure-PyTorch Llama/Qwen2 decoder. Parameter names match HF minus the 'model.' prefix."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([Block(cfg) for _ in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        self._rope_cache = None  # (device, cos, sin) in fp32

    def _rope(self, device):
        if self._rope_cache is None or self._rope_cache[0] != device:
            cos, sin = rope_cos_sin(self.cfg.head_dim, self.cfg.max_seq_len,
                                    self.cfg.rope_theta, device, torch.float32)
            self._rope_cache = (device, cos, sin)
        return self._rope_cache[1], self._rope_cache[2]

    def forward(self, ids, cache=None, logits_to_keep=None, attention_mask=None):
        """ids: [B,T]. With `cache` (KVCache), ids are the NEW tokens only; the cache is updated in place.
        attention_mask: optional [B, start+T] (1 = real token, 0 = padding) covering ALL slots so far
        (cached + new). Enables ragged / left-padded batches: per-row RoPE positions are derived from the
        mask (real tokens count 0,1,2,...), and padding slots are never attended.
        logits_to_keep=1 computes lm_head on the last position only."""
        B, T = ids.shape
        start = cache.seq_len if cache is not None else 0
        if start + T > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {start + T} > max_seq_len {self.cfg.max_seq_len}")
        if cache is not None:
            if cache.batch != B:
                raise ValueError(f"cache batch {cache.batch} != input batch {B}")
            if start + T > cache.max_len:
                raise ValueError(f"KV cache overflow: {start}+{T} > max_len {cache.max_len}")
        key_mask = None
        if attention_mask is not None:
            if tuple(attention_mask.shape) != (B, start + T):
                raise ValueError(f"attention_mask must be [B, start+T]=[{B}, {start + T}], "
                                 f"got {tuple(attention_mask.shape)}")
            key_mask = attention_mask.to(ids.device).bool()
            pos = (key_mask.long().cumsum(-1) - 1).clamp(min=0)[:, start:start + T]
        else:
            pos = torch.arange(start, start + T, device=ids.device)
        cos, sin = self._rope(ids.device)
        x = self.embed_tokens(ids)
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        for i, blk in enumerate(self.layers):
            x = blk(x, cos, sin, pos, cache.layer(i) if cache is not None else None, start, key_mask)
        if cache is not None:
            cache.seq_len = start + T
        if logits_to_keep:
            x = x[:, -logits_to_keep:]
        return self.lm_head(self.norm(x))

    def forward_paged(self, ids, positions, kv, pb, logits_to_keep=None):
        """Paged-KV forward (M4). ids [B,T]; positions: [T] (prefill) or [B,T] (decode) absolute RoPE
        positions; kv: PagedKVCache (pools are written in place); pb: PagedBatch."""
        if ids.dim() != 2:
            raise ValueError("ids must be [B,T]")
        cos, sin = self._rope(ids.device)
        x = self.embed_tokens(ids)
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        for i, blk in enumerate(self.layers):
            x = blk.forward_paged(x, cos, sin, positions, (kv.k[i], kv.v[i]), pb)
        if logits_to_keep:
            x = x[:, -logits_to_keep:]
        return self.lm_head(self.norm(x))

    @torch.no_grad()
    def generate_greedy(self, ids, max_new_tokens=16, eos_id=None):
        """Naive greedy decode (no KV cache; O(n^2)) - kept as M1 baseline."""
        for _ in range(max_new_tokens):
            nxt = self(ids)[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
            if eos_id is not None and bool((nxt == eos_id).all()):
                break
        return ids
