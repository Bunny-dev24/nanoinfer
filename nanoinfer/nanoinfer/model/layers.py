import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        xf = x.float()  # compute in fp32 (HF does the same)
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * xf.to(x.dtype)


def rope_cos_sin(head_dim: int, max_len: int, theta: float, device, dtype=torch.float32):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_len, device=device).float()
    freqs = torch.outer(t, inv)                  # [L, hd/2]
    emb = torch.cat([freqs, freqs], dim=-1)      # [L, hd]  (HF rotate_half layout)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q, k, cos, sin, pos):
    """q,k: [B,H,T,hd]; cos/sin: [L,hd]; pos: [T] (shared) or [B,T] (per-row) long positions."""
    c, s = cos[pos], sin[pos]
    if pos.dim() == 1:
        c, s = c[None, None], s[None, None]
    else:
        c, s = c[:, None], s[:, None]
    return q * c + rotate_half(q) * s, k * c + rotate_half(k) * s


# Set False (tests do) to force the manual expand fallback for GQA.
USE_ENABLE_GQA = True


def sdpa_gqa(q, k, v, start: int = 0, key_mask=None):
    """Causal attention with GQA. q: [B,H,T,hd]; k,v: [B,KV,S,hd] where S = start + T.
    Query i (absolute slot start+i) attends to key slots j <= start+i.
    key_mask: optional bool [B,S], False = padding slot (never attended). Padding *queries* attend to
    themselves only, so no softmax row is ever fully masked (no NaN leaking through the cache)."""
    T, S = q.shape[2], k.shape[2]
    rep = q.shape[1] // k.shape[1]
    mask, causal = None, False
    if key_mask is not None:
        qpos = start + torch.arange(T, device=q.device)
        kidx = torch.arange(S, device=q.device)
        causal_m = kidx[None, :] <= qpos[:, None]                 # [T,S]
        self_m = kidx[None, :] == qpos[:, None]                   # [T,S]
        allowed = causal_m[None] & (key_mask[:, None, :] | self_m[None])   # [B,T,S]
        mask = allowed[:, None]                                   # [B,1,T,S]
    elif T > 1:
        if start == 0 and S == T:
            causal = True
        else:
            mask = torch.arange(S, device=q.device)[None, :] <= (start + torch.arange(T, device=q.device))[:, None]
    if rep > 1:
        if USE_ENABLE_GQA:
            try:
                return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal, enable_gqa=True)
            except TypeError:
                pass  # old torch without enable_gqa
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)


def sdpa_gqa_masked(q, k, v, mask):
    """Attention with an explicit boolean mask [B,1,T,S] (True = attend) and GQA. Used by paged decode."""
    rep = q.shape[1] // k.shape[1]
    if rep > 1:
        if USE_ENABLE_GQA:
            try:
                return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
            except TypeError:
                pass
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h, kv, hd = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        assert h % kv == 0, "num_heads must be divisible by num_kv_heads"
        self.h, self.kv, self.hd = h, kv, hd
        self.q_proj = nn.Linear(cfg.hidden_size, h * hd, bias=cfg.attn_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, kv * hd, bias=cfg.attn_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, kv * hd, bias=cfg.attn_bias)
        self.o_proj = nn.Linear(h * hd, cfg.hidden_size, bias=False)

    def forward(self, x, cos, sin, pos, layer_cache=None, start: int = 0, key_mask=None):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.kv, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.kv, self.hd).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin, pos)
        if layer_cache is not None:
            kc, vc = layer_cache
            end = start + T
            kc[:, :, start:end] = k.to(kc.dtype)
            vc[:, :, start:end] = v.to(vc.dtype)
            k, v = kc[:, :, :end], vc[:, :, :end]
        o = sdpa_gqa(q, k, v, start, key_mask)
        return self.o_proj(o.transpose(1, 2).reshape(B, T, self.h * self.hd))


def _forward_paged_attn(self, x, cos, sin, pos, kv_pool, pb):
    """Paged attention step. kv_pool = (K,V) each [num_slots, kv_heads, head_dim]; pb = PagedBatch."""
    B, T, _ = x.shape
    q = self.q_proj(x).view(B, T, self.h, self.hd).transpose(1, 2)
    k = self.k_proj(x).view(B, T, self.kv, self.hd).transpose(1, 2)
    v = self.v_proj(x).view(B, T, self.kv, self.hd).transpose(1, 2)
    q, k = apply_rope(q, k, cos, sin, pos)
    kp, vp = kv_pool
    kp[pb.slot_mapping] = k.transpose(1, 2).reshape(B * T, self.kv, self.hd).to(kp.dtype)
    vp[pb.slot_mapping] = v.transpose(1, 2).reshape(B * T, self.kv, self.hd).to(vp.dtype)
    if pb.mode == "prefill":
        assert B == 1, "paged prefill runs one sequence at a time"
        o = sdpa_gqa(q, k, v, 0, None)                      # fresh prompt: causal over its own K/V
    elif pb.mode == "decode":
        assert T == 1
        kk = kp[pb.gather_idx].permute(0, 2, 1, 3)          # [B,KV,S,hd]
        vv = vp[pb.gather_idx].permute(0, 2, 1, 3)
        o = sdpa_gqa_masked(q, kk, vv, pb.key_mask[:, None, None, :])
    else:
        raise ValueError(f"unknown paged mode {pb.mode!r}")
    return self.o_proj(o.transpose(1, 2).reshape(B, T, self.h * self.hd))


Attention.forward_paged = _forward_paged_attn


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, pos, layer_cache=None, start: int = 0, key_mask=None):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, pos, layer_cache, start, key_mask)
        return x + self.mlp(self.post_attention_layernorm(x))

    def forward_paged(self, x, cos, sin, pos, kv_pool, pb):
        x = x + self.self_attn.forward_paged(self.input_layernorm(x), cos, sin, pos, kv_pool, pb)
        return x + self.mlp(self.post_attention_layernorm(x))
