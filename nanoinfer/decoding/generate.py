import time
from dataclasses import dataclass, field
from typing import List

import torch

from ..cache.kv_cache import KVCache
from .sampling import sample


@dataclass
class GenStats:
    ttft: float = 0.0                              # seconds: prefill + first sampled token
    itl: List[float] = field(default_factory=list)  # seconds per subsequent token
    total: float = 0.0
    new_tokens: int = 0


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def generate(model, ids, max_new_tokens: int = 32, *, temperature: float = 0.0, top_k: int = 0,
             top_p: float = 1.0, eos_id=None, use_cache: bool = True, generator=None,
             return_stats: bool = False):
    """Autoregressive decode. ids: [B,T] (equal-length prompts). Returns [B, T+new] (and GenStats).

    use_cache=True : prefill once, then 1-token decode steps against the KV cache (O(n) per step).
    use_cache=False: recompute the full sequence every step (O(n^2) baseline).
    Rows that hit eos_id keep emitting eos_id; generation stops when all rows are finished."""
    if ids.dim() != 2 or ids.shape[1] < 1:
        raise ValueError("ids must be [B,T] with T >= 1")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    model.eval()
    B, T = ids.shape
    dev = ids.device
    dtype = model.embed_tokens.weight.dtype
    cache = KVCache(model.cfg, B, T + max_new_tokens, dtype, dev) if use_cache else None
    finished = torch.zeros(B, dtype=torch.bool, device=dev)
    stats = GenStats()
    out = ids
    cur = ids
    _sync(dev)
    t_start = t_prev = time.perf_counter()
    for step in range(max_new_tokens):
        logits = model(cur, cache=cache, logits_to_keep=1) if use_cache else model(out, logits_to_keep=1)
        nxt = sample(logits[:, -1], temperature, top_k, top_p, generator)
        if eos_id is not None:
            nxt = torch.where(finished, torch.full_like(nxt, eos_id), nxt)
            finished = finished | (nxt == eos_id)
        out = torch.cat([out, nxt[:, None]], dim=1)
        cur = nxt[:, None]
        _sync(dev)
        now = time.perf_counter()
        (stats.itl.append(now - t_prev) if step > 0 else setattr(stats, "ttft", now - t_prev))
        t_prev = now
        stats.new_tokens = step + 1
        if eos_id is not None and bool(finished.all()):
            break
    stats.total = time.perf_counter() - t_start
    return (out, stats) if return_stats else out
