"""Speculative decoding (Leviathan et al. 2023 / Chen et al. 2023), batch size 1.

A cheap drafter proposes up to k tokens; the target scores [last_token, d_1..d_k] in ONE forward pass and we keep the
longest verified prefix plus one extra token from the target (correction or bonus), so every target pass emits
between 1 and k+1 tokens.

  greedy   (temperature == 0): accept d_i iff it equals the target argmax -> output is IDENTICAL to plain greedy.
  sampling (temperature  > 0): accept d_i with prob min(1, p(d_i)/q(d_i)); on rejection resample from
           norm(max(p - q, 0)). The emitted tokens are distributed exactly as target sampling (same
           temperature/top_k/top_p are applied to target AND draft).

Drafters: `DraftModel` (a smaller CausalLM with its own KV cache, rolled back on rejection) and `NgramDrafter`
(prompt lookup, no extra model). Anything with `reset(max_len)` and `propose(ctx, k, temperature, top_k, top_p,
generator) -> (tokens, q_or_None)` works; q=None means the drafter is deterministic (treated as one-hot).
"""
import math
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import torch

from ..cache.kv_cache import KVCache
from .generate import _sync
from .sampling import _validate, filtered_probs, sample


def expected_tokens_per_step(alpha: float, k: int) -> float:
    """Expected tokens emitted per target pass when every draft token is accepted independently with prob `alpha`:
    sum_{i=0..k} alpha^i = (1 - alpha^(k+1)) / (1 - alpha)."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0, 1]")
    if k < 0:
        raise ValueError("k must be >= 0")
    if alpha == 1.0:
        return k + 1.0
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


@dataclass
class SpecStats:
    ttft: float = 0.0
    total: float = 0.0
    new_tokens: int = 0
    steps: int = 0                      # verification passes (excludes the prefill)
    proposed: int = 0                   # draft tokens sent to the target
    accepted: int = 0                   # draft tokens the target accepted
    accept_hist: List[int] = field(default_factory=list)   # accepted drafts per step
    step_times: List[float] = field(default_factory=list)

    @property
    def target_forwards(self) -> int:
        return self.steps + 1           # + prefill

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0

    @property
    def tokens_per_step(self) -> float:
        """Average tokens emitted per verification pass (the first token comes from the prefill)."""
        return (self.new_tokens - 1) / self.steps if self.steps else 0.0


def speculative_verify(draft: Sequence[int], q: Optional[torch.Tensor], target_logits: torch.Tensor,
                       temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0,
                       generator=None) -> Tuple[int, int]:
    """target_logits [len(draft)+1, V]: row i is the target distribution for the token AFTER draft[:i].
    q [len(draft), V] = draft probabilities (None = one-hot / deterministic drafter).
    Returns (n_accepted, extra_token); emitted tokens are draft[:n_accepted] + [extra_token]."""
    kk = len(draft)
    if target_logits.shape[0] != kk + 1:
        raise ValueError(f"need {kk + 1} target rows, got {target_logits.shape[0]}")
    if q is not None and q.shape[0] != kk:
        raise ValueError(f"q must have {kk} rows, got {q.shape[0]}")
    _validate(temperature, top_k, top_p)
    if temperature == 0.0:
        arg = target_logits.argmax(-1).tolist()
        for i in range(kk):
            if draft[i] != arg[i]:
                return i, arg[i]
        return kk, arg[kk]
    P = filtered_probs(target_logits, temperature, top_k, top_p)
    dev = P.device
    for i in range(kk):
        x = draft[i]
        px = P[i, x].item()
        qx = 1.0 if q is None else q[i, x].item()
        u = torch.rand((), generator=generator, device=dev).item()
        if qx > 0.0 and u < px / qx:
            continue
        if q is None:
            qi = torch.zeros_like(P[i]); qi[x] = 1.0
        else:
            qi = q[i].to(dev).float()
        resid = (P[i] - qi).clamp(min=0.0)
        s = resid.sum()
        resid = resid / s if s.item() > 1e-12 else P[i]
        return i, int(torch.multinomial(resid, 1, generator=generator).item())
    return kk, int(torch.multinomial(P[kk], 1, generator=generator).item())


class NgramDrafter:
    """Prompt-lookup drafting: find the most recent earlier occurrence of the context's last n tokens
    (n = max_ngram .. min_ngram) and propose what followed it. No model, no extra memory."""

    def __init__(self, max_ngram: int = 3, min_ngram: int = 1):
        if not (1 <= min_ngram <= max_ngram):
            raise ValueError("need 1 <= min_ngram <= max_ngram")
        self.max_ngram, self.min_ngram = max_ngram, min_ngram

    def reset(self, max_len: Optional[int] = None):
        pass

    def propose(self, ctx: Sequence[int], k: int, temperature=0.0, top_k=0, top_p=1.0, generator=None):
        ctx = list(ctx)
        L = len(ctx)
        if k <= 0:
            return [], None
        for n in range(min(self.max_ngram, L - 1), self.min_ngram - 1, -1):
            suffix = ctx[L - n:]
            for i in range(L - n - 1, -1, -1):          # most recent earlier match first
                if ctx[i:i + n] == suffix:
                    cont = ctx[i + n:i + n + k]
                    if cont:
                        return cont, None
        return [], None


class DraftModel:
    """A small CausalLM used as drafter. Keeps its own KV cache and the list of tokens it contains; on every call
    it rolls back to the longest common prefix with the new context (so rejected drafts are discarded) and
    feeds only the missing tokens."""

    def __init__(self, model):
        self.model = model.eval()
        self.cache: Optional[KVCache] = None
        self.tokens: List[int] = []

    def reset(self, max_len: int):
        p = next(self.model.parameters())
        self.cache = KVCache(self.model.cfg, 1, max_len, p.dtype, p.device)
        self.tokens = []

    @torch.no_grad()
    def propose(self, ctx: Sequence[int], k: int, temperature=0.0, top_k=0, top_p=1.0, generator=None):
        if self.cache is None:
            raise RuntimeError("call reset(max_len) first")
        if k <= 0:
            return [], None
        ctx = list(ctx)
        L = 0
        for a, b in zip(self.tokens, ctx):
            if a != b:
                break
            L += 1
        L = min(L, len(ctx) - 1, self.cache.seq_len)   # always feed >= 1 token so we get fresh logits
        self.cache.crop(L)
        self.tokens = self.tokens[:L]
        dev = next(self.model.parameters()).device
        feed = ctx[L:]
        toks, qs = [], []
        for j in range(k):
            logits = self.model(torch.tensor([feed], device=dev), cache=self.cache, logits_to_keep=1)[:, -1]
            self.tokens.extend(feed)
            if temperature == 0.0:
                t = int(logits.argmax(-1).item())
            else:
                q = filtered_probs(logits, temperature, top_k, top_p)[0]
                t = int(torch.multinomial(q, 1, generator=generator).item())
                qs.append(q)
            toks.append(t)
            feed = [t]
        return toks, (torch.stack(qs) if qs else None)


@torch.no_grad()
def speculative_generate(target, drafter, ids, max_new_tokens: int = 32, k: int = 4, *, temperature: float = 0.0,
                         top_k: int = 0, top_p: float = 1.0, eos_id: Optional[int] = None, generator=None,
                         return_stats: bool = False):
    """Speculative decode. ids: [1,T]. Returns [1, T+new] (and SpecStats). Stops at eos_id (inclusive) or
    max_new_tokens. With temperature == 0 the result equals `generate(target, ids, ...)`."""
    if ids.dim() != 2 or ids.shape[0] != 1 or ids.shape[1] < 1:
        raise ValueError("speculative_generate supports batch size 1: ids must be [1,T] with T >= 1")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    if k < 1:
        raise ValueError("k must be >= 1")
    _validate(temperature, top_k, top_p)
    if isinstance(drafter, DraftModel) and drafter.model.cfg.vocab_size != target.cfg.vocab_size:
        raise ValueError("draft and target must share a vocabulary")
    target.eval()
    T = ids.shape[1]
    dev = ids.device
    cache = KVCache(target.cfg, 1, T + max_new_tokens, target.embed_tokens.weight.dtype, dev)
    drafter.reset(T + max_new_tokens)
    st = SpecStats()
    _sync(dev)
    t0 = t_prev = time.perf_counter()
    logits = target(ids, cache=cache, logits_to_keep=1)
    first = int(sample(logits[:, -1], temperature, top_k, top_p, generator).item())
    out = ids[0].tolist() + [first]
    gen = 1
    done = eos_id is not None and first == eos_id
    _sync(dev)
    now = time.perf_counter(); st.ttft = now - t_prev; t_prev = now
    while gen < max_new_tokens and not done:
        kk = min(k, max_new_tokens - gen - 1)           # never draft past the token budget
        draft, q = drafter.propose(out, kk, temperature, top_k, top_p, generator) if kk > 0 else ([], None)
        draft = list(draft)[:kk]
        if q is not None:
            q = q[:len(draft)]
        n = len(out)                                     # cache holds out[:-1] (n-1 tokens)
        inp = torch.tensor([[out[-1]] + draft], device=dev)
        tl = target(inp, cache=cache, logits_to_keep=len(draft) + 1)[0]
        a, extra = speculative_verify(draft, q, tl, temperature, top_k, top_p, generator)
        new = draft[:a] + [extra]
        cache.crop(n + a)                                # keep last token + accepted drafts, drop the rest
        if eos_id is not None and eos_id in new:
            new = new[:new.index(eos_id) + 1]
            done = True
        out.extend(new)
        gen += len(new)
        st.steps += 1; st.proposed += len(draft); st.accepted += a; st.accept_hist.append(a)
        _sync(dev)
        now = time.perf_counter(); st.step_times.append(now - t_prev); t_prev = now
    st.new_tokens = gen
    st.total = time.perf_counter() - t0
    res = torch.tensor([out], dtype=ids.dtype, device=dev)
    return (res, st) if return_stats else res
