import time
from dataclasses import dataclass
from typing import List, Sequence, Union

import torch

from ..cache.kv_cache import KVCache
from .sampling import sample


def left_pad(prompts: Sequence[Sequence[int]], pad_id: int = 0, device="cpu"):
    """Left-pad ragged prompts -> (ids [B,T] long, mask [B,T] bool). Real tokens are right-aligned so
    every row's next token lands in the same cache slot."""
    if len(prompts) == 0:
        raise ValueError("prompts is empty")
    for p in prompts:
        if len(p) < 1:
            raise ValueError("every prompt needs >= 1 token")
    B, T = len(prompts), max(len(p) for p in prompts)
    ids = torch.full((B, T), pad_id, dtype=torch.long)
    mask = torch.zeros((B, T), dtype=torch.bool)
    for i, p in enumerate(prompts):
        ids[i, T - len(p):] = torch.as_tensor(list(p), dtype=torch.long)
        mask[i, T - len(p):] = True
    return ids.to(device), mask.to(device)


@dataclass
class RaggedResult:
    tokens: List[List[int]]        # generated tokens per row (eos included if hit)
    step_times: List[float]        # seconds since call start, at the end of every step (step 0 = prefill)
    prompt_lens: List[int]
    padded_len: int
    prefill_pad_tokens: int        # padding tokens processed during prefill
    decode_slots_total: int        # (n_steps-1) * B   row-steps executed in decode
    decode_slots_useful: int       # row-steps that produced a kept token

    @property
    def n_steps(self) -> int:
        return len(self.step_times)

    @property
    def finish_len(self) -> List[int]:
        return [len(t) for t in self.tokens]

    @property
    def decode_slots_wasted(self) -> int:
        return self.decode_slots_total - self.decode_slots_useful


@torch.no_grad()
def generate_ragged(model, prompts: Sequence[Sequence[int]], max_new_tokens: Union[int, Sequence[int]] = 32,
                    *, pad_id: int = 0, eos_id=None, temperature: float = 0.0, top_k: int = 0,
                    top_p: float = 1.0, generator=None) -> RaggedResult:
    """STATIC batching over ragged prompts: left-pad, prefill once, decode with a shared KV cache.
    Each row stops at its own eos / its own max_new_tokens, but the batch keeps running (finished rows
    keep occupying a slot) until EVERY row is done - that waste is what continuous batching (M4) removes."""
    t0 = time.perf_counter()
    model.eval()
    B = len(prompts)
    if B == 0:
        raise ValueError("prompts is empty")
    mnt = [int(max_new_tokens)] * B if isinstance(max_new_tokens, int) else [int(x) for x in max_new_tokens]
    if len(mnt) != B:
        raise ValueError("max_new_tokens list must have one entry per prompt")
    if min(mnt) < 1:
        raise ValueError("max_new_tokens must be >= 1")
    dev = model.embed_tokens.weight.device
    dtype = model.embed_tokens.weight.dtype
    ids, pmask = left_pad(prompts, pad_id, dev)
    T0 = ids.shape[1]
    S = T0 + max(mnt)
    if S > model.cfg.max_seq_len:
        raise ValueError(f"padded prompt + new tokens = {S} > max_seq_len {model.cfg.max_seq_len}")
    full_mask = torch.ones((B, S), dtype=torch.bool, device=dev)
    full_mask[:, :T0] = pmask
    cache = KVCache(model.cfg, B, S, dtype, dev)
    tokens: List[List[int]] = [[] for _ in range(B)]
    done = [False] * B
    step_times: List[float] = []
    cur = ids
    for _ in range(max(mnt)):
        am = full_mask[:, :cache.seq_len + cur.shape[1]]
        logits = model(cur, cache=cache, logits_to_keep=1, attention_mask=am)
        nxt = sample(logits[:, -1], temperature, top_k, top_p, generator)
        nl = nxt.tolist()                      # device sync
        step_times.append(time.perf_counter() - t0)
        for i in range(B):
            if not done[i]:
                tokens[i].append(nl[i])
                if (eos_id is not None and nl[i] == eos_id) or len(tokens[i]) >= mnt[i]:
                    done[i] = True
        if all(done):
            break
        cur = torch.tensor([[pad_id if done[i] else nl[i]] for i in range(B)], dtype=torch.long, device=dev)
    lens = [len(p) for p in prompts]
    n_steps = len(step_times)
    return RaggedResult(
        tokens=tokens, step_times=step_times, prompt_lens=lens, padded_len=T0,
        prefill_pad_tokens=B * T0 - sum(lens),
        decode_slots_total=(n_steps - 1) * B,
        decode_slots_useful=sum(len(t) - 1 for t in tokens))
