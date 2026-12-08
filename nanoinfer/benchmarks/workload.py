"""Workload generation: synthetic (lognormal lengths) or ShareGPT JSON."""
import json
import math
import random
from dataclasses import dataclass
from typing import List

import torch


@dataclass
class WorkItem:
    prompt_ids: List[int]
    output_len: int


def _lognormal_len(rng: random.Random, mean: float, sigma: float, lo: int, hi: int) -> int:
    mu = math.log(mean) - sigma ** 2 / 2
    return int(min(hi, max(lo, round(rng.lognormvariate(mu, sigma)))))


def synthetic_workload(n: int, vocab_size: int, seed: int = 0, prompt_mean: float = 128, out_mean: float = 64,
                       sigma: float = 0.7, min_len: int = 4, max_prompt: int = 512, max_out: int = 256):
    if n < 1:
        raise ValueError("n must be >= 1")
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    items = []
    for _ in range(n):
        pl = _lognormal_len(rng, prompt_mean, sigma, min_len, max_prompt)
        ol = _lognormal_len(rng, out_mean, sigma, min_len, max_out)
        ids = torch.randint(0, vocab_size, (pl,), generator=g).tolist()
        items.append(WorkItem(ids, ol))
    return items


def load_sharegpt(path: str, tokenizer, n: int, seed: int = 0, min_prompt: int = 4, max_prompt: int = 1024,
                  min_out: int = 4, max_out: int = 512):
    """First (human -> gpt) turn pair of each conversation. Prompt = tokenised human turn; target output
    length = tokenised gpt reply length (clipped to max_out). Conversations outside the length limits are
    skipped. `tokenizer.encode(text) -> List[int]`."""
    with open(path) as f:
        data = json.load(f)
    rng = random.Random(seed)
    rng.shuffle(data)
    items = []
    for conv in data:
        turns = conv.get("conversations") or []
        if len(turns) < 2:
            continue
        a, b = turns[0], turns[1]
        if a.get("from") not in ("human", "user") or b.get("from") not in ("gpt", "assistant"):
            continue
        p = tokenizer.encode(a.get("value", ""))
        o = len(tokenizer.encode(b.get("value", "")))
        if not (min_prompt <= len(p) <= max_prompt) or o < min_out:
            continue
        items.append(WorkItem(list(p), min(o, max_out)))
        if len(items) == n:
            return items
    raise ValueError(f"only {len(items)} usable ShareGPT conversations found, wanted {n}")
