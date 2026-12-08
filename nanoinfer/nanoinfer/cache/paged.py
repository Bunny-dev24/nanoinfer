"""PagedAttention-style KV cache (vLLM idea): KV memory is one pool of fixed-size blocks, shared by all
sequences. Each sequence owns a *block table* (logical block i -> physical block id), so sequences grow one
block at a time, never need contiguous memory, and nothing is reserved for tokens that were never produced.

Pool layout per layer: K,V of shape [num_blocks * block_size, kv_heads, head_dim]; token position p of a
sequence lives in flat slot  table[p // block_size] * block_size + p % block_size.
"""
import random
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

class OutOfBlocks(RuntimeError):
    pass


def paged_block_bytes(cfg, block_size: int, dtype=torch.bfloat16) -> int:
    """Bytes of ONE physical block across all layers (K and V)."""
    elt = torch.empty((), dtype=dtype).element_size()
    return 2 * cfg.num_layers * block_size * cfg.num_kv_heads * cfg.head_dim * elt


def num_blocks_for_budget(cfg, budget_bytes: int, block_size: int = 16, dtype=torch.bfloat16) -> int:
    n = int(budget_bytes // paged_block_bytes(cfg, block_size, dtype))
    if n < 1:
        raise ValueError("budget too small for a single KV block")
    return n


class BlockAllocator:
    """Free-list allocator over `num_blocks` physical blocks. Detects double free / foreign ids.
    `shuffle_seed` randomises the initial free order (tests use it to force non-contiguous block tables)."""

    def __init__(self, num_blocks: int, shuffle_seed: Optional[int] = None):
        if num_blocks < 1:
            raise ValueError("num_blocks must be >= 1")
        self.num_blocks = num_blocks
        order = list(range(num_blocks))
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(order)
        self._free = deque(order)
        self._used = set()

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_used(self) -> int:
        return len(self._used)

    def alloc(self) -> int:
        if not self._free:
            raise OutOfBlocks("no free KV blocks")
        b = self._free.popleft()
        self._used.add(b)
        return b

    def free(self, block_ids) -> None:
        for b in block_ids:
            if b not in self._used:
                raise ValueError(f"block {b} is not allocated (double free or invalid id)")
            self._used.remove(b)
            self._free.append(b)


@dataclass
class PagedBatch:
    """Per-step attention metadata shared by all layers.
    prefill: one sequence, B=1, attention over the freshly computed K/V (causal) while K/V are scattered
             into the pool.
    decode : B sequences with 1 new token each; K/V of the whole context are gathered through `gather_idx`."""
    mode: str                                   # "prefill" | "decode"
    slot_mapping: torch.Tensor                  # [B*T] long, flat pool slot of every NEW token (row-major)
    gather_idx: Optional[torch.Tensor] = None   # decode: [B,S] long flat slots (padded entries point at slot 0)
    key_mask: Optional[torch.Tensor] = None     # decode: [B,S] bool, True = real context token


class PagedKVCache:
    def __init__(self, cfg, num_blocks: int, block_size: int = 16, dtype=torch.bfloat16, device="cpu",
                 shuffle_seed: Optional[int] = None):
        if block_size < 1:
            raise ValueError("block_size must be >= 1")
        self.cfg, self.block_size, self.num_blocks = cfg, block_size, num_blocks
        self.dtype, self.device = dtype, torch.device(device)
        self.allocator = BlockAllocator(num_blocks, shuffle_seed)
        shape = (num_blocks * block_size, cfg.num_kv_heads, cfg.head_dim)
        # zero-init on purpose: masked slots are multiplied by prob 0, and 0 * NaN would poison the output
        self.k = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.num_layers)]
        self.v = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.num_layers)]
        self.block_tables: Dict[int, List[int]] = {}
        self.num_tokens: Dict[int, int] = {}
        self.peak_used_blocks = 0

    # ---- capacity ----
    @property
    def num_free_blocks(self) -> int:
        return self.allocator.num_free

    @property
    def num_used_blocks(self) -> int:
        return self.allocator.num_used

    def blocks_needed(self, n_tokens: int) -> int:
        return -(-n_tokens // self.block_size)

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v)

    def internal_fragmentation(self) -> float:
        """Fraction of allocated slots not holding a token (only the tail block of each sequence)."""
        alloc = sum(len(t) for t in self.block_tables.values()) * self.block_size
        if alloc == 0:
            return 0.0
        return 1.0 - sum(self.num_tokens.values()) / alloc

    # ---- sequence lifecycle ----
    def _note_peak(self):
        self.peak_used_blocks = max(self.peak_used_blocks, self.allocator.num_used)

    def allocate(self, sid: int, n_tokens: int) -> torch.Tensor:
        """Reserve blocks for a new sequence holding n_tokens (prefill). Returns slot mapping [n_tokens]."""
        if sid in self.block_tables:
            raise ValueError(f"sequence {sid} already allocated")
        if n_tokens < 1:
            raise ValueError("n_tokens must be >= 1")
        need = self.blocks_needed(n_tokens)
        if need > self.allocator.num_free:
            raise OutOfBlocks(f"need {need} blocks, {self.allocator.num_free} free")
        self.block_tables[sid] = [self.allocator.alloc() for _ in range(need)]
        self.num_tokens[sid] = n_tokens
        self._note_peak()
        return self.slots(sid, 0, n_tokens)

    def can_reserve_slot(self, sid: int) -> bool:
        """True if the next token of `sid` fits (tail block has room, or a free block exists)."""
        return self.num_tokens[sid] < len(self.block_tables[sid]) * self.block_size or self.allocator.num_free > 0

    def reserve_slot(self, sid: int) -> int:
        """Make room for one more token of `sid`; returns its flat slot and counts it as cached."""
        pos = self.num_tokens[sid]
        tbl = self.block_tables[sid]
        if pos == len(tbl) * self.block_size:
            tbl.append(self.allocator.alloc())      # raises OutOfBlocks if none (callers check first)
            self._note_peak()
        self.num_tokens[sid] = pos + 1
        return tbl[pos // self.block_size] * self.block_size + pos % self.block_size

    def free(self, sid: int) -> None:
        self.allocator.free(self.block_tables.pop(sid))
        del self.num_tokens[sid]

    def slots(self, sid: int, start: int, n: int) -> torch.Tensor:
        tbl, bs = self.block_tables[sid], self.block_size
        return torch.tensor([tbl[p // bs] * bs + p % bs for p in range(start, start + n)], dtype=torch.long)

    # ---- batch metadata ----
    def prefill_batch(self, sid: int) -> PagedBatch:
        n = self.num_tokens[sid]
        return PagedBatch("prefill", self.slots(sid, 0, n).to(self.device))

    def decode_batch(self, sids: List[int], new_slots: List[int]) -> PagedBatch:
        """Metadata for one decode step. Call AFTER reserve_slot() for each sid (num_tokens includes the new
        token); `new_slots[i]` is what reserve_slot returned."""
        bs = self.block_size
        lens = [self.num_tokens[s] for s in sids]
        S = max(lens)
        nblk = self.blocks_needed(S)
        tables = torch.zeros((len(sids), nblk), dtype=torch.long)
        for i, s in enumerate(sids):
            t = self.block_tables[s]
            tables[i, :len(t)] = torch.tensor(t, dtype=torch.long)
        pos = torch.arange(S)[None, :]
        idx = tables.gather(1, (pos // bs).expand(len(sids), S)) * bs + pos % bs
        mask = pos < torch.tensor(lens)[:, None]
        return PagedBatch("decode", torch.tensor(new_slots, dtype=torch.long).to(self.device),
                          idx.to(self.device), mask.to(self.device))

    def read(self, layer: int, sid: int):
        """Debug/test helper: contiguous (K,V) of a sequence, each [n, kv_heads, head_dim]."""
        s = self.slots(sid, 0, self.num_tokens[sid]).to(self.device)
        return self.k[layer][s], self.v[layer][s]
