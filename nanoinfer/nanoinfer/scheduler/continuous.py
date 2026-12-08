"""Continuous (iteration-level) batching scheduler with paged KV memory (Orca / vLLM style).

Every engine step:
  1. DECODE RESERVATION - each running sequence needs one KV slot for its next token. If the pool is out of
     blocks, the most recently admitted running sequence is PREEMPTED (blocks freed, goes back to the front of
     the waiting queue, recomputed later by re-prefilling prompt+generated tokens).
  2. ADMISSION - strict FCFS from the waiting queue while there are free blocks, a free sequence slot
     (max_num_seqs) and prefill-token budget left. No head-of-line skipping => no starvation.
Finished sequences leave immediately and their blocks are reusable in the very same step cycle - that is the
whole point versus static batching, where a finished row keeps its slot until the slowest row ends.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class SeqStatus(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class SamplingParams:
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    seed: Optional[int] = None

    def __post_init__(self):
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0, 1]")

    @property
    def greedy(self) -> bool:
        return self.temperature == 0.0


@dataclass(eq=False)
class Sequence:
    rid: int
    prompt_ids: List[int]
    max_new_tokens: int
    eos_id: Optional[int]
    params: SamplingParams
    arrival: float
    order: int                                   # FCFS rank (stable across preemptions)
    output_ids: List[int] = field(default_factory=list)
    status: SeqStatus = SeqStatus.WAITING
    num_preemptions: int = 0
    start_time: Optional[float] = None           # first admission (queueing delay ends here)
    first_token_time: Optional[float] = None
    token_times: List[float] = field(default_factory=list)
    finish_time: Optional[float] = None
    finish_reason: Optional[str] = None          # "eos" | "length"
    generator: object = None

    @property
    def all_ids(self) -> List[int]:
        return self.prompt_ids + self.output_ids

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)


@dataclass
class ScheduleOutput:
    prefill: List[Sequence]
    decode: List[Sequence]
    decode_slots: List[int]                      # flat KV slot reserved for each decode sequence
    preempted: List[Sequence]


class ContinuousScheduler:
    def __init__(self, cache, max_num_seqs: int = 64, max_prefill_tokens: int = 4096, watermark_blocks: int = 0):
        if max_num_seqs < 1 or max_prefill_tokens < 1 or watermark_blocks < 0:
            raise ValueError("max_num_seqs/max_prefill_tokens must be >= 1 and watermark_blocks >= 0")
        self.cache = cache
        self.max_num_seqs, self.max_prefill_tokens, self.watermark = max_num_seqs, max_prefill_tokens, watermark_blocks
        self.waiting: List[Sequence] = []
        self.running: List[Sequence] = []
        self.num_preemptions = 0

    def add(self, seq: Sequence) -> None:
        """Queue a sequence. Rejects requests that could never fit even alone in an empty pool."""
        need = self.cache.blocks_needed(seq.num_tokens + seq.max_new_tokens - len(seq.output_ids))
        if need > self.cache.num_blocks:
            raise ValueError(f"request needs {need} KV blocks but the pool only has {self.cache.num_blocks}")
        self._insert_waiting(seq)

    def _insert_waiting(self, seq: Sequence) -> None:
        seq.status = SeqStatus.WAITING
        i = 0
        while i < len(self.waiting) and self.waiting[i].order < seq.order:
            i += 1
        self.waiting.insert(i, seq)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def _preempt(self, seq: Sequence) -> None:
        self.running.remove(seq)
        self.cache.free(seq.rid)
        seq.num_preemptions += 1
        self.num_preemptions += 1
        self._insert_waiting(seq)

    def schedule(self) -> ScheduleOutput:
        c = self.cache
        preempted: List[Sequence] = []
        decode: List[Sequence] = []
        slots: List[int] = []
        # 1. one KV slot per running sequence (oldest first; victims are taken from the newest end)
        for seq in list(self.running):
            if seq.status != SeqStatus.RUNNING:
                continue
            while not c.can_reserve_slot(seq.rid):
                victim = self.running[-1]
                self._preempt(victim)
                preempted.append(victim)
                if victim is seq:
                    break
            if seq in self.running:
                slots.append(c.reserve_slot(seq.rid))
                decode.append(seq)
        # 2. FCFS admission (skipped in a step that had to preempt, otherwise we would thrash)
        prefill: List[Sequence] = []
        budget = self.max_prefill_tokens
        while self.waiting and not preempted and len(self.running) < self.max_num_seqs:
            seq = self.waiting[0]
            n = seq.num_tokens
            if prefill and n > budget:
                break
            need = c.blocks_needed(n)
            wm = self.watermark if self.running else 0
            if c.num_free_blocks - need < wm or need > c.num_free_blocks:
                break
            self.waiting.pop(0)
            c.allocate(seq.rid, n)
            seq.status = SeqStatus.RUNNING
            self.running.append(seq)
            prefill.append(seq)
            budget -= n
        return ScheduleOutput(prefill, decode, slots, preempted)

    def finish(self, seq: Sequence) -> None:
        self.running.remove(seq)
        self.cache.free(seq.rid)
        seq.status = SeqStatus.FINISHED
