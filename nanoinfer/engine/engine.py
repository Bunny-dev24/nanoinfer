"""LLMEngine: paged KV cache + continuous batching, driven one iteration at a time by step()."""
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence as Seq

import torch

from ..cache.paged import PagedKVCache
from ..decoding.sampling import sample
from ..scheduler.continuous import ContinuousScheduler, SamplingParams, Sequence, SeqStatus


@dataclass
class EngineStats:
    steps: int = 0
    prefill_calls: int = 0
    prefill_tokens: int = 0
    decode_steps: int = 0
    decode_slots: int = 0        # sum over decode steps of batch size (every one produces a kept token)
    preemptions: int = 0
    peak_used_blocks: int = 0


class LLMEngine:
    def __init__(self, model, num_blocks: int, block_size: int = 16, max_num_seqs: int = 64,
                 max_prefill_tokens: int = 4096, watermark_blocks: int = 0, clock=time.perf_counter,
                 shuffle_seed: Optional[int] = None):
        self.model = model.eval()
        self.dev = model.embed_tokens.weight.device
        self.dtype = model.embed_tokens.weight.dtype
        self.cache = PagedKVCache(model.cfg, num_blocks, block_size, self.dtype, self.dev, shuffle_seed)
        self.scheduler = ContinuousScheduler(self.cache, max_num_seqs, max_prefill_tokens, watermark_blocks)
        self.clock = clock
        self.stats = EngineStats()
        self._next_rid = 0
        self._seqs = {}

    # ---------------- API ----------------
    def add_request(self, prompt_ids: Seq[int], max_new_tokens: int = 32, eos_id: Optional[int] = None,
                    params: Optional[SamplingParams] = None, arrival: Optional[float] = None) -> int:
        prompt_ids = list(prompt_ids)
        if len(prompt_ids) < 1:
            raise ValueError("prompt needs >= 1 token")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if len(prompt_ids) + max_new_tokens > self.model.cfg.max_seq_len:
            raise ValueError(f"prompt + max_new_tokens = {len(prompt_ids) + max_new_tokens} "
                             f"> max_seq_len {self.model.cfg.max_seq_len}")
        rid = self._next_rid
        seq = Sequence(rid, prompt_ids, int(max_new_tokens), eos_id, params or SamplingParams(),
                       self.clock() if arrival is None else arrival, order=rid)
        self.scheduler.add(seq)          # may raise ValueError (never fits) -> nothing registered
        self._next_rid += 1
        self._seqs[rid] = seq
        return rid

    def get(self, rid: int) -> Sequence:
        return self._seqs[rid]

    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished()

    def step(self) -> List[Sequence]:
        """One engine iteration. Returns the sequences that finished in it."""
        if not self.scheduler.has_unfinished():
            return []
        out = self.scheduler.schedule()
        st = self.stats
        st.steps += 1
        st.preemptions = self.scheduler.num_preemptions
        finished: List[Sequence] = []
        with torch.no_grad():
            for seq in out.prefill:
                if seq.start_time is None:
                    seq.start_time = self.clock()
                ids = torch.tensor([seq.all_ids], dtype=torch.long, device=self.dev)
                pb = self.cache.prefill_batch(seq.rid)
                pos = torch.arange(ids.shape[1], device=self.dev)
                logits = self.model.forward_paged(ids, pos, self.cache, pb, logits_to_keep=1)
                st.prefill_calls += 1
                st.prefill_tokens += ids.shape[1]
                tok = self._sample([seq], logits[:, -1])[0]
                self._append(seq, tok, finished)
            if out.decode:
                seqs = out.decode
                ids = torch.tensor([[s.output_ids[-1] if s.output_ids else s.prompt_ids[-1]] for s in seqs],
                                   dtype=torch.long, device=self.dev)
                pos = torch.tensor([[self.cache.num_tokens[s.rid] - 1] for s in seqs],
                                   dtype=torch.long, device=self.dev)
                pb = self.cache.decode_batch([s.rid for s in seqs], out.decode_slots)
                logits = self.model.forward_paged(ids, pos, self.cache, pb, logits_to_keep=1)
                st.decode_steps += 1
                st.decode_slots += len(seqs)
                toks = self._sample(seqs, logits[:, -1])
                for s, t in zip(seqs, toks):
                    self._append(s, t, finished)
        for s in finished:
            self.scheduler.finish(s)
        st.peak_used_blocks = self.cache.peak_used_blocks
        return finished

    def run_until_done(self) -> List[Sequence]:
        done = []
        while self.has_unfinished():
            done.extend(self.step())
        return done

    def generate(self, prompts: Seq[Seq[int]], max_new_tokens=32, eos_id=None,
                 params: Optional[SamplingParams] = None) -> List[List[int]]:
        """Offline convenience: submit everything, run to completion, return generated tokens in input order."""
        mnt = [int(max_new_tokens)] * len(prompts) if isinstance(max_new_tokens, int) else list(max_new_tokens)
        if len(mnt) != len(prompts):
            raise ValueError("max_new_tokens list must have one entry per prompt")
        rids = [self.add_request(p, n, eos_id, params) for p, n in zip(prompts, mnt)]
        self.run_until_done()
        return [self._seqs[r].output_ids for r in rids]

    # ---------------- internals ----------------
    def _sample(self, seqs: List[Sequence], logits) -> List[int]:
        if all(s.params.greedy for s in seqs):
            return logits.argmax(-1).tolist()                       # one sync for the whole batch
        out = []
        for i, s in enumerate(seqs):
            p = s.params
            if p.greedy:
                out.append(int(logits[i].argmax(-1)))
                continue
            if s.generator is None:
                s.generator = torch.Generator(device=logits.device)
                s.generator.manual_seed(p.seed if p.seed is not None else (1234567 + s.rid))
            out.append(int(sample(logits[i:i + 1], p.temperature, p.top_k, p.top_p, s.generator)[0]))
        return out

    def _append(self, seq: Sequence, tok: int, finished: List[Sequence]) -> None:
        now = self.clock()
        seq.output_ids.append(tok)
        seq.token_times.append(now)
        if seq.first_token_time is None:
            seq.first_token_time = now
        if seq.eos_id is not None and tok == seq.eos_id:
            seq.finish_reason = "eos"
        elif len(seq.output_ids) >= seq.max_new_tokens:
            seq.finish_reason = "length"
        if seq.finish_reason is not None:
            seq.finish_time = now
            finished.append(seq)
