"""M4 tests: paged KV cache, block allocator, paged attention parity, continuous batching engine,
preemption, per-request sampling, serving simulation, benchmark. Offline, CPU."""
import csv
import os
import tempfile
import unittest

import torch

from nanoinfer.cache import BlockAllocator, OutOfBlocks, PagedKVCache, KVCache
from nanoinfer.cache.paged import paged_block_bytes, num_blocks_for_budget
from nanoinfer.decoding import generate_ragged
from nanoinfer.engine import LLMEngine, serve_continuous_closed_loop
from nanoinfer.model import layers as L
from nanoinfer.scheduler import (ContinuousScheduler, Request, SamplingParams, Sequence, SeqStatus,
                                 serve_closed_loop)
from tests.test_m2 import make
from tests.test_m3 import individual, rnd

V = 257


class Allocator(unittest.TestCase):
    def test_alloc_free_exhaust(self):
        a = BlockAllocator(4)
        ids = [a.alloc() for _ in range(4)]
        self.assertEqual(sorted(ids), [0, 1, 2, 3])
        self.assertEqual((a.num_free, a.num_used), (0, 4))
        with self.assertRaises(OutOfBlocks): a.alloc()
        a.free(ids[:2])
        self.assertEqual((a.num_free, a.num_used), (2, 2))
        self.assertIn(a.alloc(), ids[:2])

    def test_double_free_and_invalid(self):
        a = BlockAllocator(3); b = a.alloc(); a.free([b])
        with self.assertRaises(ValueError): a.free([b])
        with self.assertRaises(ValueError): a.free([2])      # never allocated
        with self.assertRaises(ValueError): a.free([99])
        with self.assertRaises(ValueError): BlockAllocator(0)

    def test_shuffle_is_a_permutation_and_deterministic(self):
        x = [BlockAllocator(16, shuffle_seed=3).alloc() for _ in range(2)]
        y = [BlockAllocator(16, shuffle_seed=3).alloc() for _ in range(2)]
        self.assertEqual(x, y)
        a = BlockAllocator(16, shuffle_seed=1)
        self.assertEqual(sorted(a.alloc() for _ in range(16)), list(range(16)))


class PagedCache(unittest.TestCase):
    def setUp(self):
        self.m, _ = make()
        self.cfg = self.m.cfg

    def test_slot_math_and_lifecycle(self):
        c = PagedKVCache(self.cfg, 8, 4, torch.float32, shuffle_seed=0)
        s = c.allocate(7, 6)                                  # 6 tokens -> 2 blocks of 4
        tbl = c.block_tables[7]
        self.assertEqual(len(tbl), 2)
        self.assertEqual(s.tolist(), [tbl[0] * 4 + i for i in range(4)] + [tbl[1] * 4 + i for i in range(2)])
        self.assertEqual(c.num_free_blocks, 6)
        self.assertAlmostEqual(c.internal_fragmentation(), 1 - 6 / 8)
        self.assertEqual(c.reserve_slot(7), tbl[1] * 4 + 2)   # tail block has room: no new block
        self.assertEqual(c.reserve_slot(7), tbl[1] * 4 + 3)
        self.assertEqual(len(c.block_tables[7]), 2)
        slot = c.reserve_slot(7)                              # block boundary -> new block
        self.assertEqual(len(c.block_tables[7]), 3)
        self.assertEqual(slot, c.block_tables[7][2] * 4)
        self.assertEqual(c.num_tokens[7], 9)
        c.free(7)
        self.assertEqual((c.num_free_blocks, c.num_used_blocks), (8, 0))
        self.assertEqual(c.peak_used_blocks, 3)
        with self.assertRaises(KeyError): c.free(7)

    def test_allocate_errors_and_capacity(self):
        c = PagedKVCache(self.cfg, 3, 4, torch.float32)
        c.allocate(0, 8)
        with self.assertRaises(ValueError): c.allocate(0, 1)         # duplicate sid
        with self.assertRaises(ValueError): c.allocate(1, 0)
        with self.assertRaises(OutOfBlocks): c.allocate(1, 9)        # needs 3 blocks, 1 free
        self.assertNotIn(1, c.block_tables)                           # failed allocate leaves no state
        c.allocate(1, 4)
        self.assertFalse(c.can_reserve_slot(1))                       # tail full, pool empty
        self.assertTrue(c.can_reserve_slot(0) is False)
        c.free(0)
        self.assertTrue(c.can_reserve_slot(1))
        with self.assertRaises(ValueError): PagedKVCache(self.cfg, 2, 0)

    def test_write_read_roundtrip_across_blocks(self):
        c = PagedKVCache(self.cfg, 16, 3, torch.float32, shuffle_seed=5)
        ids = {s: rnd(n) for s, n in ((0, 7), (1, 4), (2, 10))}
        for s, p in ids.items():
            c.allocate(s, len(p))
            t = torch.tensor([p])
            with torch.no_grad():
                self.m.forward_paged(t, torch.arange(len(p)), c, c.prefill_batch(s), logits_to_keep=1)
        for s, p in ids.items():
            ref = KVCache(self.cfg, 1, len(p), torch.float32)
            with torch.no_grad():
                self.m(torch.tensor([p]), cache=ref)
            for layer in range(self.cfg.num_layers):
                k, v = c.read(layer, s)
                self.assertTrue(torch.allclose(k, ref.k[layer][0, :, :len(p)].transpose(0, 1), atol=1e-6))
                self.assertTrue(torch.allclose(v, ref.v[layer][0, :, :len(p)].transpose(0, 1), atol=1e-6))

    def test_memory_math(self):
        b = paged_block_bytes(self.cfg, 16, torch.float32)
        c = PagedKVCache(self.cfg, 5, 16, torch.float32)
        self.assertEqual(c.nbytes, 5 * b)
        self.assertEqual(num_blocks_for_budget(self.cfg, 5 * b + 3, 16, torch.float32), 5)
        with self.assertRaises(ValueError): num_blocks_for_budget(self.cfg, b - 1, 16, torch.float32)


class PagedAttentionParity(unittest.TestCase):
    def _run(self, kind, tie, kv, block_size):
        m, _ = make(kind, tie, kv)
        prompts = [rnd(3), rnd(9), rnd(5)]
        n_new = 6
        c = PagedKVCache(m.cfg, 40, block_size, torch.float32, shuffle_seed=11)
        seqs = {}
        with torch.no_grad():
            for i, p in enumerate(prompts):
                c.allocate(i, len(p))
                lg = m.forward_paged(torch.tensor([p]), torch.arange(len(p)), c, c.prefill_batch(i), 1)
                self.assertTrue(torch.allclose(lg[0, -1], m(torch.tensor([p]))[0, -1], atol=1e-4))
                seqs[i] = p + [int(lg[0, -1].argmax())]
            for _ in range(n_new - 1):
                sids = list(seqs)
                slots = [c.reserve_slot(s) for s in sids]
                ids = torch.tensor([[seqs[s][-1]] for s in sids])
                pos = torch.tensor([[c.num_tokens[s] - 1] for s in sids])
                lg = m.forward_paged(ids, pos, c, c.decode_batch(sids, slots), 1)
                for j, s in enumerate(sids):
                    full = m(torch.tensor([seqs[s]]))[0, -1]            # no-cache reference over whole prefix
                    self.assertTrue(torch.allclose(lg[j, -1], full, atol=1e-4), (kind, kv, block_size, s))
                    seqs[s].append(int(lg[j, -1].argmax()))
        for i, p in enumerate(prompts):
            self.assertEqual(seqs[i][len(p):], individual(m, p, n_new))

    def test_matrix(self):
        for kind, tie, kv in (("qwen2", True, 2), ("llama", False, 4), ("qwen2", False, 1)):
            for bs in (1, 3, 16):
                self._run(kind, tie, kv, bs)

    def test_gqa_fallback_same(self):
        m, _ = make(); c = PagedKVCache(m.cfg, 20, 4, torch.float32)
        p = rnd(6); c.allocate(0, 6)
        outs = []
        try:
            for flag in (True, False):
                L.USE_ENABLE_GQA = flag
                c.free(0); c.allocate(0, 6)
                with torch.no_grad():
                    m.forward_paged(torch.tensor([p]), torch.arange(6), c, c.prefill_batch(0), 1)
                    s = c.reserve_slot(0)
                    outs.append(m.forward_paged(torch.tensor([[3]]), torch.tensor([[6]]), c,
                                                c.decode_batch([0], [s]), 1))
        finally:
            L.USE_ENABLE_GQA = True
        self.assertTrue(torch.allclose(outs[0], outs[1], atol=1e-5))

    def test_unused_and_stale_slots_never_leak(self):
        m, _ = make(); prompts = [rnd(5), rnd(2)]
        res = []
        for fill in (0.0, 1e4, -1e4):
            c = PagedKVCache(m.cfg, 12, 4, torch.float32, shuffle_seed=2)
            for t in c.k + c.v: t.fill_(fill)                    # garbage in every slot incl. block 0 / tails
            e = LLMEngine(m, 12, 4)
            e.cache = c; e.scheduler.cache = c
            res.append(e.generate(prompts, 6))
        self.assertEqual(res[0], res[1]); self.assertEqual(res[0], res[2])


class EngineCorrectness(unittest.TestCase):
    def test_matches_individual_and_hf(self):
        for kind, tie, kv in (("qwen2", True, 2), ("llama", False, 4), ("qwen2", False, 1)):
            m, ref = make(kind, tie, kv)
            prompts = [rnd(n) for n in (3, 7, 5, 1, 12, 4, 9)]
            e = LLMEngine(m, num_blocks=64, block_size=4, max_num_seqs=3, shuffle_seed=1)   # 7 reqs > 3 slots
            out = e.generate(prompts, [10, 4, 12, 6, 3, 9, 7])
            for p, n, o in zip(prompts, [10, 4, 12, 6, 3, 9, 7], out):
                self.assertEqual(o, individual(m, p, n), (kind, len(p)))
            hf = ref.generate(torch.tensor([prompts[1]]), max_new_tokens=4, do_sample=False, min_new_tokens=4,
                              pad_token_id=0, eos_token_id=None)[0, 7:].tolist()
            self.assertEqual(out[1], hf)
            self.assertEqual(e.cache.num_used_blocks, 0)                      # no leak
            self.assertFalse(e.cache.block_tables)

    def test_equals_static_ragged(self):
        m, _ = make(); prompts = [rnd(n) for n in (4, 11, 6, 2)]
        st = generate_ragged(m, prompts, [8, 5, 9, 3]).tokens
        self.assertEqual(LLMEngine(m, 40, 8).generate(prompts, [8, 5, 9, 3]), st)

    def test_block_size_does_not_change_output(self):
        m, _ = make(); prompts = [rnd(n) for n in (5, 9, 3)]
        outs = [LLMEngine(m, 200, bs, shuffle_seed=bs).generate(prompts, 8) for bs in (1, 2, 5, 16, 64)]
        for o in outs[1:]: self.assertEqual(o, outs[0])

    def test_eos_per_request(self):
        m, _ = make(); prompts = [rnd(4), rnd(6), rnd(2)]
        eos = individual(m, prompts[0], 1)[0]
        e = LLMEngine(m, 40, 4)
        out = e.generate(prompts, 10, eos_id=eos)
        for p, o in zip(prompts, out): self.assertEqual(o, individual(m, p, 10, eos))
        self.assertEqual(out[0], [eos])
        self.assertEqual(e.get(0).finish_reason, "eos")
        self.assertEqual(e.cache.num_used_blocks, 0)

    def test_finish_reasons_and_lengths(self):
        m, _ = make(); e = LLMEngine(m, 40, 4)
        a = e.add_request(rnd(3), 1); b = e.add_request(rnd(3), 5)
        e.run_until_done()
        self.assertEqual((len(e.get(a).output_ids), len(e.get(b).output_ids)), (1, 5))
        self.assertEqual({e.get(a).finish_reason, e.get(b).finish_reason}, {"length"})

    def test_one_token_prompts(self):
        m, _ = make(); e = LLMEngine(m, 20, 2)
        out = e.generate([[5], [6]], 4)
        self.assertEqual(out, [individual(m, [5], 4), individual(m, [6], 4)])

    def test_bf16_runs(self):
        m, _ = make(dtype=torch.bfloat16)
        out = LLMEngine(m, 30, 4).generate([rnd(3), rnd(6)], 5)
        self.assertEqual([len(o) for o in out], [5, 5])

    def test_arg_validation(self):
        m, _ = make(); e = LLMEngine(m, 4, 4)           # pool = 16 tokens
        with self.assertRaises(ValueError): e.add_request([], 3)
        with self.assertRaises(ValueError): e.add_request([1], 0)
        with self.assertRaises(ValueError): e.add_request([1] * 100, 100)          # > max_seq_len 128
        with self.assertRaises(ValueError): e.add_request([1] * 10, 10)            # 20 tokens > 16-token pool
        self.assertFalse(e.has_unfinished())                                      # nothing half-registered
        with self.assertRaises(ValueError): e.generate([[1], [2]], [3])
        with self.assertRaises(ValueError): SamplingParams(temperature=-1)
        with self.assertRaises(ValueError): SamplingParams(top_p=0.0)
        with self.assertRaises(ValueError): SamplingParams(top_k=-1)
        self.assertEqual(e.step(), [])


class ContinuousBatchingBehaviour(unittest.TestCase):
    def test_short_request_leaves_early_and_slot_is_reused(self):
        m, _ = make()
        e = LLMEngine(m, 64, 4, max_num_seqs=2)
        long_ = e.add_request(rnd(4), 30); short = e.add_request(rnd(4), 3); late = e.add_request(rnd(4), 3)
        order = []
        while e.has_unfinished():
            order += [s.rid for s in e.step()]
        # `late` is admitted as soon as `short` frees its slot and finishes long before `long_` does
        self.assertEqual(order, [short, late, long_])
        # static batching with the same 2-slot limit would hold the short row's slot until the long one ends
        self.assertLess(e.get(late).finish_time, e.get(long_).finish_time)

    def test_zero_idle_waste_vs_static(self):
        m, _ = make()
        prompts = [rnd(4), rnd(4), rnd(4), rnd(4)]; mnt = [30, 2, 2, 2]
        st = generate_ragged(m, prompts[:2], mnt[:2])
        self.assertGreater(st.decode_slots_wasted, 0)
        e = LLMEngine(m, 64, 4, max_num_seqs=2); e.generate(prompts, mnt)
        # every decode slot yields one kept token: total decode slots == sum(mnt - 1)
        self.assertEqual(e.stats.decode_slots, sum(n - 1 for n in mnt))
        self.assertEqual(e.stats.prefill_tokens, 16)             # no padding tokens ever processed

    def test_max_num_seqs_and_prefill_budget_respected(self):
        m, _ = make(); e = LLMEngine(m, 100, 4, max_num_seqs=2, max_prefill_tokens=10)
        for _ in range(5): e.add_request(rnd(6), 4)
        peak = 0
        while e.has_unfinished():
            e.step(); peak = max(peak, len(e.scheduler.running))
        self.assertLessEqual(peak, 2)
        # budget 10 tokens, prompts of 6: only one prefill per step, still always makes progress
        e2 = LLMEngine(m, 100, 4, max_num_seqs=8, max_prefill_tokens=10)
        for _ in range(3): e2.add_request(rnd(6), 2)
        e2.step()
        self.assertEqual(len(e2.scheduler.running), 1)
        e3 = LLMEngine(m, 100, 4, max_num_seqs=8, max_prefill_tokens=2)    # prompt > budget still admitted
        e3.add_request(rnd(9), 2); e3.step(); self.assertEqual(len(e3.scheduler.running), 1)

    def test_fcfs_no_head_of_line_skipping(self):
        m, _ = make()
        e = LLMEngine(m, 4, 4, max_num_seqs=8)               # 4 blocks = 16 tokens
        a = e.add_request(rnd(8), 2)                         # 2 blocks
        big = e.add_request(rnd(12), 2)                      # 3 blocks -> cannot start while `a` holds 2
        small = e.add_request(rnd(2), 2)                     # would fit, but must NOT jump the queue
        e.step()
        self.assertEqual([s.rid for s in e.scheduler.running], [a])
        self.assertEqual([s.rid for s in e.scheduler.waiting], [big, small])
        e.run_until_done()
        self.assertLess(e.get(big).start_time, e.get(small).start_time + 1e-9)
        self.assertEqual(e.cache.num_used_blocks, 0)

    def test_watermark_does_not_deadlock(self):
        m, _ = make(); e = LLMEngine(m, 4, 4, watermark_blocks=3)     # even a lone request must run
        out = e.generate([rnd(10)], 5)
        self.assertEqual(out[0], individual(m, e.get(0).prompt_ids, 5))


class Preemption(unittest.TestCase):
    def test_preempt_and_recompute_is_exact(self):
        m, _ = make()
        prompts = [rnd(5), rnd(6), rnd(4), rnd(7)]; mnt = [14, 12, 15, 10]
        e = LLMEngine(m, num_blocks=9, block_size=4, max_num_seqs=4, shuffle_seed=3)   # 36 tokens of KV only
        out = e.generate(prompts, mnt)
        self.assertGreater(e.stats.preemptions, 0)
        for p, n, o in zip(prompts, mnt, out): self.assertEqual(o, individual(m, p, n))
        self.assertEqual(e.cache.num_used_blocks, 0)
        self.assertLessEqual(e.stats.peak_used_blocks, 9)
        self.assertGreater(sum(e.get(i).num_preemptions for i in range(4)), 0)

    def test_victim_is_newest_and_oldest_never_preempted(self):
        m, _ = make()
        e = LLMEngine(m, num_blocks=6, block_size=4, max_num_seqs=3)
        rids = [e.add_request(rnd(4), 16) for _ in range(3)]
        e.run_until_done()
        self.assertEqual(e.get(rids[0]).num_preemptions, 0)
        self.assertGreater(e.get(rids[2]).num_preemptions + e.get(rids[1]).num_preemptions, 0)
        self.assertGreaterEqual(e.get(rids[2]).num_preemptions, e.get(rids[1]).num_preemptions)

    def test_preempted_keeps_fcfs_order_and_finishes_everything(self):
        m, _ = make(); e = LLMEngine(m, 5, 4, max_num_seqs=4)
        rids = [e.add_request(rnd(3), 14) for _ in range(5)]
        e.run_until_done()
        self.assertEqual(sorted(s.rid for s in e._seqs.values() if s.status == SeqStatus.FINISHED), rids)
        for r in rids: self.assertEqual(len(e.get(r).output_ids), 14)

    def test_block_size_1_stress(self):
        m, _ = make()
        prompts = [rnd(n) for n in (3, 5, 2, 6)]; mnt = [9, 7, 11, 5]
        e = LLMEngine(m, num_blocks=22, block_size=1, max_num_seqs=4, shuffle_seed=9)
        out = e.generate(prompts, mnt)
        for p, n, o in zip(prompts, mnt, out): self.assertEqual(o, individual(m, p, n))

    def test_sampling_survives_preemption_shape(self):
        m, _ = make()
        e = LLMEngine(m, 9, 4, max_num_seqs=4)
        out = e.generate([rnd(5), rnd(6), rnd(4)], 12, params=SamplingParams(0.9, 20, 0.95, seed=7))
        self.assertTrue(all(len(o) == 12 and all(0 <= t < V for t in o) for o in out))


class SchedulerUnit(unittest.TestCase):
    def _seq(self, rid, n, mnt=4):
        return Sequence(rid, rnd(n), mnt, None, SamplingParams(), 0.0, order=rid)

    def test_admission_order_and_status(self):
        m, _ = make(); c = PagedKVCache(m.cfg, 10, 4, torch.float32)
        s = ContinuousScheduler(c, max_num_seqs=2)
        for i in range(3): s.add(self._seq(i, 4))
        o = s.schedule()
        self.assertEqual([q.rid for q in o.prefill], [0, 1])
        self.assertEqual([q.rid for q in s.waiting], [2])
        self.assertTrue(all(q.status == SeqStatus.RUNNING for q in o.prefill))
        self.assertEqual(o.decode, [])                               # fresh prefills do not decode this step

    def test_reject_impossible_and_bad_args(self):
        m, _ = make(); c = PagedKVCache(m.cfg, 2, 4, torch.float32)
        s = ContinuousScheduler(c)
        with self.assertRaises(ValueError): s.add(self._seq(0, 8, 4))       # 12 tokens = 3 blocks > 2
        for kw in ({"max_num_seqs": 0}, {"max_prefill_tokens": 0}, {"watermark_blocks": -1}):
            with self.assertRaises(ValueError): ContinuousScheduler(c, **kw)

    def test_waiting_insert_keeps_order(self):
        m, _ = make(); c = PagedKVCache(m.cfg, 10, 4, torch.float32)
        s = ContinuousScheduler(c)
        for i in (2, 0, 1): s.add(self._seq(i, 2))
        self.assertEqual([q.rid for q in s.waiting], [0, 1, 2])


class PerRequestSampling(unittest.TestCase):
    def test_seeded_output_independent_of_co_tenants(self):
        m, _ = make(); p = rnd(6); sp = SamplingParams(0.8, 30, 0.9, seed=42)
        e1 = LLMEngine(m, 60, 4); a = e1.generate([p], 10, params=sp)[0]
        e2 = LLMEngine(m, 60, 4)
        r = e2.add_request(p, 10, params=sp)
        for k in range(3): e2.add_request(rnd(5), 7, params=SamplingParams(1.0, seed=k + 1))
        e2.add_request(rnd(8), 9)                                        # greedy co-tenant
        e2.run_until_done()
        self.assertEqual(e2.get(r).output_ids, a)

    def test_different_seeds_differ_and_mixed_greedy_ok(self):
        m, _ = make(); p = rnd(6)
        e = LLMEngine(m, 80, 4)
        r1 = e.add_request(p, 16, params=SamplingParams(1.5, seed=1))
        r2 = e.add_request(p, 16, params=SamplingParams(1.5, seed=2))
        r3 = e.add_request(p, 16)
        e.run_until_done()
        self.assertNotEqual(e.get(r1).output_ids, e.get(r2).output_ids)
        self.assertEqual(e.get(r3).output_ids, individual(m, p, 16))       # greedy row unaffected by sampled rows


class ServeSim(unittest.TestCase):
    def _reqs(self, lens, n):
        return [Request(i, rnd(l), n if isinstance(n, int) else n[i]) for i, l in enumerate(lens)]

    def test_closed_loop_results_and_timing(self):
        m, _ = make(); rs = self._reqs([3, 9, 5, 2, 7, 4], [5, 2, 7, 3, 4, 6])
        e = LLMEngine(m, 60, 4, max_num_seqs=3)
        res = serve_continuous_closed_loop(e, rs, concurrency=4)
        self.assertEqual(sorted(x.rid for x in res.requests), list(range(6)))
        by = {x.rid: x for x in res.requests}
        for x in res.requests:
            self.assertEqual(x.tokens, individual(m, rs[x.rid].prompt_ids, rs[x.rid].max_new_tokens))
            self.assertEqual(x.out_tokens, rs[x.rid].max_new_tokens)
            self.assertEqual(len(x.itl), x.out_tokens - 1)
            self.assertGreaterEqual(x.queue_time, 0); self.assertGreaterEqual(x.ttft, x.queue_time)
            self.assertGreaterEqual(x.e2e, x.ttft)
        for rid in range(4): self.assertEqual(by[rid].arrival, 0.0)
        finish_abs = {round(x.arrival + x.e2e, 9) for x in res.requests}
        for rid in (4, 5): self.assertIn(round(by[rid].arrival, 9), finish_abs)   # re-issued at a FINISH time
        self.assertGreater(res.wall, 0)

    def test_summarize_compatible_and_zero_waste(self):
        from benchmarks.bench_serving import summarize
        m, _ = make(); rs = self._reqs([3, 9, 5, 2], [5, 2, 7, 3])
        res = serve_continuous_closed_loop(LLMEngine(m, 60, 4, max_num_seqs=4), rs, 4)
        row = summarize(res, 4, 4)
        self.assertEqual(row["waste_pct"], 0.0)
        self.assertEqual(row["out_tokens"], 17)

    def test_args(self):
        m, _ = make(); e = LLMEngine(m, 20, 4)
        with self.assertRaises(ValueError): serve_continuous_closed_loop(e, [], 1)
        with self.assertRaises(ValueError): serve_continuous_closed_loop(e, self._reqs([3], 2), 0)
        e.add_request(rnd(3), 2)
        with self.assertRaises(ValueError): serve_continuous_closed_loop(e, self._reqs([3], 2), 1)   # busy

    def test_fake_clock(self):
        m, _ = make(); t = [0.0]
        def clock(): t[0] += 1.0; return t[0]
        e = LLMEngine(m, 20, 4, clock=clock)
        res = serve_continuous_closed_loop(e, self._reqs([3, 4], 3), 2)
        self.assertGreater(res.wall, 0)
        for x in res.requests: self.assertGreater(x.e2e, 0)

    def test_continuous_beats_static_on_skewed_workload_in_slots(self):
        """Deterministic (clock-free) comparison: row-steps of decode compute needed for the same work."""
        m, _ = make()
        rs = self._reqs([4] * 8, [40, 3, 3, 3, 40, 3, 3, 3])
        st = serve_closed_loop(m, rs, batch_size=4, concurrency=8)
        st_slots = sum(b.decode_slots_total for b in st.batches)
        e = LLMEngine(m, 200, 8, max_num_seqs=4); e.generate([r.prompt_ids for r in rs], [r.max_new_tokens for r in rs])
        self.assertLess(e.stats.decode_slots, st_slots)
        self.assertEqual(e.stats.decode_slots, sum(r.max_new_tokens - 1 for r in rs))


class ContinuousBenchmark(unittest.TestCase):
    def test_compare_sweep_and_csv(self):
        from benchmarks.bench_decode import _tiny_model
        from benchmarks.bench_continuous import run_compare
        from benchmarks.workload import synthetic_workload
        m = _tiny_model(); items = synthetic_workload(8, 512, 0, 12, 6, max_prompt=24, max_out=8)
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "c.csv")
            rows = run_compare(m, items, [2], [4], out, block_size=8, num_blocks=64)
            self.assertEqual(len(rows), 2)
            rd = list(csv.DictReader(open(out)))
            self.assertEqual({r["engine"] for r in rd}, {"static", "continuous"})
            for r in rd:
                self.assertEqual(int(r["out_tokens"]), sum(i.output_len for i in items))
                for k in ("out_tok_s", "ttft_p50_ms", "e2e_p99_ms"):
                    self.assertGreater(float(r[k]), 0, k)
            cont = [r for r in rd if r["engine"] == "continuous"][0]
            self.assertEqual(float(cont["waste_pct"]), 0.0)
            self.assertGreater(int(cont["kv_peak_blocks"]), 0)

    def test_main_cli_tiny(self):
        from benchmarks.bench_continuous import main
        with tempfile.TemporaryDirectory() as d:
            rows = main(["--tiny", "--num-requests", "6", "--batch-sizes", "2", "--concurrency", "3",
                         "--prompt-mean", "10", "--out-mean", "4", "--max-prompt", "20", "--max-out", "6",
                         "--out", os.path.join(d, "x.csv")])
            self.assertEqual(len(rows), 2)


if __name__ == "__main__":
    unittest.main()
