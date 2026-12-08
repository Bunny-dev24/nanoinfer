"""M3 tests: ragged batching, masks, static scheduler, workload, serving benchmark. Offline, CPU."""
import csv
import json
import os
import tempfile
import unittest

import torch

from nanoinfer.cache import KVCache
from nanoinfer.decoding import generate, generate_ragged, left_pad
from nanoinfer.model import layers as L
from nanoinfer.scheduler import Request, select_batch, serve_closed_loop
from tests.test_m2 import make

V = 257


def rnd(n):
    return torch.randint(0, V, (n,)).tolist()


def individual(m, prompt, n, eos=None):
    out = generate(m, torch.tensor([prompt]), n, eos_id=eos)[0, len(prompt):].tolist()
    if eos is not None and eos in out:
        out = out[:out.index(eos) + 1]
    return out


class LeftPad(unittest.TestCase):
    def test_layout(self):
        ids, mask = left_pad([[1, 2, 3], [4], [5, 6]], pad_id=9)
        self.assertEqual(ids.tolist(), [[1, 2, 3], [9, 9, 4], [9, 5, 6]])
        self.assertEqual(mask.tolist(), [[1, 1, 1], [0, 0, 1], [0, 1, 1]])

    def test_errors(self):
        with self.assertRaises(ValueError): left_pad([])
        with self.assertRaises(ValueError): left_pad([[1], []])


class MaskedForward(unittest.TestCase):
    def test_padded_batch_equals_single(self):
        for kind, tie, kv in (("qwen2", True, 2), ("llama", False, 4), ("qwen2", False, 1)):
            m, _ = make(kind, tie, kv)
            prompts = [rnd(3), rnd(8), rnd(5)]
            ids, mask = left_pad(prompts, 0)
            T = ids.shape[1]
            with torch.no_grad():
                for use_cache in (False, True):
                    c = KVCache(m.cfg, 3, T + 2, torch.float32) if use_cache else None
                    lg = m(ids, cache=c, attention_mask=mask)
                    self.assertTrue(torch.isfinite(lg).all(), (kind, use_cache))
                    for i, p in enumerate(prompts):
                        single = m(torch.tensor([p]))[0]
                        self.assertTrue(torch.allclose(lg[i, T - len(p):], single, atol=1e-4),
                                        (kind, kv, use_cache, i))

    def test_gqa_fallback_same_with_mask(self):
        m, _ = make(); ids, mask = left_pad([rnd(4), rnd(9)], 0)
        try:
            with torch.no_grad():
                L.USE_ENABLE_GQA = True;  a = m(ids, attention_mask=mask)
                L.USE_ENABLE_GQA = False; b = m(ids, attention_mask=mask)
        finally:
            L.USE_ENABLE_GQA = True
        self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def test_padding_content_is_irrelevant(self):
        m, _ = make(); prompts = [rnd(3), rnd(7)]
        a, ma = left_pad(prompts, 0); b, mb = left_pad(prompts, 200)
        with torch.no_grad():
            la, lb = m(a, attention_mask=ma), m(b, attention_mask=mb)
        self.assertTrue(torch.allclose(la[0, -3:], lb[0, -3:], atol=1e-5))

    def test_all_ones_mask_equals_no_mask(self):
        m, _ = make(); ids = torch.randint(0, V, (2, 9))
        with torch.no_grad():
            self.assertTrue(torch.allclose(m(ids), m(ids, attention_mask=torch.ones(2, 9)), atol=1e-5))

    def test_bad_mask_shape(self):
        m, _ = make(); ids = torch.randint(0, V, (2, 5))
        with self.assertRaises(ValueError): m(ids, attention_mask=torch.ones(2, 4))
        c = KVCache(m.cfg, 2, 8, torch.float32); m(ids, cache=c, attention_mask=torch.ones(2, 5))
        with self.assertRaises(ValueError): m(ids[:, :1], cache=c, attention_mask=torch.ones(2, 1))


class RaggedGeneration(unittest.TestCase):
    def test_matches_individual_and_hf(self):
        for kind, tie, kv in (("qwen2", True, 2), ("llama", False, 4), ("qwen2", False, 1)):
            m, ref = make(kind, tie, kv)
            prompts = [rnd(3), rnd(7), rnd(5), rnd(1)]
            res = generate_ragged(m, prompts, 12)
            for i, p in enumerate(prompts):
                self.assertEqual(res.tokens[i], individual(m, p, 12), (kind, i))
            hf = ref.generate(torch.tensor([prompts[1]]), max_new_tokens=12, do_sample=False,
                              min_new_tokens=12, pad_token_id=0, eos_token_id=None)[0, 7:].tolist()
            self.assertEqual(res.tokens[1], hf)

    def test_per_row_max_new_and_eos(self):
        m, _ = make(); prompts = [rnd(4), rnd(6), rnd(2)]
        res = generate_ragged(m, prompts, [2, 6, 4])
        self.assertEqual(res.finish_len, [2, 6, 4])
        for i, (p, n) in enumerate(zip(prompts, [2, 6, 4])):
            self.assertEqual(res.tokens[i], individual(m, p, n))
        eos = individual(m, prompts[0], 1)[0]
        res = generate_ragged(m, prompts, 10, eos_id=eos)
        for i, p in enumerate(prompts):
            self.assertEqual(res.tokens[i], individual(m, p, 10, eos), i)
        self.assertEqual(res.tokens[0], [eos])

    def test_waste_accounting(self):
        m, _ = make()
        r = generate_ragged(m, [rnd(4), rnd(4)], [2, 5])
        self.assertEqual((r.n_steps, r.decode_slots_total, r.decode_slots_useful, r.decode_slots_wasted), (5, 8, 5, 3))
        self.assertEqual(r.prefill_pad_tokens, 0)
        r = generate_ragged(m, [rnd(2), rnd(5)], 3)
        self.assertEqual((r.padded_len, r.prefill_pad_tokens, r.decode_slots_wasted), (5, 3, 0))
        self.assertEqual(len(r.step_times), 3)
        self.assertTrue(all(b >= a for a, b in zip(r.step_times, r.step_times[1:])))

    def test_single_prompt_and_batch_of_one_token_prompts(self):
        m, _ = make()
        self.assertEqual(generate_ragged(m, [[5]], 4).tokens[0], individual(m, [5], 4))
        r = generate_ragged(m, [[5], [6], [7]], 3)
        for i, t in enumerate((5, 6, 7)): self.assertEqual(r.tokens[i], individual(m, [t], 3))

    def test_sampling_deterministic_and_in_range(self):
        m, _ = make(); prompts = [rnd(3), rnd(6)]
        kw = dict(temperature=0.8, top_k=30, top_p=0.9)
        a = generate_ragged(m, prompts, 8, generator=torch.Generator().manual_seed(3), **kw)
        b = generate_ragged(m, prompts, 8, generator=torch.Generator().manual_seed(3), **kw)
        self.assertEqual(a.tokens, b.tokens)
        self.assertTrue(all(0 <= t < V for row in a.tokens for t in row))

    def test_bf16_runs(self):
        m, _ = make(dtype=torch.bfloat16); r = generate_ragged(m, [rnd(3), rnd(6)], 5)
        self.assertEqual(r.finish_len, [5, 5])

    def test_errors(self):
        m, _ = make()
        with self.assertRaises(ValueError): generate_ragged(m, [], 3)
        with self.assertRaises(ValueError): generate_ragged(m, [[1]], 0)
        with self.assertRaises(ValueError): generate_ragged(m, [[1], [2]], [3])
        with self.assertRaises(ValueError): generate_ragged(m, [[1] * 100], 100)   # > max_seq_len 128


class Scheduler(unittest.TestCase):
    def _reqs(self, lens, n=4):
        return [Request(i, rnd(l), n) for i, l in enumerate(lens)]

    def test_select_batch_fifo_and_length_aware(self):
        rs = self._reqs([10, 2, 10, 2, 10, 2])
        p = [(r, 0.0) for r in rs]
        b = select_batch(p, 2); self.assertEqual([r.rid for r, _ in b], [0, 1]); self.assertEqual(len(p), 4)
        p = [(r, 0.0) for r in rs]
        b = select_batch(p, 2, length_aware=True)
        self.assertEqual([r.rid for r, _ in b], [0, 2]); self.assertEqual([r.rid for r, _ in p], [1, 3, 4, 5])
        self.assertEqual(select_batch([], 3), [])
        with self.assertRaises(ValueError): select_batch(p, 0)

    def test_closed_loop_c1(self):
        m, _ = make(); rs = self._reqs([3, 5, 4], 4)
        res = serve_closed_loop(m, rs, batch_size=4, concurrency=1)
        self.assertEqual([b.size for b in res.batches], [1, 1, 1])
        self.assertEqual(sorted(x.rid for x in res.requests), [0, 1, 2])
        for x in res.requests:
            self.assertEqual(x.tokens, individual(m, rs[x.rid].prompt_ids, 4))
            self.assertEqual(len(x.itl), 3)

    def test_closed_loop_batching_and_timing(self):
        m, _ = make(); rs = self._reqs([3, 9, 5, 2, 7, 4], 3)
        res = serve_closed_loop(m, rs, batch_size=2, concurrency=4)
        self.assertTrue(all(b.size <= 2 for b in res.batches))
        self.assertEqual(sum(b.size for b in res.batches), 6)
        self.assertEqual(sorted(x.rid for x in res.requests), list(range(6)))
        by = {x.rid: x for x in res.requests}
        for rid in range(4): self.assertEqual(by[rid].arrival, 0.0)
        ends = {round(b.end, 9) for b in res.batches}
        for rid in (4, 5): self.assertIn(round(by[rid].arrival, 9), ends)       # closed loop re-issue
        for x in res.requests:
            self.assertGreaterEqual(x.queue_time, 0); self.assertGreaterEqual(x.ttft, x.queue_time)
            self.assertGreaterEqual(x.e2e, x.ttft)
            self.assertEqual(x.tokens, individual(m, rs[x.rid].prompt_ids, 3))
        self.assertGreaterEqual(res.wall, max(x.e2e + x.arrival for x in res.requests) - 1e-6)

    def test_offline_single_batch(self):
        m, _ = make(); rs = self._reqs([3, 4, 5], 2)
        res = serve_closed_loop(m, rs, batch_size=8, concurrency=100)
        self.assertEqual(len(res.batches), 1); self.assertEqual(res.batches[0].size, 3)

    def test_length_aware_reduces_padding(self):
        m, _ = make(); rs = self._reqs([10, 2, 10, 2, 10, 2], 2)
        fifo = serve_closed_loop(m, rs, 2, 6)
        la = serve_closed_loop(m, rs, 2, 6, length_aware=True)
        pf = sum(b.prefill_pad_tokens for b in fifo.batches); pl = sum(b.prefill_pad_tokens for b in la.batches)
        self.assertEqual((pf, pl), (24, 8))

    def test_args(self):
        m, _ = make()
        with self.assertRaises(ValueError): serve_closed_loop(m, [], 2, 2)
        with self.assertRaises(ValueError): serve_closed_loop(m, self._reqs([3]), 0, 1)
        with self.assertRaises(ValueError): serve_closed_loop(m, self._reqs([3]), 1, 0)

    def test_fake_clock_is_used(self):
        m, _ = make(); rs = self._reqs([3, 4], 2); t = [0.0]
        def clock(): t[0] += 1.0; return t[0]
        res = serve_closed_loop(m, rs, 2, 2, clock=clock)
        self.assertEqual(res.requests[0].arrival, 0.0); self.assertGreater(res.wall, 0)


class Workload(unittest.TestCase):
    def test_synthetic(self):
        from benchmarks.workload import synthetic_workload
        a = synthetic_workload(50, 300, seed=1, max_prompt=64, max_out=32)
        b = synthetic_workload(50, 300, seed=1, max_prompt=64, max_out=32)
        c = synthetic_workload(50, 300, seed=2, max_prompt=64, max_out=32)
        self.assertEqual([(x.prompt_ids, x.output_len) for x in a], [(x.prompt_ids, x.output_len) for x in b])
        self.assertNotEqual([x.prompt_ids for x in a], [x.prompt_ids for x in c])
        for x in a:
            self.assertTrue(4 <= len(x.prompt_ids) <= 64 and 4 <= x.output_len <= 32)
            self.assertTrue(all(0 <= t < 300 for t in x.prompt_ids))
        self.assertGreater(len({len(x.prompt_ids) for x in a}), 5)     # genuinely ragged
        with self.assertRaises(ValueError): synthetic_workload(0, 10)

    def test_sharegpt(self):
        from benchmarks.workload import load_sharegpt
        class Tok:
            def encode(self, t): return [ord(c) for c in t]
        H = lambda s: {"from": "human", "value": s}; G = lambda s: {"from": "gpt", "value": s}
        data = [{"conversations": [H("a" * 10), G("b" * 20)]},
                {"conversations": [H("a" * 2), G("b" * 20)]},              # prompt too short
                {"conversations": [H("a" * 10), G("b" * 2)]},              # reply too short
                {"conversations": [H("a" * 5000), G("b" * 20)]},           # prompt too long
                {"conversations": [G("x"), H("y")]},                       # wrong roles
                {"conversations": [H("only")]},                            # single turn
                {"conversations": [H("c" * 30), G("d" * 900)]},            # reply clipped
                {"conversations": [{"from": "user", "value": "e" * 8}, {"from": "assistant", "value": "f" * 9}]}]
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s.json"); json.dump(data, open(p, "w"))
            items = load_sharegpt(p, Tok(), 3, seed=0, max_out=100)
            self.assertEqual(len(items), 3)
            self.assertTrue(all(4 <= len(i.prompt_ids) <= 1024 and 4 <= i.output_len <= 100 for i in items))
            self.assertIn(100, [i.output_len for i in items])          # 900-char reply clipped to max_out
            with self.assertRaises(ValueError): load_sharegpt(p, Tok(), 4)      # only 3 usable


class ServingBenchmark(unittest.TestCase):
    def test_sweep_and_csv(self):
        from benchmarks.bench_decode import _tiny_model
        from benchmarks.bench_serving import run_sweep
        from benchmarks.workload import synthetic_workload
        m = _tiny_model(); items = synthetic_workload(8, 512, 0, 12, 6, max_prompt=24, max_out=8)
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "s.csv")
            rows = run_sweep(m, items, [1, 4], [1, 4], out)
            self.assertEqual(len(rows), 4)
            rd = list(csv.DictReader(open(out))); self.assertEqual(len(rd), 4)
            for r in rd:
                self.assertEqual(int(r["num_requests"]), 8)
                for k in ("out_tok_s", "req_s", "wall_s", "ttft_p50_ms", "e2e_p99_ms", "itl_p99_ms"):
                    self.assertGreater(float(r[k]), 0, k)
                self.assertGreaterEqual(float(r["waste_pct"]), 0); self.assertLess(float(r["waste_pct"]), 100)
                self.assertLessEqual(float(r["mean_batch"]), int(r["batch_size"]))
            b1 = [r for r in rd if r["batch_size"] == "1"]
            self.assertTrue(all(float(r["waste_pct"]) == 0.0 for r in b1))   # batch of 1 => no padding/idle waste
            self.assertEqual(int(rd[0]["out_tokens"]), sum(i.output_len for i in items))

    def test_main_cli_tiny(self):
        from benchmarks.bench_serving import main
        with tempfile.TemporaryDirectory() as d:
            rows = main(["--tiny", "--num-requests", "6", "--batch-sizes", "2", "--concurrency", "3",
                         "--prompt-mean", "10", "--out-mean", "4", "--max-prompt", "20", "--max-out", "6",
                         "--out", os.path.join(d, "x.csv")])
            self.assertEqual(len(rows), 1)


if __name__ == "__main__":
    unittest.main()
