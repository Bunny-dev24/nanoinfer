"""M2 tests: KV cache, decode loop, sampling, memory math, benchmark smoke. Offline, CPU."""
import tempfile
import unittest

import torch

from nanoinfer.cache import KVCache, kv_cache_bytes
from nanoinfer.decoding import generate, sample
from nanoinfer.model import layers as L
from nanoinfer.model.config import ModelConfig
from nanoinfer.model.loader import load
from tests.test_parity_tiny import _mk

V = 257


def make(kind="qwen2", tie=True, kv=2, dtype=torch.float32):
    ref = _mk(kind, tie, kv)
    with tempfile.TemporaryDirectory() as d:
        ref.save_pretrained(d, safe_serialization=True)
        ours, _ = load(d, dtype=dtype, device="cpu")
    return ours, ref


class CacheCorrectness(unittest.TestCase):
    def test_prefill_with_cache_equals_no_cache(self):
        m, _ = make(); ids = torch.randint(0, V, (2, 11))
        c = KVCache(m.cfg, 2, 32, torch.float32)
        with torch.no_grad():
            self.assertTrue(torch.allclose(m(ids, cache=c), m(ids), atol=1e-5))
        self.assertEqual(c.seq_len, 11)

    def test_incremental_decode_matches_full_forward(self):
        for kind, kv in (("qwen2", 2), ("llama", 4), ("qwen2", 1)):
            m, _ = make(kind, False, kv); ids = torch.randint(0, V, (2, 14))
            c = KVCache(m.cfg, 2, 32, torch.float32)
            with torch.no_grad():
                full = m(ids)
                parts = [m(ids[:, :6], cache=c)] + [m(ids[:, t:t + 1], cache=c) for t in range(6, 14)]
            self.assertTrue(torch.allclose(torch.cat(parts, 1), full, atol=1e-5), (kind, kv))

    def test_chunked_prefill(self):
        m, _ = make(); ids = torch.randint(0, V, (1, 20))
        with torch.no_grad():
            full = m(ids)
            for sizes in ((3, 5, 12), (1, 19), (7, 7, 6)):
                c = KVCache(m.cfg, 1, 32, torch.float32); outs = []; s = 0
                for n in sizes:
                    outs.append(m(ids[:, s:s + n], cache=c)); s += n
                self.assertTrue(torch.allclose(torch.cat(outs, 1), full, atol=1e-5), sizes)

    def test_logits_to_keep(self):
        m, _ = make(); ids = torch.randint(0, V, (2, 9))
        with torch.no_grad():
            self.assertTrue(torch.allclose(m(ids, logits_to_keep=1), m(ids)[:, -1:], atol=1e-6))

    def test_enable_gqa_equals_fallback(self):
        m, _ = make(); ids = torch.randint(0, V, (2, 10))
        c1 = KVCache(m.cfg, 2, 16, torch.float32); c2 = KVCache(m.cfg, 2, 16, torch.float32)
        try:
            with torch.no_grad():
                L.USE_ENABLE_GQA = True;  a = torch.cat([m(ids[:, :7], cache=c1), m(ids[:, 7:8], cache=c1)], 1)
                L.USE_ENABLE_GQA = False; b = torch.cat([m(ids[:, :7], cache=c2), m(ids[:, 7:8], cache=c2)], 1)
        finally:
            L.USE_ENABLE_GQA = True
        self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def test_overflow_and_batch_mismatch(self):
        m, _ = make(); ids = torch.randint(0, V, (1, 8))
        c = KVCache(m.cfg, 1, 8, torch.float32)
        m(ids, cache=c)
        with self.assertRaises(ValueError): m(ids[:, :1], cache=c)
        with self.assertRaises(ValueError): m(torch.randint(0, V, (2, 3)), cache=KVCache(m.cfg, 1, 8, torch.float32))
        with self.assertRaises(ValueError): KVCache(m.cfg, 1, m.cfg.max_seq_len + 1)
        with self.assertRaises(ValueError): KVCache(m.cfg, 0, 8)

    def test_reset_reuse(self):
        m, _ = make(); a = torch.randint(0, V, (1, 8)); b = torch.randint(0, V, (1, 5))
        c = KVCache(m.cfg, 1, 16, torch.float32)
        with torch.no_grad():
            m(a, cache=c); c.reset(); self.assertEqual(c.seq_len, 0)
            self.assertTrue(torch.allclose(m(b, cache=c), m(b), atol=1e-5))


class Generation(unittest.TestCase):
    def _hf_greedy(self, ref, ids, n):
        return ref.generate(ids, max_new_tokens=n, do_sample=False, min_new_tokens=n, pad_token_id=0, eos_token_id=None)

    def test_greedy_cache_nocache_hf_identical(self):
        for kind, tie in (("qwen2", True), ("llama", False)):
            m, ref = make(kind, tie)
            for B in (1, 3):
                ids = torch.randint(0, V, (B, 6))
                a = generate(m, ids, 20, use_cache=True)
                b = generate(m, ids, 20, use_cache=False)
                h = self._hf_greedy(ref, ids, 20)
                self.assertTrue(torch.equal(a, b), (kind, B)); self.assertTrue(torch.equal(a, h), (kind, B))

    def test_eos_stops_and_pads(self):
        m, _ = make(); ids = torch.randint(0, V, (2, 5))
        first = generate(m, ids, 1)[:, -1]
        eos = int(first[0])
        out = generate(m, ids, 10, eos_id=eos)
        self.assertEqual(int(out[0, 5]), eos)
        if int(first[1]) != eos:   # row 1 continues; row 0 must be padded with eos afterwards
            self.assertTrue((out[0, 5:] == eos).all())
        out1 = generate(m, ids[:1], 10, eos_id=eos)
        self.assertEqual(out1.shape[1], 6)   # stopped right after first token

    def test_sampling_seeded_and_cache_equivalent(self):
        m, _ = make(); ids = torch.randint(0, V, (2, 5))
        kw = dict(temperature=0.9, top_k=20, top_p=0.9)
        a = generate(m, ids, 12, generator=torch.Generator().manual_seed(1), **kw)
        b = generate(m, ids, 12, generator=torch.Generator().manual_seed(1), **kw)
        c = generate(m, ids, 12, generator=torch.Generator().manual_seed(1), use_cache=False, **kw)
        self.assertTrue(torch.equal(a, b)); self.assertTrue(torch.equal(a, c))

    def test_stats(self):
        m, _ = make(); ids = torch.randint(0, V, (1, 5))
        out, st = generate(m, ids, 7, return_stats=True)
        self.assertEqual(st.new_tokens, 7); self.assertEqual(len(st.itl), 6)
        self.assertGreater(st.ttft, 0); self.assertGreaterEqual(st.total, st.ttft)

    def test_bad_args(self):
        m, _ = make()
        with self.assertRaises(ValueError): generate(m, torch.zeros(1, 0, dtype=torch.long), 3)
        with self.assertRaises(ValueError): generate(m, torch.zeros(1, 3, dtype=torch.long), 0)
        with self.assertRaises(ValueError): generate(m, torch.zeros(3, dtype=torch.long), 2)

    def test_bf16_generation_runs(self):
        m, _ = make(dtype=torch.bfloat16); ids = torch.randint(0, V, (2, 5))
        a = generate(m, ids, 8); b = generate(m, ids, 8, use_cache=False)
        self.assertEqual(a.shape, (2, 13)); self.assertEqual(b.shape, (2, 13))
        self.assertTrue((a >= 0).all() and (a < V).all())


class Sampling(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0); self.lg = torch.randn(4, 50)

    def test_greedy_variants(self):
        g = self.lg.argmax(-1)
        self.assertTrue(torch.equal(sample(self.lg), g))
        self.assertTrue(torch.equal(sample(self.lg, 1.0, top_k=1), g))
        self.assertTrue(torch.equal(sample(self.lg, 1.0, top_p=1e-6), g))
        self.assertTrue(torch.equal(sample(self.lg, 1e-4), g))

    def test_top_k_support(self):
        gen = torch.Generator().manual_seed(0); allowed = self.lg.topk(5, -1).indices
        for _ in range(300):
            s = sample(self.lg, 1.5, top_k=5, generator=gen)
            for r in range(4): self.assertIn(int(s[r]), allowed[r].tolist())

    def test_top_p_support(self):
        gen = torch.Generator().manual_seed(0)
        p = torch.softmax(self.lg, -1); sp, idx = p.sort(-1, descending=True)
        keep = (sp.cumsum(-1) - sp) <= 0.5
        for _ in range(300):
            s = sample(self.lg, 1.0, top_p=0.5, generator=gen)
            for r in range(4): self.assertIn(int(s[r]), idx[r][keep[r]].tolist())

    def test_distribution_matches_softmax(self):
        lg = torch.tensor([[2.0, 1.0, 0.0, -1.0]]).repeat(20000, 1)
        s = sample(lg, 1.0, generator=torch.Generator().manual_seed(0))
        emp = torch.bincount(s, minlength=4).float() / 20000
        self.assertTrue(torch.allclose(emp, torch.softmax(lg[0], -1), atol=0.015))

    def test_bad_args(self):
        for kw in (dict(temperature=-1), dict(temperature=1, top_k=-1), dict(temperature=1, top_p=0.0),
                   dict(temperature=1, top_p=1.5)):
            with self.assertRaises(ValueError): sample(self.lg, **kw)


class MemoryMath(unittest.TestCase):
    def test_qwen15b_32k(self):
        cfg = ModelConfig(vocab_size=151936, hidden_size=1536, intermediate_size=8960, num_layers=28,
                          num_heads=12, num_kv_heads=2, rope_theta=1e6, rms_eps=1e-6, tie_embeddings=True,
                          attn_bias=True)
        # 2(K,V) * 28 layers * 2 kv_heads * 128 hd * 32768 tokens * 2 bytes (bf16)
        self.assertEqual(kv_cache_bytes(cfg, 1, 32768, torch.bfloat16), 939_524_096)
        self.assertEqual(kv_cache_bytes(cfg, 4, 1000, torch.float32), 2 * 28 * 4 * 2 * 1000 * 128 * 4)

    def test_matches_allocation(self):
        m, _ = make(); c = KVCache(m.cfg, 3, 21, torch.float32)
        self.assertEqual(c.nbytes, kv_cache_bytes(m.cfg, 3, 21, torch.float32))


class BenchSmoke(unittest.TestCase):
    def test_bench_runs_and_writes_csv(self):
        import csv, os
        from benchmarks.bench_decode import run, _tiny_model
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "b.csv")
            rows = run(_tiny_model(), [16], 8, [1, 2], out, warmup=0)
            self.assertEqual(len(rows), 4)
            rd = list(csv.DictReader(open(out)))
            self.assertEqual(len(rd), 4)
            for r in rd:
                self.assertGreater(float(r["decode_tok_s"]), 0); self.assertGreater(float(r["ttft_ms"]), 0)


if __name__ == "__main__":
    unittest.main()
