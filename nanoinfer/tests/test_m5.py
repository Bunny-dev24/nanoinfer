"""M5 tests: speculative decoding (draft model + n-gram). Offline, CPU, tiny random models.

Note: tiny TIED random models are degenerate (they emit one token forever), which would make acceptance trivially
100%. All test models are untied with widened weights so greedy outputs are diverse (asserted in setUpModule)."""
import copy
import math
import os
import tempfile
import unittest

import torch

from nanoinfer.cache import KVCache
from nanoinfer.decoding import (DraftModel, NgramDrafter, SpecStats, expected_tokens_per_step, filtered_probs,
                                generate, sample, speculative_generate, speculative_verify)
from nanoinfer.decoding import speculative as spec_mod
from nanoinfer.model.config import ModelConfig
from nanoinfer.model.llama import CausalLM

torch.set_num_threads(4)
V = 257


def mk(seed, h=64, L=3, kv=2, scale=0.15):
    torch.manual_seed(seed)
    cfg = ModelConfig(vocab_size=V, hidden_size=h, intermediate_size=172, num_layers=L, num_heads=4,
                      num_kv_heads=kv, rope_theta=10000.0, rms_eps=1e-6, tie_embeddings=False,
                      attn_bias=True, max_seq_len=128)
    m = CausalLM(cfg).float().eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() >= 2:
                p.normal_(0, scale)
    return m


def noisy(m, noise=0.005, seed=7):
    d = copy.deepcopy(m)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in d.parameters():
            p.add_(torch.randn(p.shape, generator=g) * noise)
    return d.eval()


def tv(a, b):
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b))


class Oracle:
    """Proposes the TRUE greedy continuation (acceptance must be 100%)."""
    def __init__(self, truth, extra=0):
        self.truth, self.extra = truth, extra
    def reset(self, max_len=None): pass
    def propose(self, ctx, k, temperature=0.0, top_k=0, top_p=1.0, generator=None):
        n = len(ctx)
        return self.truth[n:n + k + self.extra], None


class Adversary:
    """Always proposes a token that is NOT the target's greedy token (acceptance must be 0%)."""
    def __init__(self, truth):
        self.truth = truth
    def reset(self, max_len=None): pass
    def propose(self, ctx, k, temperature=0.0, top_k=0, top_p=1.0, generator=None):
        n = len(ctx)
        return [(t + 1) % V for t in self.truth[n:n + k]], None


TARGET = DRAFT_NOISY = DRAFT_RAND = None


def setUpModule():
    global TARGET, DRAFT_NOISY, DRAFT_RAND
    TARGET = mk(0)
    DRAFT_NOISY = noisy(TARGET)
    DRAFT_RAND = mk(1, h=32, L=2)
    ids = torch.randint(0, V, (1, 9), generator=torch.Generator().manual_seed(3))
    out = generate(TARGET, ids, 24)[0, 9:].tolist()
    assert len(set(out)) > 8, f"degenerate test model: {out}"
    # the noisy draft must be a useful-but-imperfect drafter, otherwise the tests would be weak
    _, st = speculative_generate(TARGET, DraftModel(DRAFT_NOISY), ids, 40, 4, return_stats=True)
    assert 0.15 < st.acceptance_rate < 0.98, st.acceptance_rate


def prompt(T, seed=0):
    return torch.randint(0, V, (1, T), generator=torch.Generator().manual_seed(seed + T))


class CacheAndSampling(unittest.TestCase):
    def test_crop(self):
        c = KVCache(TARGET.cfg, 1, 32, torch.float32)
        TARGET(prompt(10), cache=c)
        c.crop(10); self.assertEqual(c.seq_len, 10)
        c.crop(4); self.assertEqual(c.seq_len, 4)
        for bad in (-1, 5):
            with self.assertRaises(ValueError):
                c.crop(bad)
        c.crop(0); self.assertEqual(c.seq_len, 0)

    def test_crop_then_redecode_equals_full_forward(self):
        ids = prompt(14)
        c = KVCache(TARGET.cfg, 1, 32, torch.float32)
        with torch.no_grad():
            full = TARGET(ids)
            TARGET(ids[:, :9], cache=c)
            TARGET(torch.randint(0, V, (1, 4)), cache=c)      # garbage that we then roll back
            c.crop(9)
            rest = TARGET(ids[:, 9:], cache=c)
        self.assertTrue(torch.allclose(rest, full[:, 9:], atol=1e-5))

    def test_filtered_probs(self):
        lg = torch.randn(3, 50, generator=torch.Generator().manual_seed(0))
        p0 = filtered_probs(lg, 0.0)
        self.assertTrue(torch.equal(p0.argmax(-1), lg.argmax(-1)))
        self.assertTrue(torch.all(p0.sum(-1) == 1))
        p = filtered_probs(lg, 0.8, top_k=5)
        self.assertTrue(torch.allclose(p.sum(-1), torch.ones(3)))
        self.assertTrue(torch.all((p > 0).sum(-1) == 5))
        p = filtered_probs(lg, 1.0, top_p=0.5)
        self.assertTrue(torch.allclose(p.sum(-1), torch.ones(3)))
        sp = torch.softmax(lg, -1).sort(-1, descending=True).values
        for r in range(3):
            n = int((p[r] > 0).sum())
            self.assertGreaterEqual(sp[r, :n].sum().item(), 0.5 - 1e-6)
            self.assertLess(sp[r, :n - 1].sum().item(), 0.5 + 1e-6)
        self.assertEqual(filtered_probs(torch.randn(2, 4, 50), 1.0, top_k=3).shape, (2, 4, 50))
        for kw in (dict(temperature=-1), dict(top_k=-1), dict(top_p=0.0), dict(top_p=1.5)):
            with self.assertRaises(ValueError):
                filtered_probs(lg, **{"temperature": 1.0, **kw})

    def test_sample_is_multinomial_of_filtered_probs(self):
        lg = torch.randn(4, 60, generator=torch.Generator().manual_seed(1))
        for kw in (dict(temperature=1.0), dict(temperature=0.7, top_k=8), dict(temperature=1.3, top_p=0.9),
                   dict(temperature=0.9, top_k=20, top_p=0.8)):
            a = sample(lg, generator=torch.Generator().manual_seed(5), **kw)
            b = torch.multinomial(filtered_probs(lg, **kw), 1, generator=torch.Generator().manual_seed(5)).squeeze(-1)
            self.assertTrue(torch.equal(a, b), kw)


class VerifyUnit(unittest.TestCase):
    def test_greedy_rules(self):
        lg = torch.full((4, 10), -5.0)
        for i, t in enumerate((3, 4, 5, 6)):
            lg[i, t] = 5.0
        self.assertEqual(speculative_verify([3, 4, 5], None, lg), (3, 6))       # all accepted -> bonus
        self.assertEqual(speculative_verify([3, 4, 9], None, lg), (2, 5))       # reject at 2 -> correction
        self.assertEqual(speculative_verify([9, 4, 5], None, lg), (0, 3))
        self.assertEqual(speculative_verify([], None, lg[:1]), (0, 3))          # no draft -> plain step

    def test_shape_errors(self):
        lg = torch.randn(3, 10)
        with self.assertRaises(ValueError):
            speculative_verify([1, 2, 3], None, lg)
        with self.assertRaises(ValueError):
            speculative_verify([1, 2], torch.ones(1, 10) / 10, lg, temperature=1.0)
        with self.assertRaises(ValueError):
            speculative_verify([1, 2], None, lg, temperature=-1.0)

    def test_token_outside_support_is_rejected_and_extra_in_support(self):
        lg = torch.tensor([[5.0, 4.0, -9.0, -9.0, -9.0]] * 2)
        g = torch.Generator().manual_seed(0)
        for _ in range(200):
            a, t = speculative_verify([4], None, lg, temperature=1.0, top_k=2, generator=g)
            self.assertEqual(a, 0); self.assertIn(t, (0, 1))

    def _emitted_first_token(self, P_logits, q_probs, draft_fn, n, seed=0, verify=speculative_verify, kk=1, **kw):
        g = torch.Generator().manual_seed(seed)
        cnt = {}
        for _ in range(n):
            d = draft_fn(g)
            a, t = verify(d, q_probs, P_logits, 1.0, 0, 1.0, g)
            tok = d[0] if a >= 1 else t        # first emitted token
            cnt[tok] = cnt.get(tok, 0) + 1 / n
        return cnt

    def test_distribution_matches_target_with_draft_probs(self):
        Vs = 6
        plog = torch.log(torch.tensor([[0.40, 0.25, 0.15, 0.10, 0.07, 0.03]] * 2))
        q = torch.tensor([[0.05, 0.10, 0.50, 0.05, 0.10, 0.20]])
        p = torch.softmax(plog[0], -1)
        draw = lambda g: [int(torch.multinomial(q[0], 1, generator=g))]
        emp = self._emitted_first_token(plog, q, draw, 12000)
        self.assertLess(tv(emp, {i: p[i].item() for i in range(Vs)}), 0.03)
        # power check: a naive "always accept" verifier follows q, not p -> the same test must flag it
        def naive(d, q_, lg, *a):
            return len(d), 0
        emp_bad = self._emitted_first_token(plog, q, draw, 4000, verify=naive)
        self.assertGreater(tv(emp_bad, {i: p[i].item() for i in range(Vs)}), 0.15)

    def test_distribution_matches_target_with_deterministic_draft(self):
        plog = torch.log(torch.tensor([[0.40, 0.25, 0.15, 0.10, 0.07, 0.03]] * 2))
        p = torch.softmax(plog[0], -1)
        emp = self._emitted_first_token(plog, None, lambda g: [2], 12000, seed=1)
        self.assertLess(tv(emp, {i: p[i].item() for i in range(6)}), 0.03)

    def test_expected_tokens_per_step_formula(self):
        self.assertEqual(expected_tokens_per_step(1.0, 4), 5.0)
        self.assertEqual(expected_tokens_per_step(0.0, 4), 1.0)
        self.assertAlmostEqual(expected_tokens_per_step(0.5, 3), 1 + .5 + .25 + .125)
        with self.assertRaises(ValueError):
            expected_tokens_per_step(1.2, 3)
        with self.assertRaises(ValueError):
            expected_tokens_per_step(0.5, -1)
        # Monte-Carlo: alpha = sum(min(p,q)); every position has the same (p,q)
        kk, N = 4, 12000
        p = torch.tensor([0.40, 0.25, 0.15, 0.10, 0.07, 0.03]); q = torch.tensor([0.20, 0.20, 0.20, 0.20, 0.10, 0.10])
        alpha = torch.minimum(p, q).sum().item()
        plog = torch.log(p).expand(kk + 1, 6).contiguous(); qq = q.expand(kk, 6).contiguous()
        g = torch.Generator().manual_seed(2)
        tot = 0
        for _ in range(N):
            d = torch.multinomial(qq, 1, generator=g).squeeze(-1).tolist()
            a, _t = speculative_verify(d, qq, plog, 1.0, 0, 1.0, g)
            tot += a + 1
        self.assertAlmostEqual(tot / N, expected_tokens_per_step(alpha, kk), delta=0.05)


class Drafters(unittest.TestCase):
    def test_ngram_basic(self):
        d = NgramDrafter()
        self.assertEqual(d.propose([1, 2, 3, 4, 1, 2, 3], 3)[0], [4, 1, 2])
        self.assertEqual(d.propose([1, 2, 3, 4, 1, 2, 3], 10)[0], [4, 1, 2, 3])
        self.assertEqual(d.propose([1, 2, 9, 1, 2, 8, 1, 2], 1)[0], [8])      # most recent match wins
        self.assertEqual(d.propose([1, 2, 3, 4], 3)[0], [])                  # no match
        self.assertEqual(d.propose([7], 3)[0], [])
        self.assertEqual(d.propose([1, 2, 1, 2], 0)[0], [])
        self.assertIsNone(d.propose([1, 2, 1, 2], 2)[1])
        self.assertEqual(NgramDrafter(max_ngram=1).propose([5, 6, 7, 5], 2)[0], [6, 7])
        with self.assertRaises(ValueError):
            NgramDrafter(max_ngram=1, min_ngram=2)
        with self.assertRaises(ValueError):
            NgramDrafter(min_ngram=0)

    def test_draft_model_rollback_equals_fresh(self):
        dm = DraftModel(DRAFT_NOISY); dm.reset(64)
        ctx = prompt(8, 5).squeeze(0).tolist()
        p1, q1 = dm.propose(ctx, 4)
        self.assertIsNone(q1)
        ref = generate(DRAFT_NOISY, torch.tensor([ctx]), 4)[0, 8:].tolist()
        self.assertEqual(p1, ref)
        ctx2 = ctx + p1[:2] + [(p1[2] + 1) % V]             # drafts 0,1 accepted, 2 rejected
        ctx3 = ctx2 + [11, 12, 13]                          # next round accepted more
        ctx4 = ctx[:5] + [9]                                # shorter context entirely
        for c in (ctx2, ctx3, ctx4, ctx2):
            got, _ = dm.propose(c, 3)
            fresh = DraftModel(DRAFT_NOISY); fresh.reset(64)
            self.assertEqual(got, fresh.propose(c, 3)[0], len(c))

    def test_draft_model_sampling_returns_probs(self):
        dm = DraftModel(DRAFT_NOISY); dm.reset(64)
        ctx = prompt(6, 2).squeeze(0).tolist()
        toks, q = dm.propose(ctx, 3, 1.0, 5, 1.0, torch.Generator().manual_seed(0))
        self.assertEqual(q.shape, (3, V))
        self.assertTrue(torch.allclose(q.sum(-1), torch.ones(3)))
        for i, t in enumerate(toks):
            self.assertGreater(q[i, t].item(), 0.0)
            self.assertEqual(int((q[i] > 0).sum()), 5)

    def test_draft_model_errors(self):
        dm = DraftModel(DRAFT_NOISY)
        with self.assertRaises(RuntimeError):
            dm.propose([1, 2], 2)
        dm.reset(8)
        self.assertEqual(dm.propose([1, 2], 0), ([], None))


class GreedyExactness(unittest.TestCase):
    def test_matrix_equals_plain_greedy(self):
        N = 23
        for T in (1, 5, 17):
            ids = prompt(T)
            ref = generate(TARGET, ids, N)
            truth = ref[0].tolist()
            drafters = {"noisy": DraftModel(DRAFT_NOISY), "random": DraftModel(DRAFT_RAND),
                        "self": DraftModel(TARGET), "ngram": NgramDrafter(), "oracle": Oracle(truth),
                        "oracle_overlong": Oracle(truth, extra=5), "adversary": Adversary(truth)}
            for k in (1, 2, 4, 7):
                for name, dr in drafters.items():
                    out = speculative_generate(TARGET, dr, ids, N, k)
                    self.assertTrue(torch.equal(out, ref), (T, k, name))

    def test_other_architecture_kv1(self):
        t = mk(11, kv=1); d = noisy(t, 0.005, 3)
        ids = prompt(7, 9)
        self.assertTrue(torch.equal(speculative_generate(t, DraftModel(d), ids, 20, 5), generate(t, ids, 20)))

    def test_oracle_and_adversary_stats(self):
        N, ids = 23, prompt(6)
        truth = generate(TARGET, ids, N)[0].tolist()
        for k in (1, 3, 4, 8):
            _, st = speculative_generate(TARGET, Oracle(truth), ids, N, k, return_stats=True)
            self.assertEqual(st.acceptance_rate, 1.0)
            self.assertEqual(st.steps, math.ceil((N - 1) / (k + 1)))
            _, st = speculative_generate(TARGET, Adversary(truth), ids, N, k, return_stats=True)
            self.assertEqual(st.accepted, 0)
            self.assertEqual(st.steps, N - 1)
            self.assertEqual(st.tokens_per_step, 1.0)

    def test_stats_consistency(self):
        N, k = 31, 4
        out, st = speculative_generate(TARGET, DraftModel(DRAFT_NOISY), prompt(8), N, k, return_stats=True)
        self.assertIsInstance(st, SpecStats)
        self.assertEqual(st.new_tokens, N)
        self.assertEqual(out.shape[1], 8 + N)
        self.assertEqual(len(st.accept_hist), st.steps)
        self.assertEqual(len(st.step_times), st.steps)
        self.assertEqual(sum(st.accept_hist), st.accepted)
        self.assertTrue(all(0 <= a <= k for a in st.accept_hist))
        self.assertLessEqual(st.accepted, st.proposed)
        self.assertEqual(st.accepted + st.steps, N - 1)         # every step emits accepted + 1 extra
        self.assertEqual(st.target_forwards, st.steps + 1)
        self.assertGreater(st.ttft, 0); self.assertGreaterEqual(st.total, st.ttft)
        self.assertTrue(0.0 <= st.acceptance_rate <= 1.0)
        self.assertGreater(st.tokens_per_step, 1.0)             # noisy draft must actually help

    def test_eos(self):
        N, ids = 30, prompt(6)
        truth = generate(TARGET, ids, N)[0].tolist()
        for pos in (0, 1, 5, 11):                               # eos = the token generated at this offset
            eos = truth[6 + pos]
            if eos in truth[6:6 + pos]:
                continue
            ref = generate(TARGET, ids, N, eos_id=eos)
            self.assertEqual(ref.shape[1], 6 + pos + 1)
            for k in (1, 4, 9):
                for dr in (Oracle(truth), DraftModel(DRAFT_NOISY), Adversary(truth), NgramDrafter()):
                    out = speculative_generate(TARGET, dr, ids, N, k, eos_id=eos)
                    self.assertTrue(torch.equal(out, ref), (pos, k, type(dr).__name__))

    def test_max_new_tokens_exact(self):
        ids = prompt(5)
        truth = generate(TARGET, ids, 12)[0].tolist()
        for n in (1, 2, 3, 4, 7, 12):
            for k in (1, 4, 20):
                out, st = speculative_generate(TARGET, Oracle(truth), ids, n, k, return_stats=True)
                self.assertEqual(out.shape[1], 5 + n, (n, k))
                self.assertEqual(out[0].tolist(), truth[:5 + n])
                self.assertEqual(st.new_tokens, n)
        _, st = speculative_generate(TARGET, Oracle(truth), ids, 1, 4, return_stats=True)
        self.assertEqual(st.steps, 0)

    def test_dtype_device_preserved_and_prompt_untouched(self):
        ids = prompt(6)
        keep = ids.clone()
        out = speculative_generate(TARGET, NgramDrafter(), ids, 5, 3)
        self.assertEqual(out.dtype, ids.dtype)
        self.assertTrue(torch.equal(ids, keep)); self.assertTrue(torch.equal(out[:, :6], ids))

    def test_bf16_runs(self):
        t = copy.deepcopy(TARGET).bfloat16(); d = copy.deepcopy(DRAFT_NOISY).bfloat16()
        out = speculative_generate(t, DraftModel(d), prompt(6), 12, 3)
        self.assertEqual(out.shape, (1, 18)); self.assertTrue(((out >= 0) & (out < V)).all())

    def test_argument_validation(self):
        ids = prompt(4); dr = NgramDrafter()
        for bad in (torch.zeros(2, 4, dtype=torch.long), torch.zeros(4, dtype=torch.long),
                    torch.zeros(1, 0, dtype=torch.long)):
            with self.assertRaises(ValueError):
                speculative_generate(TARGET, dr, bad, 4, 2)
        with self.assertRaises(ValueError):
            speculative_generate(TARGET, dr, ids, 0, 2)
        with self.assertRaises(ValueError):
            speculative_generate(TARGET, dr, ids, 4, 0)
        with self.assertRaises(ValueError):
            speculative_generate(TARGET, dr, ids, 4, 2, top_p=0.0)
        other = mk(5, h=32, L=2); other.cfg.vocab_size = V + 1
        with self.assertRaises(ValueError):
            speculative_generate(TARGET, DraftModel(other), ids, 4, 2)
        with self.assertRaises(ValueError):                    # prompt + new tokens exceed max_seq_len
            speculative_generate(TARGET, dr, prompt(100), 40, 2)


class SamplingBehaviour(unittest.TestCase):
    def test_reproducible_and_seed_sensitive(self):
        ids = prompt(6)
        kw = dict(temperature=1.0, top_k=20)
        run = lambda s: speculative_generate(TARGET, DraftModel(DRAFT_NOISY), ids, 24, 4,
                                             generator=torch.Generator().manual_seed(s), **kw)
        self.assertTrue(torch.equal(run(1), run(1)))
        self.assertFalse(torch.equal(run(1), run(2)))

    def test_low_temperature_collapses_to_greedy(self):
        ids = prompt(6)
        out = speculative_generate(TARGET, DraftModel(DRAFT_NOISY), ids, 16, 4, temperature=1e-4,
                                   generator=torch.Generator().manual_seed(0))
        self.assertTrue(torch.equal(out, generate(TARGET, ids, 16)))

    def test_eos_and_budget_in_sampling_mode(self):
        ids = prompt(6)
        out, st = speculative_generate(TARGET, DraftModel(DRAFT_NOISY), ids, 17, 5, temperature=0.8, top_p=0.9,
                                       generator=torch.Generator().manual_seed(3), return_stats=True)
        self.assertEqual(out.shape[1], 6 + 17)
        eos = out[0, 6 + 4].item()
        out2 = speculative_generate(TARGET, DraftModel(DRAFT_NOISY), ids, 17, 5, temperature=0.8, top_p=0.9,
                                    generator=torch.Generator().manual_seed(3), eos_id=eos)
        self.assertEqual(out2[0, -1].item(), eos)
        self.assertLessEqual(out2.shape[1], out.shape[1])
        self.assertEqual(out2[0].tolist(), out[0, :out2.shape[1]].tolist())   # same stream, cut at first eos

    def test_joint_distribution_matches_target_end_to_end(self):
        """3-token joint distribution (top_k=2 -> 8 outcomes) of speculative sampling vs the exact target law."""
        ids = prompt(6, 40)
        kw = dict(temperature=1.0, top_k=2)

        def dist(prefix):
            with torch.no_grad():
                lg = TARGET(torch.tensor([prefix]))[:, -1]
            return filtered_probs(lg, **kw)[0]
        exact = {}
        base = ids[0].tolist()
        p1 = dist(base)
        for t1 in p1.nonzero().flatten().tolist():
            p2 = dist(base + [t1])
            for t2 in p2.nonzero().flatten().tolist():
                p3 = dist(base + [t1, t2])
                for t3 in p3.nonzero().flatten().tolist():
                    exact[(t1, t2, t3)] = (p1[t1] * p2[t2] * p3[t3]).item()
        self.assertAlmostEqual(sum(exact.values()), 1.0, places=5)
        g = torch.Generator().manual_seed(123)
        dm = DraftModel(DRAFT_NOISY)
        N = 2000
        emp, acc, prop = {}, 0, 0
        for _ in range(N):
            out, st = speculative_generate(TARGET, dm, ids, 3, 3, generator=g, return_stats=True, **kw)
            key = tuple(out[0, 6:].tolist())
            emp[key] = emp.get(key, 0.0) + 1 / N
            acc += st.accepted; prop += st.proposed
        self.assertTrue(set(emp) <= set(exact), set(emp) - set(exact))
        self.assertLess(tv(emp, exact), 0.07)
        self.assertTrue(0 < acc < prop)                      # both accept and reject paths were exercised


class BenchSmoke(unittest.TestCase):
    def test_tiny_cli(self):
        import csv
        from benchmarks.bench_spec import FIELDS, main
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "r.csv")
            rows = main(["--tiny", "--k", "2,3", "--prompt-len", "8", "--new-tokens", "12", "--num-prompts", "2",
                         "--out", out])
            self.assertEqual(len(rows), 4)                    # 2 drafters x 2 ks
            got = list(csv.DictReader(open(out)))
            self.assertEqual(len(got), 4)
            self.assertEqual(list(got[0].keys()), FIELDS)
            for r in rows:
                self.assertTrue(r["exact"])                   # greedy speculation == greedy baseline
                self.assertTrue(0.0 <= r["acceptance_rate"] <= 1.0)
                self.assertGreater(r["spec_tok_s"], 0)
            rows = main(["--tiny", "--k", "2", "--prompt-len", "8", "--new-tokens", "12", "--num-prompts", "1",
                         "--temperature", "0.8", "--out", out])
            self.assertTrue(all(r["exact"] is None for r in rows))


if __name__ == "__main__":
    unittest.main()
