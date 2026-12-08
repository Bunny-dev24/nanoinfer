"""Offline parity tests: tiny random-weight HF models (no download, no GPU needed)."""
import tempfile
import unittest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, LlamaConfig, LlamaForCausalLM

from nanoinfer.model.loader import load
from nanoinfer.model.config import ModelConfig


def _mk(kind, tie, kv_heads=2, seed=0):
    torch.manual_seed(seed)
    common = dict(vocab_size=257, hidden_size=64, intermediate_size=172, num_hidden_layers=3,
                  num_attention_heads=4, num_key_value_heads=kv_heads, max_position_embeddings=128,
                  rms_norm_eps=1e-6, tie_word_embeddings=tie)
    if kind == "qwen2":
        cfg = Qwen2Config(rope_theta=1e6, **common)
        m = Qwen2ForCausalLM(cfg)
        # random-init biases are zero in HF -> randomise so bias loading is really tested
        for n, p in m.named_parameters():
            if n.endswith("bias"):
                torch.nn.init.normal_(p, std=0.5)
    else:
        cfg = LlamaConfig(rope_theta=10000.0, **common)
        m = LlamaForCausalLM(cfg)
    return m.float().eval()


class ParityTiny(unittest.TestCase):
    def _check(self, kind, tie, kv_heads=2, T=17, B=2):
        ref = _mk(kind, tie, kv_heads)
        with tempfile.TemporaryDirectory() as d:
            ref.save_pretrained(d, safe_serialization=True)
            ours, cfg = load(d, dtype=torch.float32, device="cpu")
        self.assertEqual(cfg.tie_embeddings, tie)
        self.assertEqual(cfg.attn_bias, kind == "qwen2")
        ids = torch.randint(0, 257, (B, T))
        with torch.no_grad():
            a, b = ours(ids), ref(ids).logits
        diff = (a - b).abs().max().item()
        self.assertLess(diff, 1e-4, f"max abs diff {diff}")
        self.assertTrue(torch.equal(a.argmax(-1), b.argmax(-1)))
        return ours, ref

    def test_qwen2_tied(self): self._check("qwen2", True)
    def test_qwen2_untied(self): self._check("qwen2", False)
    def test_llama_tied(self): self._check("llama", True)
    def test_llama_untied(self): self._check("llama", False)
    def test_mha(self): self._check("llama", False, kv_heads=4)       # kv == heads
    def test_mqa(self): self._check("qwen2", False, kv_heads=1)       # single kv head
    def test_seq_len_1(self): self._check("qwen2", True, T=1, B=1)

    def test_qwen_bias_is_loaded(self):
        ours, _ = self._check("qwen2", True)
        self.assertGreater(ours.layers[0].self_attn.q_proj.bias.abs().max().item(), 0.0)

    def test_causality(self):
        ours, _ = self._check("llama", False)
        ids = torch.randint(0, 257, (1, 12))
        ids2 = ids.clone(); ids2[0, -1] = (ids2[0, -1] + 1) % 257
        with torch.no_grad():
            a, b = ours(ids), ours(ids2)
        self.assertTrue(torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6))

    def test_greedy_generate_matches_hf(self):
        ours, ref = self._check("qwen2", True)
        ids = torch.randint(0, 257, (1, 5))
        out = ours.generate_greedy(ids, max_new_tokens=10)
        hf = ref.generate(ids, max_new_tokens=10, do_sample=False, min_new_tokens=10,
                          pad_token_id=0, eos_token_id=None)
        self.assertTrue(torch.equal(out, hf))

    def test_bf16_runs_and_close(self):
        ref = _mk("llama", False)
        with tempfile.TemporaryDirectory() as d:
            ref.save_pretrained(d, safe_serialization=True)
            ours, _ = load(d, dtype=torch.bfloat16, device="cpu")
        ids = torch.randint(0, 257, (1, 9))
        with torch.no_grad():
            a, b = ours(ids).float(), ref(ids).logits
        self.assertTrue(torch.isfinite(a).all())
        self.assertLess((a - b).abs().max().item(), 0.5)

    def test_unsupported_model_type(self):
        import json, os
        with tempfile.TemporaryDirectory() as d:
            json.dump({"model_type": "gpt2"}, open(os.path.join(d, "config.json"), "w"))
            with self.assertRaises(ValueError):
                ModelConfig.from_hf(d)

    def test_missing_weights(self):
        import json, os
        with tempfile.TemporaryDirectory() as d:
            json.dump({"model_type": "llama"}, open(os.path.join(d, "config.json"), "w"))
            with self.assertRaises(Exception):
                load(d, dtype=torch.float32, device="cpu")


if __name__ == "__main__":
    unittest.main()
