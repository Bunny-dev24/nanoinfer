"""Real-checkpoint parity (needs download + ideally GPU).
Run:  NANOINFER_MODEL=./Qwen/Qwen2.5-1.5B python -m unittest tests.test_parity_real -v
Skipped automatically when NANOINFER_MODEL is not set.
"""
import os
import unittest
import torch

PATH = os.environ.get("NANOINFER_MODEL")


@unittest.skipUnless(PATH, "set NANOINFER_MODEL to a local HF checkpoint dir")
class ParityReal(unittest.TestCase):
    @torch.no_grad()
    def test_real(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from nanoinfer.model.loader import load
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(PATH)
        ids = tok("The capital of India is", return_tensors="pt").input_ids.to(dev)
        ours, _ = load(PATH, dtype=torch.float32, device=dev)
        ref = AutoModelForCausalLM.from_pretrained(PATH, torch_dtype=torch.float32).to(dev).eval()
        a, b = ours(ids), ref(ids).logits
        diff = (a - b).abs().max().item()
        print("max abs diff:", diff, "| next token:", repr(tok.decode(a[0, -1].argmax())))
        self.assertLess(diff, 1e-3)
        self.assertEqual(a[0, -1].argmax().item(), b[0, -1].argmax().item())


if __name__ == "__main__":
    unittest.main()
