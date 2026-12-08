"""Speculative decoding benchmark: plain KV-cache decode vs draft-model / n-gram speculation (batch 1).

  python -m benchmarks.bench_spec --model ./Qwen/Qwen2.5-7B --draft ./Qwen/Qwen2.5-0.5B --ngram \
      --k 2,4,6 --prompt-len 256 --new-tokens 256 --num-prompts 8
  python -m benchmarks.bench_spec --model ... --draft ... --prompt-file prompts.txt --tokenizer ./Qwen/Qwen2.5-7B
  python -m benchmarks.bench_spec --tiny        # CPU smoke run; numbers are NOT meaningful for speed

Draft and target must share a tokenizer/vocabulary. Random-token prompts (the default) give unrealistically low
acceptance on real models; use --prompt-file with real text for numbers you can quote.
For temperature == 0 the script also checks that the speculative output is token-identical to plain greedy.
Writes benchmarks/results/bench_spec.csv.
"""
import argparse
import copy
import csv
import os
import time

import torch

from nanoinfer.decoding.generate import generate, _sync
from nanoinfer.decoding.speculative import (DraftModel, NgramDrafter, expected_tokens_per_step,
                                            speculative_generate)

FIELDS = ["drafter", "k", "temperature", "prompt_len", "new_tokens", "num_prompts", "base_tok_s", "spec_tok_s",
          "speedup", "acceptance_rate", "tokens_per_step", "model_tokens_per_step", "exact"]


def make_prompts(vocab, n, length, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, vocab, (1, length), generator=g) for _ in range(n)]


def _gen(seed, dev):
    return torch.Generator(device=dev).manual_seed(seed)


def time_baseline(model, prompts, new_tokens, temperature, seed=0):
    dev = next(model.parameters()).device
    outs, total = [], 0.0
    generate(model, prompts[0].to(dev), min(4, new_tokens))                       # warmup
    for i, p in enumerate(prompts):
        p = p.to(dev)
        _sync(dev); t = time.perf_counter()
        o = generate(model, p, new_tokens, temperature=temperature, generator=_gen(seed + i, dev))
        _sync(dev); total += time.perf_counter() - t
        outs.append(o.cpu())
    return outs, total


def time_spec(model, drafter, k, prompts, new_tokens, temperature, seed=0):
    dev = next(model.parameters()).device
    speculative_generate(model, drafter, prompts[0].to(dev), min(4, new_tokens), k)   # warmup
    outs, total, prop, acc, steps, toks = [], 0.0, 0, 0, 0, 0
    for i, p in enumerate(prompts):
        p = p.to(dev)
        _sync(dev); t = time.perf_counter()
        o, st = speculative_generate(model, drafter, p, new_tokens, k, temperature=temperature,
                                     generator=_gen(seed + i, dev), return_stats=True)
        _sync(dev); total += time.perf_counter() - t
        outs.append(o.cpu()); prop += st.proposed; acc += st.accepted; steps += st.steps; toks += st.new_tokens - 1
    return outs, total, dict(acceptance_rate=acc / prop if prop else 0.0,
                             tokens_per_step=toks / steps if steps else 0.0)


def run(model, drafters, ks, prompts, new_tokens, temperature, out_csv, seed=0):
    rows = []
    base_outs, base_t = time_baseline(model, prompts, new_tokens, temperature, seed)
    base_tok_s = len(prompts) * new_tokens / base_t
    for name, dr in drafters.items():
        for k in ks:
            outs, t, s = time_spec(model, dr, k, prompts, new_tokens, temperature, seed)
            n_tok = sum(o.shape[1] - p.shape[1] for o, p in zip(outs, prompts))
            exact = (all(torch.equal(a, b) for a, b in zip(outs, base_outs)) if temperature == 0.0 else None)
            r = dict(drafter=name, k=k, temperature=temperature, prompt_len=round(sum(p.shape[1] for p in prompts) / len(prompts)),
                     new_tokens=new_tokens, num_prompts=len(prompts), base_tok_s=round(base_tok_s, 2),
                     spec_tok_s=round(n_tok / t, 2), speedup=round((n_tok / t) / base_tok_s, 3),
                     acceptance_rate=round(s["acceptance_rate"], 4),
                     tokens_per_step=round(s["tokens_per_step"], 3),
                     model_tokens_per_step=round(expected_tokens_per_step(s["acceptance_rate"], k), 3),
                     exact=exact)
            rows.append(r)
            print(r, flush=True)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader(); w.writerows(rows)
    return rows


def _tiny_pair():
    from nanoinfer.model.config import ModelConfig
    from nanoinfer.model.llama import CausalLM
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=512, hidden_size=128, intermediate_size=344, num_layers=4, num_heads=8,
                      num_kv_heads=2, rope_theta=10000.0, rms_eps=1e-6, tie_embeddings=False,
                      attn_bias=True, max_seq_len=1024)
    target = CausalLM(cfg).eval()
    with torch.no_grad():                      # random tied/small-init models are degenerate; spread the logits
        for p in target.parameters():
            if p.dim() >= 2:
                p.normal_(0, 0.15)
    draft = copy.deepcopy(target)
    with torch.no_grad():
        for p in draft.parameters():
            p.add_(torch.randn_like(p) * 0.005)
    return target, draft


def _load_text_prompts(path, tokenizer, length):
    lines = [l.strip() for l in open(path, encoding="utf-8") if l.strip()]
    out = []
    for l in lines:
        ids = tokenizer(l)["input_ids"][:length]
        out.append(torch.tensor([ids]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--draft"); ap.add_argument("--ngram", action="store_true")
    ap.add_argument("--tiny", action="store_true"); ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--k", default="2,4,6"); ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--prompt-len", type=int, default=128); ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--num-prompts", type=int, default=4)
    ap.add_argument("--prompt-file"); ap.add_argument("--tokenizer")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="benchmarks/results/bench_spec.csv")
    a = ap.parse_args(argv)
    drafters = {}
    if a.tiny:
        model, dm = _tiny_pair()
        drafters = {"draft_model": DraftModel(dm), "ngram": NgramDrafter()}
    elif a.model:
        from nanoinfer.model.loader import load
        dt = getattr(torch, a.dtype)
        model, _ = load(a.model, dtype=dt)
        if a.draft:
            dm, _ = load(a.draft, dtype=dt, device=str(next(model.parameters()).device))
            drafters["draft_model"] = DraftModel(dm)
        if a.ngram:
            drafters["ngram"] = NgramDrafter()
        if not drafters:
            ap.error("pass --draft PATH and/or --ngram")
    else:
        ap.error("pass --model PATH or --tiny")
    if a.prompt_file:
        from transformers import AutoTokenizer
        prompts = _load_text_prompts(a.prompt_file, AutoTokenizer.from_pretrained(a.tokenizer or a.model),
                                     a.prompt_len)[:a.num_prompts]
    else:
        prompts = make_prompts(model.cfg.vocab_size, a.num_prompts, a.prompt_len, a.seed)
    return run(model, drafters, [int(x) for x in a.k.split(",")], prompts, a.new_tokens, a.temperature,
               a.out, a.seed)


if __name__ == "__main__":
    main()
