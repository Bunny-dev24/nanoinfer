"""Decode benchmark: KV-cache vs no-cache.

  python -m benchmarks.bench_decode --model ./Qwen/Qwen2.5-1.5B --prompt-lens 128,512 --new-tokens 128 --batches 1,8
  python -m benchmarks.bench_decode --tiny            # CPU smoke run with a random tiny model

Writes benchmarks/results/bench_decode.csv (+ a PNG if matplotlib is installed).
Metrics: TTFT, inter-token latency P50/P99, decode tokens/s, end-to-end tokens/s, peak GPU memory.
"""
import argparse
import csv
import os
import time

import torch

from nanoinfer.decoding.generate import generate


def _pct(xs, q):
    if not xs:
        return float("nan")
    return torch.tensor(xs).quantile(q).item()


def bench_one(model, prompt_len, new_tokens, batch, use_cache, warmup=1, seed=0):
    dev = next(model.parameters()).device
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, model.cfg.vocab_size, (batch, prompt_len), generator=g).to(dev)
    for _ in range(warmup):
        generate(model, ids, min(new_tokens, 4), use_cache=use_cache)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    out, st = generate(model, ids, new_tokens, use_cache=use_cache, return_stats=True)
    wall = time.perf_counter() - t0
    assert out.shape == (batch, prompt_len + new_tokens)
    dec_time = sum(st.itl)
    return dict(
        use_cache=use_cache, batch=batch, prompt_len=prompt_len, new_tokens=new_tokens,
        ttft_ms=round(st.ttft * 1e3, 3),
        itl_p50_ms=round(_pct(st.itl, 0.5) * 1e3, 3),
        itl_p99_ms=round(_pct(st.itl, 0.99) * 1e3, 3),
        decode_tok_s=round(batch * len(st.itl) / dec_time, 2) if dec_time > 0 else float("nan"),
        e2e_tok_s=round(batch * new_tokens / wall, 2),
        peak_mem_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1) if dev.type == "cuda" else 0.0,
    )


def run(model, prompt_lens, new_tokens, batches, out_csv, warmup=1):
    rows = []
    for b in batches:
        for p in prompt_lens:
            for uc in (False, True):
                r = bench_one(model, p, new_tokens, b, uc, warmup)
                rows.append(r)
                print(r, flush=True)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    _plot(rows, out_csv.replace(".csv", ".png"))
    return rows


def _plot(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    labels = [f"B{r['batch']}/P{r['prompt_len']}" for r in rows if r["use_cache"]]
    nc = [r["decode_tok_s"] for r in rows if not r["use_cache"]]
    kc = [r["decode_tok_s"] for r in rows if r["use_cache"]]
    x = range(len(labels))
    plt.figure(figsize=(8, 4))
    plt.bar([i - 0.2 for i in x], nc, 0.4, label="no cache")
    plt.bar([i + 0.2 for i in x], kc, 0.4, label="KV cache")
    plt.xticks(list(x), labels); plt.ylabel("decode tokens/s"); plt.legend(); plt.tight_layout()
    plt.savefig(path, dpi=120); plt.close()


def _tiny_model():
    from nanoinfer.model.config import ModelConfig
    from nanoinfer.model.llama import CausalLM
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=512, hidden_size=128, intermediate_size=344, num_layers=4, num_heads=8,
                      num_kv_heads=2, rope_theta=10000.0, rms_eps=1e-6, tie_embeddings=True,
                      attn_bias=True, max_seq_len=1024)
    return CausalLM(cfg).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--prompt-lens", default="128"); ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--batches", default="1")
    ap.add_argument("--out", default="benchmarks/results/bench_decode.csv")
    a = ap.parse_args()
    if a.tiny:
        model = _tiny_model()
    elif a.model:
        from nanoinfer.model.loader import load
        model, _ = load(a.model, dtype=getattr(torch, a.dtype))
    else:
        ap.error("pass --model PATH or --tiny")
    run(model, [int(x) for x in a.prompt_lens.split(",")], a.new_tokens,
        [int(x) for x in a.batches.split(",")], a.out)


if __name__ == "__main__":
    main()
