"""Serving benchmark for STATIC batching: sweep (batch_size x concurrency).

  python -m benchmarks.bench_serving --model ./Qwen/Qwen2.5-1.5B --num-requests 256 \
      --batch-sizes 1,4,8,16,32 --concurrency 1,8,32,128 [--sharegpt ShareGPT.json]
  python -m benchmarks.bench_serving --tiny --num-requests 12 --batch-sizes 1,4 --concurrency 1,4

Fixed output lengths (eos ignored), as in standard serving benchmarks. Writes a CSV (+PNG if matplotlib).
Metrics: output tok/s, req/s, TTFT / ITL / E2E P50 & P99, mean batch size, padding+idle waste %, peak mem.
"""
import argparse
import csv
import os

import torch

from nanoinfer.scheduler.static_batch import Request, serve_closed_loop
from benchmarks.workload import synthetic_workload, load_sharegpt


def _pct(xs, q):
    if not xs:
        return float("nan")
    return float(torch.tensor(xs, dtype=torch.float64).quantile(q))


def summarize(res, batch_size, concurrency, peak_mem_mb=0.0):
    r = res.requests
    out_tok = sum(x.out_tokens for x in r)
    itl = [v for x in r for v in x.itl]
    slots = sum(b.size * b.padded_len + b.decode_slots_total for b in res.batches)
    wasted = sum(b.prefill_pad_tokens + (b.decode_slots_total - b.decode_slots_useful) for b in res.batches)
    ms = lambda v: round(v * 1e3, 3)
    return dict(
        batch_size=batch_size, concurrency=concurrency, num_requests=len(r), out_tokens=out_tok,
        wall_s=round(res.wall, 4), out_tok_s=round(out_tok / res.wall, 2), req_s=round(len(r) / res.wall, 3),
        ttft_p50_ms=ms(_pct([x.ttft for x in r], 0.5)), ttft_p99_ms=ms(_pct([x.ttft for x in r], 0.99)),
        itl_p50_ms=ms(_pct(itl, 0.5)), itl_p99_ms=ms(_pct(itl, 0.99)),
        e2e_p50_ms=ms(_pct([x.e2e for x in r], 0.5)), e2e_p99_ms=ms(_pct([x.e2e for x in r], 0.99)),
        mean_batch=round(sum(b.size for b in res.batches) / len(res.batches), 3),
        waste_pct=round(100 * wasted / slots, 2) if slots else 0.0,
        peak_mem_mb=round(peak_mem_mb, 1))


def run_sweep(model, items, batch_sizes, concurrencies, out_csv, length_aware=False, warmup=True, pad_id=0):
    reqs = [Request(i, it.prompt_ids, it.output_len) for i, it in enumerate(items)]
    dev = next(model.parameters()).device
    if warmup:
        serve_closed_loop(model, reqs[:1], 1, 1, pad_id=pad_id)
    rows = []
    for c in concurrencies:
        for b in batch_sizes:
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            res = serve_closed_loop(model, reqs, b, c, pad_id=pad_id, length_aware=length_aware)
            peak = torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else 0.0
            assert len(res.requests) == len(reqs)
            assert all(x.out_tokens == q.max_new_tokens for x, q in
                       zip(sorted(res.requests, key=lambda x: x.rid), reqs))
            row = summarize(res, b, c, peak)
            rows.append(row)
            print(row, flush=True)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    _plot(rows, out_csv.rsplit(".", 1)[0] + ".png")
    return rows


def _plot(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    plt.figure(figsize=(7, 4))
    for c in sorted({r["concurrency"] for r in rows}):
        pts = sorted((r["batch_size"], r["out_tok_s"]) for r in rows if r["concurrency"] == c)
        plt.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=f"concurrency {c}")
    plt.xlabel("static batch size"); plt.ylabel("output tokens/s"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--num-requests", type=int, default=64)
    ap.add_argument("--batch-sizes", default="1,4,8"); ap.add_argument("--concurrency", default="1,8")
    ap.add_argument("--sharegpt"); ap.add_argument("--tokenizer")
    ap.add_argument("--prompt-mean", type=float, default=128); ap.add_argument("--out-mean", type=float, default=64)
    ap.add_argument("--max-prompt", type=int, default=512); ap.add_argument("--max-out", type=int, default=256)
    ap.add_argument("--length-aware", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="benchmarks/results/bench_serving.csv")
    a = ap.parse_args(argv)
    if a.tiny:
        from benchmarks.bench_decode import _tiny_model
        model = _tiny_model()
    elif a.model:
        from nanoinfer.model.loader import load
        model, _ = load(a.model, dtype=getattr(torch, a.dtype))
    else:
        ap.error("pass --model PATH or --tiny")
    if a.sharegpt:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer or a.model)
        items = load_sharegpt(a.sharegpt, tok, a.num_requests, a.seed, max_prompt=a.max_prompt, max_out=a.max_out)
    else:
        items = synthetic_workload(a.num_requests, model.cfg.vocab_size, a.seed, a.prompt_mean, a.out_mean,
                                   max_prompt=a.max_prompt, max_out=a.max_out)
    return run_sweep(model, items, [int(x) for x in a.batch_sizes.split(",")],
                     [int(x) for x in a.concurrency.split(",")], a.out, a.length_aware)


if __name__ == "__main__":
    main()
