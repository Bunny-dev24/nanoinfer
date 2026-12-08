"""Static batching vs continuous batching (paged KV), same workload, same closed-loop clients.

  python -m benchmarks.bench_continuous --model ./Qwen/Qwen2.5-1.5B --num-requests 256 \
      --batch-sizes 8,16,32 --concurrency 32,128 [--sharegpt ShareGPT.json] [--block-size 16] [--num-blocks N]
  python -m benchmarks.bench_continuous --tiny --num-requests 12 --batch-sizes 4 --concurrency 8

`batch-sizes` = static batch size AND continuous max_num_seqs (the same concurrency limit for both).
Fixed output lengths (eos ignored). Extra columns vs bench_serving: engine, kv_peak_mb (static: largest
contiguous cache allocated for a batch; continuous: peak paged blocks in use), kv_peak_blocks, preemptions.
"""
import argparse
import csv
import os

import torch

from nanoinfer.cache.kv_cache import kv_cache_bytes
from nanoinfer.cache.paged import paged_block_bytes, num_blocks_for_budget
from nanoinfer.engine import LLMEngine, serve_continuous_closed_loop
from nanoinfer.scheduler.static_batch import Request, serve_closed_loop
from benchmarks.bench_serving import summarize
from benchmarks.workload import synthetic_workload, load_sharegpt


def _check(res, reqs):
    assert len(res.requests) == len(reqs)
    by = {x.rid: x for x in res.requests}
    assert all(by[q.rid].out_tokens == q.max_new_tokens for q in reqs)


def run_compare(model, items, batch_sizes, concurrencies, out_csv, block_size=16, num_blocks=None,
                kv_budget_bytes=None, max_prefill_tokens=4096, pad_id=0, warmup=True):
    reqs = [Request(i, it.prompt_ids, it.output_len) for i, it in enumerate(items)]
    dev = next(model.parameters()).device
    dtype = model.embed_tokens.weight.dtype
    cfg = model.cfg
    longest = max(len(r.prompt_ids) + r.max_new_tokens for r in reqs)

    def make_engine(b):
        if num_blocks is not None:
            nb = num_blocks
        elif kv_budget_bytes is not None:
            nb = num_blocks_for_budget(cfg, kv_budget_bytes, block_size, dtype)
        else:                                            # enough for b sequences of the longest length
            nb = b * (-(-longest // block_size))
        return LLMEngine(model, nb, block_size, max_num_seqs=b, max_prefill_tokens=max_prefill_tokens)

    if warmup:
        serve_closed_loop(model, reqs[:1], 1, 1, pad_id=pad_id)
        serve_continuous_closed_loop(make_engine(1), reqs[:1], 1)
    rows = []
    for c in concurrencies:
        for b in batch_sizes:
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            res = serve_closed_loop(model, reqs, b, c, pad_id=pad_id)
            peak = torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else 0.0
            _check(res, reqs)
            row = dict(engine="static", **summarize(res, b, c, peak))
            kv = max(kv_cache_bytes(cfg, x.size, x.padded_len + x.n_steps, dtype) for x in res.batches)
            row.update(kv_peak_mb=round(kv / 2**20, 2), kv_peak_blocks=0, preemptions=0)
            rows.append(row); print(row, flush=True)

            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            eng = make_engine(b)
            res = serve_continuous_closed_loop(eng, reqs, c)
            peak = torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else 0.0
            _check(res, reqs)
            row = dict(engine="continuous", **summarize(res, b, c, peak))
            dec = [x.size for x in res.batches if x.size > 0]
            row["mean_batch"] = round(sum(dec) / len(dec), 3) if dec else 0.0
            row.update(kv_peak_mb=round(eng.stats.peak_used_blocks * paged_block_bytes(cfg, block_size, dtype) / 2**20, 2),
                       kv_peak_blocks=eng.stats.peak_used_blocks, preemptions=eng.stats.preemptions)
            rows.append(row); print(row, flush=True)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    _plot(rows, out_csv.rsplit(".", 1)[0] + ".png")
    return rows


def _plot(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for eng, mk in (("static", "o--"), ("continuous", "s-")):
        for c in sorted({r["concurrency"] for r in rows}):
            pts = sorted((r["batch_size"], r["out_tok_s"], r["e2e_p99_ms"]) for r in rows
                         if r["engine"] == eng and r["concurrency"] == c)
            ax[0].plot([p[0] for p in pts], [p[1] for p in pts], mk, label=f"{eng} C={c}")
            ax[1].plot([p[0] for p in pts], [p[2] for p in pts], mk, label=f"{eng} C={c}")
    ax[0].set_ylabel("output tokens/s"); ax[1].set_ylabel("E2E P99 (ms)")
    for a in ax:
        a.set_xlabel("batch size / max_num_seqs"); a.grid(alpha=.3); a.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--num-requests", type=int, default=64)
    ap.add_argument("--batch-sizes", default="4,8"); ap.add_argument("--concurrency", default="8,32")
    ap.add_argument("--sharegpt"); ap.add_argument("--tokenizer")
    ap.add_argument("--prompt-mean", type=float, default=128); ap.add_argument("--out-mean", type=float, default=64)
    ap.add_argument("--max-prompt", type=int, default=512); ap.add_argument("--max-out", type=int, default=256)
    ap.add_argument("--block-size", type=int, default=16); ap.add_argument("--num-blocks", type=int)
    ap.add_argument("--kv-budget-gb", type=float, help="size the paged pool from a byte budget")
    ap.add_argument("--max-prefill-tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="benchmarks/results/bench_continuous.csv")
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
    budget = int(a.kv_budget_gb * 2**30) if a.kv_budget_gb else None
    return run_compare(model, items, [int(x) for x in a.batch_sizes.split(",")],
                       [int(x) for x in a.concurrency.split(",")], a.out, a.block_size, a.num_blocks,
                       budget, a.max_prefill_tokens)


if __name__ == "__main__":
    main()
