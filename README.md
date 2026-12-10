# nanoinfer

LLM inference engine from scratch in PyTorch. Milestones are appended cumulatively to one codebase.

| Milestone | Status |
|---|---|
| M1 Llama/Qwen2 from scratch, HF weight loader, parity tests | done (offline-tested; real-checkpoint test provided) |
| M2 KV-cache, decode loop, sampling, decode benchmark, `enable_gqa` | done (offline-tested) |
| M3 ragged (left-padded) static batching, attention masks, static scheduler, serving benchmark harness | done (offline-tested) |
| M4 PagedAttention (block allocator, paged KV cache), continuous batching scheduler, `LLMEngine` | done (offline-tested) |
| M5 speculative decoding (draft model + n-gram drafter, greedy and rejection sampling), batch 1 | done (offline-tested) |
| M6+ Llama-3.1 rope scaling, quantization, prefix cache, CUDA Graphs, Triton kernels, TP/PP, OpenAI-compatible server | planned (see `ARCHITECTURE_AND_PLAN.txt`) |

## Setup
```bash
pip install -r requirements.txt        # matplotlib optional (plots)
# or, as a package:
pip install -e ".[dev]"                # core + test + bench extras (".[test]" / ".[bench]" for just one)
```

## Tests
```bash
python -m unittest discover -s tests -t . -v        # offline, CPU, no downloads
# real checkpoint parity (M1)
huggingface-cli download Qwen/Qwen2.5-1.5B --local-dir ./Qwen/Qwen2.5-1.5B
NANOINFER_MODEL=./Qwen/Qwen2.5-1.5B python -m unittest tests.test_parity_real -v
```

## Usage
```python
import torch
from nanoinfer.model import load
from nanoinfer.decoding import generate, generate_ragged
model, cfg = load("./Qwen/Qwen2.5-1.5B", dtype=torch.bfloat16)
out = generate(model, ids, max_new_tokens=64, temperature=0.7, top_p=0.9)         # equal-length prompts
res = generate_ragged(model, [[1, 2, 3], [4, 5, 6, 7, 8]], max_new_tokens=[16, 32])  # ragged prompts (M3)
print(res.tokens, res.decode_slots_wasted)
```

## Benchmarks
```bash
# M2: KV-cache vs no-cache
python -m benchmarks.bench_decode --model ./Qwen/Qwen2.5-1.5B --prompt-lens 128,512 --new-tokens 128 --batches 1,8
# M3: static batching, batch-size x concurrency sweep (synthetic lognormal lengths, or your ShareGPT JSON)
python -m benchmarks.bench_serving --model ./Qwen/Qwen2.5-1.5B --num-requests 256 \
    --batch-sizes 1,4,8,16,32 --concurrency 1,8,32,128
python -m benchmarks.bench_serving --model ./Qwen/Qwen2.5-1.5B --sharegpt ShareGPT.json --num-requests 256
python -m benchmarks.bench_serving --tiny        # CPU smoke run
```
Outputs CSV (+PNG) in `benchmarks/results/`. Metrics: output tok/s, req/s, TTFT/ITL/E2E P50 & P99,
mean batch size, padding+idle waste %, peak GPU memory. Benchmarks use fixed output lengths (eos ignored).
No GPU numbers are published here until you run them on your hardware.

### Static batching semantics (the baseline M4 will beat)
- Prompts are left-padded; positions come from the mask; padding slots are never attended.
- A row stops at its own eos/length but keeps its slot until the whole batch finishes (idle waste).
- Closed loop: C clients, each with one outstanding request; responses return when the batch ends.

## M4: PagedAttention + continuous batching
- `cache/paged.py`: `BlockAllocator` (free-list pool) + `PagedKVCache` (per-sequence block tables, slot math, one K/V pool per layer).
- `scheduler/continuous.py`: `ContinuousScheduler` - iteration-level scheduling, FCFS admission (no head-of-line skipping),
  `max_num_seqs` / `max_prefill_tokens` / watermark limits, preemption by recompute (newest running sequence is the victim).
- `engine/engine.py`: `LLMEngine` (`add_request`, `step`, `run_until_done`, `generate`) with per-request sampling params and seeds.
- `engine/serve.py`: `serve_continuous_closed_loop` - same closed-loop clients/metrics as M3, so results are comparable.
- `model`: `forward_paged` added to attention and Llama/Qwen2 (existing paths untouched).
- Decode attention is a PyTorch gather over block tables (correct, not fast). A Triton paged kernel is on the roadmap.

```bash
python -m benchmarks.bench_continuous --model ./Qwen/Qwen2.5-1.5B --num-requests 256 --concurrency 8,32,128
python -m benchmarks.bench_continuous --tiny      # CPU smoke run
python -m unittest tests.test_m4
```
Preempted sequences are re-prefilled (prompt + generated tokens); outputs are identical to the non-preempted run (tested).
No GPU throughput numbers are published here until you run them on your hardware.

## M5: Speculative decoding
- `decoding/speculative.py`: `speculative_generate` (batch 1), `speculative_verify`, `DraftModel` (own KV cache, rollback on reject),
  `NgramDrafter` (prompt lookup, no extra model), `SpecStats`, `expected_tokens_per_step`.
- Greedy: a drafted token is accepted iff it equals the target argmax; output is identical to plain greedy (tested over 7 drafters x k in {1,2,4,7} x 3 prompt lengths).
- Sampling: rejection sampling - accept with `min(1, p/q)`, on reject resample from `max(p - q, 0)` normalised. Output distribution equals the target's
  (3-token joint distribution test, top_k=2, 2000 trials, TV < 0.07).
- `cache/kv_cache.py`: `KVCache.crop(n)` for rollback. `decoding/sampling.py`: `filtered_probs` is shared by draft and target so both use the exact same filtered distribution.

```bash
python -m benchmarks.bench_spec --model ./Qwen/Qwen2.5-1.5B --draft ./Qwen/Qwen2.5-0.5B --k 2,4,6 --prompt-file prompts.txt
python -m benchmarks.bench_spec --model ./Qwen/Qwen2.5-1.5B --ngram --prompt-file prompts.txt
python -m benchmarks.bench_spec --tiny      # CPU smoke run
python -m unittest tests.test_m5
```
Limits: batch 1 only (not integrated with the continuous-batching engine); verify does a per-position `.item()` sync; no GPU speedup numbers are published
until you run `bench_spec` on your hardware (use real text, not random prompts, otherwise n-gram acceptance is meaningless).

## Scope / limits
- qwen2 and llama `model_type`; Llama-3.1 `rope_scaling` not implemented (raises a clear error).
- `generate()` (M2) needs equal-length prompts; use `generate_ragged()` for ragged batches.
- Sampling params are shared by all rows in a batch.
