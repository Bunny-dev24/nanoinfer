"""Static-batching scheduler + closed-loop serving simulation (single server thread, real clock).

Closed loop with concurrency C: C clients each keep exactly one request outstanding. When a batch
finishes, every client in it immediately issues its next request (arrival = batch end time).
Static batching returns responses when the WHOLE batch is done, so e2e latency = batch end - arrival.
TTFT = (batch start + prefill/first-token time) - arrival, i.e. queueing delay included."""
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from ..decoding.batch_generate import generate_ragged


@dataclass
class Request:
    rid: int
    prompt_ids: List[int]
    max_new_tokens: int


@dataclass
class RequestMetrics:
    rid: int
    arrival: float
    start: float
    ttft: float
    e2e: float
    queue_time: float
    out_tokens: int
    prompt_tokens: int
    itl: List[float] = field(default_factory=list)
    tokens: List[int] = field(default_factory=list)


@dataclass
class BatchRecord:
    start: float
    end: float
    size: int
    padded_len: int
    prefill_pad_tokens: int
    decode_slots_total: int
    decode_slots_useful: int
    n_steps: int


@dataclass
class ServeResult:
    requests: List[RequestMetrics]
    batches: List[BatchRecord]
    wall: float


def select_batch(pending: List[Tuple[Request, float]], batch_size: int, length_aware: bool = False):
    """Pick up to `batch_size` requests from `pending` (arrival-ordered list of (req, arrival)) and
    REMOVE them from it. FIFO by default. length_aware: always include the oldest request (no starvation),
    fill the rest with the pending requests whose prompt length is closest to it (less padding)."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if not pending:
        return []
    if not length_aware or len(pending) <= batch_size:
        chosen = pending[:batch_size]
    else:
        anchor = pending[0]
        al = len(anchor[0].prompt_ids)
        others = sorted(pending[1:], key=lambda x: abs(len(x[0].prompt_ids) - al))[:batch_size - 1]
        ids = {id(x) for x in others}
        chosen = [anchor] + [x for x in pending[1:] if id(x) in ids]
    chosen_ids = {id(x) for x in chosen}
    pending[:] = [x for x in pending if id(x) not in chosen_ids]
    return chosen


def serve_closed_loop(model, requests: Sequence[Request], batch_size: int, concurrency: int, *,
                      pad_id: int = 0, eos_id: Optional[int] = None, length_aware: bool = False,
                      temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0, generator=None,
                      clock=time.perf_counter) -> ServeResult:
    if batch_size < 1 or concurrency < 1:
        raise ValueError("batch_size and concurrency must be >= 1")
    if len(requests) == 0:
        raise ValueError("no requests")
    queue = list(requests)
    nxt = min(concurrency, len(queue))
    pending: List[Tuple[Request, float]] = [(queue[i], 0.0) for i in range(nxt)]
    out_reqs: List[RequestMetrics] = []
    batches: List[BatchRecord] = []
    t0 = clock()
    while pending:
        batch = select_batch(pending, batch_size, length_aware)
        start = clock() - t0
        res = generate_ragged(model, [r.prompt_ids for r, _ in batch], [r.max_new_tokens for r, _ in batch],
                              pad_id=pad_id, eos_id=eos_id, temperature=temperature, top_k=top_k,
                              top_p=top_p, generator=generator)
        end = clock() - t0
        st = res.step_times
        for i, (r, arr) in enumerate(batch):
            n = len(res.tokens[i])
            out_reqs.append(RequestMetrics(
                rid=r.rid, arrival=arr, start=start, ttft=start + st[0] - arr, e2e=end - arr,
                queue_time=start - arr, out_tokens=n, prompt_tokens=len(r.prompt_ids),
                itl=[st[j] - st[j - 1] for j in range(1, n)], tokens=res.tokens[i]))
        batches.append(BatchRecord(start, end, len(batch), res.padded_len, res.prefill_pad_tokens,
                                   res.decode_slots_total, res.decode_slots_useful, res.n_steps))
        for _ in range(len(batch)):            # closed loop: each finished client issues its next request
            if nxt < len(queue):
                pending.append((queue[nxt], end))
                nxt += 1
    return ServeResult(out_reqs, batches, clock() - t0)
