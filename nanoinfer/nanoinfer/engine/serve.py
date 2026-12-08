"""Closed-loop serving simulation for the continuous-batching engine (same semantics + result types as
scheduler.static_batch.serve_closed_loop, so both are directly comparable).

C clients each keep one request outstanding; when a request FINISHES (not when a batch ends) its client
immediately issues the next one (arrival = that request's finish time)."""
from typing import List, Optional, Sequence

from ..scheduler.static_batch import BatchRecord, Request, RequestMetrics, ServeResult
from ..scheduler.continuous import SamplingParams
from .engine import LLMEngine


def serve_continuous_closed_loop(engine: LLMEngine, requests: Sequence[Request], concurrency: int, *,
                                 eos_id: Optional[int] = None,
                                 params: Optional[SamplingParams] = None) -> ServeResult:
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if len(requests) == 0:
        raise ValueError("no requests")
    if engine.has_unfinished():
        raise ValueError("engine is busy")
    clock = engine.clock
    t0 = clock()
    queue = list(requests)
    nxt = 0
    rid_to_req = {}

    def issue(arrival_abs):
        nonlocal nxt
        r = queue[nxt]
        nxt += 1
        rid_to_req[engine.add_request(r.prompt_ids, r.max_new_tokens, eos_id, params, arrival=arrival_abs)] = r

    for _ in range(min(concurrency, len(queue))):
        issue(t0)
    done: List = []
    steps: List[BatchRecord] = []
    while engine.has_unfinished():
        s0 = clock()
        d0 = engine.stats.decode_slots
        fin = engine.step()
        s1 = clock()
        n_dec = engine.stats.decode_slots - d0
        steps.append(BatchRecord(s0 - t0, s1 - t0, n_dec, 0, 0, n_dec, n_dec, 1))
        for seq in fin:
            done.append(seq)
            if nxt < len(queue):
                issue(seq.finish_time)
    out = []
    for seq in done:
        r = rid_to_req[seq.rid]
        tt = seq.token_times
        out.append(RequestMetrics(
            rid=r.rid, arrival=seq.arrival - t0, start=seq.start_time - t0,
            ttft=seq.first_token_time - seq.arrival, e2e=seq.finish_time - seq.arrival,
            queue_time=seq.start_time - seq.arrival, out_tokens=len(seq.output_ids),
            prompt_tokens=len(seq.prompt_ids),
            itl=[tt[j] - tt[j - 1] for j in range(1, len(tt))], tokens=seq.output_ids))
    return ServeResult(out, steps, clock() - t0)
