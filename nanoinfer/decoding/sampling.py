import torch


def _validate(temperature: float, top_k: int, top_p: float):
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if top_k < 0:
        raise ValueError("top_k must be >= 0")
    if not (0.0 < top_p <= 1.0):
        raise ValueError("top_p must be in (0, 1]")


def filtered_probs(logits, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0):
    """logits [..., V] -> the exact distribution `sample` draws from (float32, rows sum to 1).
    temperature == 0 -> one-hot on the argmax. Speculative decoding must use THIS distribution for both the
    target and the draft, otherwise rejection sampling would not preserve the sampling distribution."""
    _validate(temperature, top_k, top_p)
    if temperature == 0.0:
        return torch.nn.functional.one_hot(logits.argmax(-1), logits.shape[-1]).float()
    logits = logits.float() / temperature
    V = logits.shape[-1]
    if 0 < top_k < V:
        kth = torch.topk(logits, top_k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p < 1.0:
        sorted_logits, idx = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        # drop a token if the mass strictly before it already exceeds top_p (always keep the first)
        remove = (probs.cumsum(-1) - probs) > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, idx, sorted_logits)
    return torch.softmax(logits, dim=-1)


def sample(logits, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0, generator=None):
    """logits: [B,V] -> next token ids [B]. temperature==0 -> greedy (top_k/top_p ignored)."""
    _validate(temperature, top_k, top_p)
    if temperature == 0.0:
        return logits.argmax(-1)
    probs = filtered_probs(logits, temperature, top_k, top_p)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)
