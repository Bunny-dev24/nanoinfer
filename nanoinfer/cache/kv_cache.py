import torch


def kv_cache_bytes(cfg, batch: int, seq_len: int, dtype=torch.bfloat16) -> int:
    """Exact bytes for K+V over all layers: 2 * L * B * kv_heads * seq * head_dim * sizeof(dtype)."""
    elt = torch.empty((), dtype=dtype).element_size()
    return 2 * cfg.num_layers * batch * cfg.num_kv_heads * seq_len * cfg.head_dim * elt


class KVCache:
    """Naive contiguous, pre-allocated KV cache: per layer K,V of shape [B, kv_heads, max_len, head_dim].

    `seq_len` = number of tokens currently stored (shared by all rows; M2 assumes equal-length rows,
    ragged batches come with M3).
    """

    def __init__(self, cfg, batch: int, max_len: int, dtype=torch.bfloat16, device="cpu"):
        if batch < 1 or max_len < 1:
            raise ValueError("batch and max_len must be >= 1")
        if max_len > cfg.max_seq_len:
            raise ValueError(f"max_len {max_len} > model max_seq_len {cfg.max_seq_len}")
        self.batch, self.max_len, self.dtype = batch, max_len, dtype
        shape = (batch, cfg.num_kv_heads, max_len, cfg.head_dim)
        self.k = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.num_layers)]
        self.v = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.num_layers)]
        self.seq_len = 0

    def layer(self, i: int):
        return self.k[i], self.v[i]

    def crop(self, n: int):
        """Roll back to the first `n` tokens (speculative decoding rejects drafted tokens). Slots >= n become
        stale and are overwritten by the next forward; they are never read."""
        if not (0 <= n <= self.seq_len):
            raise ValueError(f"crop({n}) outside [0, {self.seq_len}]")
        self.seq_len = n

    def reset(self):
        self.seq_len = 0  # stale data beyond seq_len is never read

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v)
