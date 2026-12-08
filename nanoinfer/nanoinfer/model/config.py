from dataclasses import dataclass
import json
import os


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    rope_theta: float
    rms_eps: float
    tie_embeddings: bool
    attn_bias: bool            # True for Qwen2 (q/k/v bias), False for Llama
    max_seq_len: int = 32768
    head_dim_override: int = 0

    @property
    def head_dim(self) -> int:
        return self.head_dim_override or self.hidden_size // self.num_heads

    @classmethod
    def from_hf(cls, path: str) -> "ModelConfig":
        with open(os.path.join(path, "config.json")) as f:
            c = json.load(f)
        mt = c.get("model_type", "")
        if mt not in ("qwen2", "llama"):
            raise ValueError(f"Unsupported model_type: {mt!r} (supported: qwen2, llama)")
        if mt == "llama" and c.get("rope_scaling"):
            rs = c["rope_scaling"]
            rtype = rs.get("rope_type", rs.get("type"))
            if rtype not in (None, "default"):
                raise NotImplementedError(
                    f"rope_scaling={rtype!r} not implemented in M1 (Llama-3.1 needs it; added later)")
        attn_bias = True if mt == "qwen2" else bool(c.get("attention_bias", False))
        rope_theta = c.get("rope_theta")
        if rope_theta is None:
            rope_theta = (c.get("rope_parameters") or {}).get("rope_theta", 10000.0)
        return cls(
            vocab_size=c["vocab_size"],
            hidden_size=c["hidden_size"],
            intermediate_size=c["intermediate_size"],
            num_layers=c["num_hidden_layers"],
            num_heads=c["num_attention_heads"],
            num_kv_heads=c.get("num_key_value_heads", c["num_attention_heads"]),
            rope_theta=float(rope_theta),
            rms_eps=c["rms_norm_eps"],
            tie_embeddings=bool(c.get("tie_word_embeddings", False)),
            attn_bias=attn_bias,
            max_seq_len=c.get("max_position_embeddings", 32768),
            head_dim_override=c.get("head_dim") or 0,
        )
