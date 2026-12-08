import glob
import os
import torch
from safetensors.torch import load_file
from .config import ModelConfig
from .llama import CausalLM


def load(path: str, dtype=torch.bfloat16, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = ModelConfig.from_hf(path)
    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No .safetensors files in {path}")
    sd = {}
    for f in files:
        sd.update(load_file(f))
    mapped = {}
    for k, v in sd.items():
        if "rotary_emb" in k:      # inv_freq buffers - we recompute
            continue
        mapped[k.removeprefix("model.")] = v.to(dtype)
    if cfg.tie_embeddings:
        mapped.pop("lm_head.weight", None)
    model = CausalLM(cfg).to(dtype)
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys: {unexpected}")
    allowed = {"lm_head.weight"} if cfg.tie_embeddings else set()
    bad = [m for m in missing if m not in allowed]
    if bad:
        raise RuntimeError(f"Missing keys: {bad}")
    return model.to(device).eval(), cfg
