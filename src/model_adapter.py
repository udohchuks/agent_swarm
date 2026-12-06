"""Stage 0: Model adapter, KV-cache helpers, and RoPE key rotation for Nanbeige4.2-3B."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache


DEFAULT_MODEL_ID = "Nanbeige/Nanbeige4.2-3B"


@dataclass
class ModelBundle:
    model: AutoModelForCausalLM
    tokenizer: AutoTokenizer
    device: torch.device
    dtype: torch.dtype
    num_physical_layers: int
    num_loops: int
    num_kv_layers: int
    num_kv_heads: int
    head_dim: int
    rope_theta: float
    inv_freq: torch.Tensor  # [head_dim // 2] float32 on device


def compute_inv_freq(head_dim: int, rope_theta: float, device: torch.device) -> torch.Tensor:
    """Matches NanbeigeRotaryEmbedding inv_freq exactly."""
    return 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64, device=device).float() / head_dim)
    )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Matches modeling_nanbeige.rotate_half."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def rope_shift_keys(
    keys: torch.Tensor,
    delta_positions: torch.Tensor | int,
    inv_freq: torch.Tensor,
) -> torch.Tensor:
    """Rotate RoPE-encoded keys by delta_positions (new_pos - old_pos).

    Args:
        keys: [batch, num_kv_heads, seq_len, head_dim]
        delta_positions: scalar int, [seq_len], or [batch, seq_len] tensor of position shifts
        inv_freq: [head_dim // 2] float32 tensor

    Returns:
        Rotated keys with same shape and dtype as `keys`.
    """
    bsz, _, seq_len, _ = keys.shape
    device = keys.device
    orig_dtype = keys.dtype

    if isinstance(delta_positions, int):
        if delta_positions == 0:
            return keys
        delta = torch.full((bsz, seq_len), float(delta_positions), dtype=torch.float32, device=device)
    else:
        delta = delta_positions.to(device=device, dtype=torch.float32)
        if delta.dim() == 1:
            delta = delta.unsqueeze(0).expand(bsz, -1)

    # freqs: [bsz, seq_len, head_dim // 2]
    freqs = torch.einsum("bs,d->bsd", delta, inv_freq.to(device=device, dtype=torch.float32))
    emb = torch.cat((freqs, freqs), dim=-1)  # [bsz, seq_len, head_dim]
    cos = emb.cos().unsqueeze(1)  # [bsz, 1, seq_len, head_dim]
    sin = emb.sin().unsqueeze(1)

    k_f32 = keys.float()
    k_rot = (k_f32 * cos) + (rotate_half(k_f32) * sin)
    return k_rot.to(dtype=orig_dtype)


def cache_to_list(cache: DynamicCache) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Extract [(k, v), ...] from a Hugging Face DynamicCache across transformers 4.x/5.x."""
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        return list(zip(cache.key_cache, cache.value_cache))
    if hasattr(cache, "layers"):
        return [(layer.keys, layer.values) for layer in cache.layers]
    raise TypeError(f"Unsupported cache object: {type(cache)}")


def list_to_cache(kv_list: List[Tuple[torch.Tensor, torch.Tensor]]) -> DynamicCache:
    """Build a fresh DynamicCache from [(k, v), ...]."""
    cache = DynamicCache()
    for layer_idx, (k, v) in enumerate(kv_list):
        cache.update(k.contiguous(), v.contiguous(), layer_idx)
    return cache


def slice_kv_cache(cache: DynamicCache, start: int, end: Optional[int] = None) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Slice sequence dimension [start:end] across all KV layers."""
    kv_list = cache_to_list(cache)
    return [(k[:, :, start:end, :].clone(), v[:, :, start:end, :].clone()) for k, v in kv_list]


def shift_kv_block(
    kv_block: List[Tuple[torch.Tensor, torch.Tensor]],
    delta_positions: int,
    inv_freq: torch.Tensor,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Apply RoPE position shift to all key tensors in a sliced KV block."""
    if delta_positions == 0:
        return [(k.clone(), v.clone()) for k, v in kv_block]
    return [(rope_shift_keys(k, delta_positions, inv_freq), v.clone()) for k, v in kv_block]


def concat_kv_blocks(blocks: List[List[Tuple[torch.Tensor, torch.Tensor]]]) -> DynamicCache:
    """Concatenate a sequence of KV blocks along seq_len and return a DynamicCache."""
    num_layers = len(blocks[0])
    merged: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for layer_idx in range(num_layers):
        k = torch.cat([b[layer_idx][0] for b in blocks], dim=2)
        v = torch.cat([b[layer_idx][1] for b in blocks], dim=2)
        merged.append((k, v))
    return list_to_cache(merged)


def load_nanbeige(
    model_id: str = DEFAULT_MODEL_ID,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
) -> ModelBundle:
    """Load Nanbeige4.2-3B with trust_remote_code=True and inspect its looped KV geometry."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    cfg = model.config
    num_loops = max(int(getattr(cfg, "num_loops", 1)), 1)
    # modeling_nanbeige.py may expand config.num_hidden_layers to physical * num_loops
    num_physical_layers = len(model.model.layers)
    num_kv_layers = num_physical_layers * num_loops
    num_kv_heads = int(cfg.num_key_value_heads)
    head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
    rope_theta = float(getattr(cfg, "rope_theta", 10000.0))
    dev = next(model.parameters()).device
    inv_freq = compute_inv_freq(head_dim, rope_theta, dev)

    return ModelBundle(
        model=model,
        tokenizer=tokenizer,
        device=dev,
        dtype=dtype,
        num_physical_layers=num_physical_layers,
        num_loops=num_loops,
        num_kv_layers=num_kv_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rope_theta=rope_theta,
        inv_freq=inv_freq,
    )
