"""Stage 0 Probe: Verify Nanbeige4.2-3B looped KV-cache anatomy and RoPE key rotation."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model_adapter import (
    cache_to_list,
    load_nanbeige,
    rope_shift_keys,
)


@torch.no_grad()
def main() -> None:
    print("=== Stage 0: Nanbeige4.2-3B Anatomy & RoPE Shift Verification ===")
    t0 = time.time()
    bundle = load_nanbeige()
    load_s = time.time() - t0
    vram_gb = torch.cuda.memory_allocated() / (1024**3)

    print(f"Loaded in {load_s:.1f}s | VRAM allocated: {vram_gb:.2f} GB")
    print(
        f"Physical layers: {bundle.num_physical_layers} | Loops: {bundle.num_loops} | "
        f"Expected KV slots: {bundle.num_kv_layers}"
    )
    print(
        f"KV heads: {bundle.num_kv_heads} | head_dim: {bundle.head_dim} | "
        f"rope_theta: {bundle.rope_theta:,.0f}"
    )

    # Check embed_tokens vs lm_head
    W_in = bundle.model.get_input_embeddings().weight
    W_out = bundle.model.get_output_embeddings().weight
    tied = W_in.data_ptr() == W_out.data_ptr()
    print(
        f"embed_tokens: {tuple(W_in.shape)} (mean norm={W_in.float().norm(dim=-1).mean():.4f}) | "
        f"lm_head: {tuple(W_out.shape)} (mean norm={W_out.float().norm(dim=-1).mean():.4f}) | "
        f"tied={tied}"
    )

    # 1. Inspect actual KV cache geometry on a short prompt
    prompt = "The capital of France is"
    input_ids = bundle.tokenizer(prompt, return_tensors="pt")["input_ids"].to(bundle.device)
    seq_len = input_ids.shape[1]

    out_native = bundle.model(input_ids=input_ids, use_cache=True)
    kv_list = cache_to_list(out_native.past_key_values)
    print(f"Actual past_key_values length: {len(kv_list)} | Layer 0 K shape: {tuple(kv_list[0][0].shape)}")
    assert len(kv_list) == bundle.num_kv_layers, (
        f"Expected {bundle.num_kv_layers} KV layers, got {len(kv_list)}"
    )

    # 2. RoPE shift verification:
    # Run the SAME tokens at shifted position_ids = [delta, delta+1, ..., delta+seq_len-1]
    # and compare the model's natively rotated keys against rope_shift_keys(kv_at_0, delta).
    delta = 17
    pos_ids_shifted = torch.arange(delta, delta + seq_len, device=bundle.device).unsqueeze(0)
    out_shifted = bundle.model(input_ids=input_ids, position_ids=pos_ids_shifted, use_cache=True)
    kv_shifted_native = cache_to_list(out_shifted.past_key_values)

    # Note: layer 0 receives identical hidden states regardless of position_ids,
    # so layer 0 K at pos+delta must match rope_shift_keys(layer 0 K at pos, delta)
    # up to bfloat16 rounding!
    k0_orig = kv_list[0][0]
    k0_manual_rot = rope_shift_keys(k0_orig, delta, bundle.inv_freq)
    k0_native_rot = kv_shifted_native[0][0]

    max_abs_err = float((k0_manual_rot.float() - k0_native_rot.float()).abs().max().item())
    mean_abs_err = float((k0_manual_rot.float() - k0_native_rot.float()).abs().mean().item())
    cos_sim = float(
        torch.nn.functional.cosine_similarity(
            k0_manual_rot.float().flatten(), k0_native_rot.float().flatten(), dim=0
        ).item()
    )

    print(
        f"RoPE shift test (layer 0, delta={delta}): "
        f"max_abs_err={max_abs_err:.6f} | mean_abs_err={mean_abs_err:.6f} | cos_sim={cos_sim:.6f}"
    )

    # Also verify round-trip invariance: shift(+delta) then shift(-delta) across all 44 layers
    rt_max_err = 0.0
    for k, _ in kv_list:
        k_rt = rope_shift_keys(rope_shift_keys(k, delta, bundle.inv_freq), -delta, bundle.inv_freq)
        rt_max_err = max(rt_max_err, float((k_rt.float() - k.float()).abs().max().item()))
    print(f"RoPE round-trip (+{delta} then -{delta}) max_abs_err across all {len(kv_list)} layers: {rt_max_err:.6f}")

    # Measure KV footprint per token across all 44 layers
    bytes_per_token = sum(
        k.element_size() * k.shape[1] * k.shape[3] + v.element_size() * v.shape[1] * v.shape[3]
        for k, v in kv_list
    )
    print(f"KV cache size per token (all {len(kv_list)} layers, bf16): {bytes_per_token / 1024:.1f} KB/token")
    print(f"4-step commit block footprint: {4 * bytes_per_token / 1024:.1f} KB/block")

    assert cos_sim > 0.9999, f"RoPE rotation mismatch! cos_sim={cos_sim}"
    print("STAGE 0 PASSED!")


if __name__ == "__main__":
    main()
