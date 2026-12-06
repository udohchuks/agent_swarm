"""Stage 1 Sanity Check: Closed-form alignment matrix W_a & K-step latent reasoning."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.latent_engine import compute_alignment_matrix, run_latent_then_decode
from src.model_adapter import load_nanbeige


PROMPTS = [
    "Solve step by step and give the final integer answer: What is (17 * 23) - (14 * 9)?\nAnswer:",
    "Write a concise Python function `is_prime(n)` that returns True if n is prime and False otherwise.\n```python\n",
]


def main() -> None:
    print("=== Stage 1: Training-Free Latent Reasoning Sanity Check ===")
    bundle = load_nanbeige()

    t0 = time.time()
    alignment = compute_alignment_matrix(bundle, ridge_lambda=1e-2)
    print(
        f"Computed W_a {tuple(alignment.W_a.shape)} in {time.time() - t0:.2f}s | "
        f"target_norm={alignment.target_norm:.4f} | rel_fit_error={alignment.rel_fit_error:.4f}"
    )

    for idx, prompt in enumerate(PROMPTS):
        print(f"\n--- Prompt {idx + 1} ---")
        for k in [0, 4, 8, 16]:
            t1 = time.time()
            res = run_latent_then_decode(
                bundle=bundle,
                alignment=alignment,
                prompt_text=prompt,
                latent_steps=k,
                max_new_tokens=96,
                temperature=0.0,
            )
            dt = time.time() - t1
            norm_summary = (
                f"min={min(res.latent_step_norms):.2f}, max={max(res.latent_step_norms):.2f}"
                if res.latent_step_norms
                else "n/a"
            )
            print(f"[K={k:2d} | {dt:.2f}s | hidden norms: {norm_summary}]")
            print(res.decoded_texts[0].strip()[:300])
            print()

    print("STAGE 1 COMPLETE!")


if __name__ == "__main__":
    main()
