"""Stage 1: Training-free latent reasoning via closed-form ridge alignment (SwarmEvolve)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from transformers import DynamicCache

from src.model_adapter import ModelBundle


@dataclass
class AlignmentMatrix:
    """Maps final hidden states h_t (output space) -> next input embeddings e_{t+1} (input space)."""

    W_a: torch.Tensor  # [hidden_size, hidden_size] in model dtype
    target_norm: float  # mean L2 norm of input embeddings (gamma)
    ridge_lambda: float
    rel_fit_error: float


@dataclass
class LatentRolloutResult:
    prompt_len: int
    latent_steps: int
    past_key_values: DynamicCache
    latent_hidden_states: torch.Tensor  # [batch, latent_steps, hidden_size]
    decoded_texts: List[str]
    latent_step_norms: List[float]


def compute_alignment_matrix(
    bundle: ModelBundle,
    ridge_lambda: float = 1e-2,
) -> AlignmentMatrix:
    """Compute closed-form ridge regression alignment matrix W_a from model weights.

    Solves:
        min_{W_a} || W_out @ W_a - W_in ||_F^2 + lambda || W_a ||_F^2
    where:
        W_out = lm_head.weight      [V, D]
        W_in  = embed_tokens.weight [V, D]

    Solution:
        W_a = (W_out^T W_out + lambda I)^{-1} (W_out^T W_in)   [D, D]
    """
    W_in = bundle.model.get_input_embeddings().weight.detach().float()   # [V, D]
    W_out = bundle.model.get_output_embeddings().weight.detach().float()  # [V, D]

    target_norm = float(W_in.norm(dim=-1).mean().item())

    D = W_out.shape[1]
    gram = W_out.T @ W_out  # [D, D]
    gram.diagonal().add_(ridge_lambda)
    rhs = W_out.T @ W_in    # [D, D]

    # Solve linear system in float32 on GPU (very fast for D=3072)
    W_a_f32 = torch.linalg.solve(gram, rhs)  # [D, D]

    with torch.no_grad():
        pred = W_out @ W_a_f32
        rel_err = float((pred - W_in).norm().item() / (W_in.norm().item() + 1e-8))

    return AlignmentMatrix(
        W_a=W_a_f32.to(device=bundle.device, dtype=bundle.dtype),
        target_norm=target_norm,
        ridge_lambda=ridge_lambda,
        rel_fit_error=rel_err,
    )


def project_hidden_to_embed(
    hidden_state: torch.Tensor,
    alignment: AlignmentMatrix,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Map h_t [..., D] -> aligned & norm-rescaled e_{t+1} [..., D]."""
    e = hidden_state @ alignment.W_a
    norm = e.float().norm(dim=-1, keepdim=True).clamp(min=eps)
    e = (e.float() * (alignment.target_norm / norm)).to(dtype=hidden_state.dtype)
    return e


@torch.no_grad()
def run_latent_then_decode(
    bundle: ModelBundle,
    alignment: AlignmentMatrix,
    prompt_text: str,
    latent_steps: int = 8,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    batch_size: int = 1,
    init_noise_std: float = 0.0,
) -> LatentRolloutResult:
    """Prefill prompt, run `latent_steps` continuous latent steps, then decode text.

    Args:
        bundle: Loaded Nanbeige4.2-3B bundle.
        alignment: Precomputed closed-form alignment matrix.
        prompt_text: Prompt string (already formatted with chat template if desired).
        latent_steps: Number of continuous latent reasoning steps before text decoding.
        max_new_tokens: Max text tokens to generate after latent reasoning.
        temperature: 0.0 for greedy decoding; >0 for sampling.
        batch_size: Number of parallel agents starting from the same prompt.
        init_noise_std: Optional Gaussian perturbation on the first latent embedding to diversify agents.
    """
    enc = bundle.tokenizer(prompt_text, return_tensors="pt")
    input_ids = enc["input_ids"].to(bundle.device).expand(batch_size, -1).contiguous()
    prompt_len = input_ids.shape[1]

    # 1. Prefill prompt tokens
    out = bundle.model(
        input_ids=input_ids,
        use_cache=True,
        output_hidden_states=True,
    )
    past_kv = out.past_key_values
    last_hidden = out.hidden_states[-1][:, -1:, :]  # [B, 1, D]
    cur_pos = prompt_len

    latent_hiddens: List[torch.Tensor] = []
    step_norms: List[float] = []

    # 2. Latent reasoning loop (no softmax / token decoding)
    for step in range(latent_steps):
        next_embed = project_hidden_to_embed(last_hidden, alignment)
        if step == 0 and init_noise_std > 0.0:
            noise = torch.randn_like(next_embed) * init_noise_std
            next_embed = next_embed + noise
            norm = next_embed.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
            next_embed = (next_embed.float() * (alignment.target_norm / norm)).to(dtype=next_embed.dtype)

        pos_ids = torch.full((batch_size, 1), cur_pos, dtype=torch.long, device=bundle.device)
        out = bundle.model(
            inputs_embeds=next_embed,
            position_ids=pos_ids,
            past_key_values=past_kv,
            use_cache=True,
            output_hidden_states=True,
        )
        past_kv = out.past_key_values
        last_hidden = out.hidden_states[-1][:, -1:, :]
        latent_hiddens.append(last_hidden.squeeze(1).detach())
        step_norms.append(float(last_hidden.float().norm(dim=-1).mean().item()))
        cur_pos += 1

    # 3. Decode text tokens from the final logits
    logits = out.logits[:, -1, :]
    generated: List[torch.Tensor] = []
    finished = torch.zeros(batch_size, dtype=torch.bool, device=bundle.device)
    eos_id = bundle.tokenizer.eos_token_id

    for _ in range(max_new_tokens):
        if temperature > 0.0:
            probs = torch.softmax(logits.float() / temperature, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)  # [B, 1]
        else:
            next_tok = logits.argmax(dim=-1, keepdim=True)  # [B, 1]

        generated.append(next_tok)
        if eos_id is not None:
            finished |= next_tok.squeeze(-1) == eos_id
            if finished.all():
                break

        pos_ids = torch.full((batch_size, 1), cur_pos, dtype=torch.long, device=bundle.device)
        out = bundle.model(
            input_ids=next_tok,
            position_ids=pos_ids,
            past_key_values=past_kv,
            use_cache=True,
        )
        past_kv = out.past_key_values
        logits = out.logits[:, -1, :]
        cur_pos += 1

    if generated:
        gen_ids = torch.cat(generated, dim=1)
        decoded_texts = bundle.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
    else:
        decoded_texts = [""] * batch_size

    stacked_hiddens = (
        torch.stack(latent_hiddens, dim=1)
        if latent_hiddens
        else torch.empty((batch_size, 0, bundle.model.config.hidden_size), device=bundle.device, dtype=bundle.dtype)
    )

    return LatentRolloutResult(
        prompt_len=prompt_len,
        latent_steps=latent_steps,
        past_key_values=past_kv,
        latent_hidden_states=stacked_hiddens,
        decoded_texts=decoded_texts,
        latent_step_norms=step_norms,
    )
