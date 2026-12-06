"""Reproducible LatentMAS (arXiv:2511.20639) Replication Suite.

Loads the model ONCE and runs:
  1. baseline (single agent)
  2. text_mas (sequential, 4 agents communicating in text)
  3. latent_mas (sequential, latent_steps=20, W_a realignment on)
  4. latent_mas (hierarchical, latent_steps=20, W_a realignment on)
  5. latent_mas ablation: latent_steps=0 (no latent thoughts)
  6. latent_mas ablation: latent_steps=20, W_a realignment OFF

Logs accuracy, exact generated output tokens, wall-clock time, and speedup vs text_mas.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

LATENTMAS_DIR = Path(__file__).resolve().parents[1] / "external" / "LatentMAS"
sys.path.insert(0, str(LATENTMAS_DIR))

from data import (
    load_aime2024,
    load_arc_challenge,
    load_arc_easy,
    load_gpqa_diamond,
    load_gsm8k,
    load_humanevalplus,
    load_mbppplus,
)
from methods.baseline import BaselineMethod
from methods.latent_mas import LatentMASMethod
from methods.text_mas import TextMASMethod
from models import ModelWrapper
from utils import set_seed


TASK_LOADERS = {
    "gsm8k": lambda split: load_gsm8k(split=split),
    "arc_easy": lambda split: load_arc_easy(split=split),
    "arc_challenge": lambda split: load_arc_challenge(split=split),
    "gpqa": lambda split: load_gpqa_diamond(split=split),
    "aime2024": lambda split: load_aime2024(split=split),
    "mbppplus": lambda split: load_mbppplus(split=split),
    "humanevalplus": lambda split: load_humanevalplus(split=split),
}


def count_output_tokens(results: List[Dict[str, Any]], tokenizer) -> int:
    total = 0
    for r in results:
        agents = r.get("agents", [])
        if agents:
            for a in agents:
                out = a.get("output", "")
                if out:
                    total += len(tokenizer.encode(out, add_special_tokens=False))
        else:
            out = r.get("raw_prediction", "")
            if out:
                total += len(tokenizer.encode(out, add_special_tokens=False))
    return total


def run_config(
    name: str,
    method_obj,
    items: List[Dict[str, Any]],
    batch_size: int,
    tokenizer,
) -> Dict[str, Any]:
    t0 = time.time()
    preds: List[Dict[str, Any]] = []
    for i in range(0, len(items), batch_size):
        batch = items[i : i + batch_size]
        preds.extend(method_obj.run_batch(batch))
    elapsed = time.time() - t0
    correct = sum(1 for p in preds if p.get("correct", False))
    acc = correct / len(preds) if preds else 0.0
    out_tokens = count_output_tokens(preds, tokenizer)
    summary = {
        "name": name,
        "samples": len(preds),
        "correct": correct,
        "accuracy": round(acc, 4),
        "total_output_tokens": out_tokens,
        "avg_tokens_per_sample": round(out_tokens / max(len(preds), 1), 1),
        "total_time_sec": round(elapsed, 2),
        "sec_per_sample": round(elapsed / max(len(preds), 1), 2),
    }
    print(
        f"[{name:34s}] acc={acc*100:5.1f}% ({correct:2d}/{len(preds):2d}) | "
        f"out_tok/q={summary['avg_tokens_per_sample']:6.1f} | "
        f"time={elapsed:6.1f}s ({summary['sec_per_sample']:5.2f}s/q)",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--task", choices=list(TASK_LOADERS.keys()), default="arc_challenge")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--max_samples", type=int, default=20)
    parser.add_argument("--generate_bs", type=int, default=5)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--latent_steps", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_json", type=str, default="latentmas_replication_results.json")
    args = parser.parse_args()

    set_seed(args.seed)
    items = list(TASK_LOADERS[args.task](args.split))[: args.max_samples]
    print(f"Loaded {len(items)} samples from {args.task} ({args.split})", flush=True)

    # Load model ONCE with realignment matrix ready
    ns = argparse.Namespace(
        method="latent_mas",
        model_name=args.model_name,
        task=args.task,
        prompt="sequential",
        device="cuda",
        device2="cuda",
        think=False,
        latent_space_realign=True,
        use_vllm=False,
        max_new_tokens=args.max_new_tokens,
        text_mas_context_length=-1,
        latent_only=False,
        sequential_info_only=False,
    )
    mw = ModelWrapper(args.model_name, torch.device("cuda"), use_vllm=False, args=ns)
    tok = mw.tokenizer

    runs: List[Dict[str, Any]] = []

    # 1. Baseline
    set_seed(args.seed)
    ns.method = "baseline"
    runs.append(
        run_config(
            "baseline",
            BaselineMethod(
                mw,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                generate_bs=args.generate_bs,
                args=ns,
            ),
            items,
            args.generate_bs,
            tok,
        )
    )

    # 2. TextMAS (sequential)
    set_seed(args.seed)
    ns.method = "text_mas"
    ns.prompt = "sequential"
    runs.append(
        run_config(
            "text_mas (sequential)",
            TextMASMethod(
                mw,
                max_new_tokens_each=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                generate_bs=args.generate_bs,
                args=ns,
            ),
            items,
            args.generate_bs,
            tok,
        )
    )

    # 3. LatentMAS (sequential, W_a ON)
    set_seed(args.seed)
    ns.method = "latent_mas"
    ns.prompt = "sequential"
    ns.latent_space_realign = True
    mw.latent_space_realign = True
    mw._latent_realign_matrices.clear()
    runs.append(
        run_config(
            f"latent_mas (seq, k={args.latent_steps}, W_a=ON)",
            LatentMASMethod(
                mw,
                latent_steps=args.latent_steps,
                judger_max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                generate_bs=args.generate_bs,
                args=ns,
            ),
            items,
            args.generate_bs,
            tok,
        )
    )

    # 4. LatentMAS (hierarchical, W_a ON)
    set_seed(args.seed)
    ns.prompt = "hierarchical"
    runs.append(
        run_config(
            f"latent_mas (hier, k={args.latent_steps}, W_a=ON)",
            LatentMASMethod(
                mw,
                latent_steps=args.latent_steps,
                judger_max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                generate_bs=args.generate_bs,
                args=ns,
            ),
            items,
            args.generate_bs,
            tok,
        )
    )

    # 5. Ablation: LatentMAS (sequential, k=0)
    set_seed(args.seed)
    ns.prompt = "sequential"
    runs.append(
        run_config(
            "ablation: latent_mas (seq, k=0)",
            LatentMASMethod(
                mw,
                latent_steps=0,
                judger_max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                generate_bs=args.generate_bs,
                args=ns,
            ),
            items,
            args.generate_bs,
            tok,
        )
    )

    # 6. Ablation: LatentMAS (sequential, W_a OFF -> identity matrix)
    set_seed(args.seed)
    ns.latent_space_realign = False
    mw.latent_space_realign = False
    mw._latent_realign_matrices.clear()
    runs.append(
        run_config(
            f"ablation: latent_mas (seq, k={args.latent_steps}, W_a=OFF)",
            LatentMASMethod(
                mw,
                latent_steps=args.latent_steps,
                judger_max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                generate_bs=args.generate_bs,
                args=ns,
            ),
            items,
            args.generate_bs,
            tok,
        )
    )

    # Compute speedup & token savings vs TextMAS
    text_run = runs[1]
    latent_seq = runs[2]
    token_reduction_pct = (
        100.0 * (1.0 - latent_seq["total_output_tokens"] / max(text_run["total_output_tokens"], 1))
    )
    speedup_vs_text = text_run["total_time_sec"] / max(latent_seq["total_time_sec"], 1e-6)

    report = {
        "model": args.model_name,
        "task": args.task,
        "samples": len(items),
        "latent_steps": args.latent_steps,
        "generate_bs": args.generate_bs,
        "token_reduction_vs_text_mas_pct": round(token_reduction_pct, 1),
        "speedup_vs_text_mas": round(speedup_vs_text, 2),
        "runs": runs,
    }
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(f"Token reduction vs TextMAS: {token_reduction_pct:.1f}%")
    print(f"Wall-clock speedup vs TextMAS: {speedup_vs_text:.2f}x")
    print(f"Saved report to {args.out_json}")


if __name__ == "__main__":
    main()
