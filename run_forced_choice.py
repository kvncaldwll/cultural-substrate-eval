#!/usr/bin/env python3
"""Forced-choice length-normalized log-prob runner for base & instruct models."""

import argparse
import csv
import json
from pathlib import Path


def score_option(model, tokenizer, prompt: str, option: str, device: str):
    import torch
    import torch.nn.functional as F

    prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)["input_ids"]
    full_ids = tokenizer(prompt + option, return_tensors="pt", add_special_tokens=True)["input_ids"]

    prompt_len = prompt_ids.shape[1]
    opt_len = full_ids.shape[1] - prompt_len
    if opt_len <= 0:
        raise ValueError(f"Option tokenized to <=0 tokens: {option!r}")

    full_ids = full_ids.to(device)
    with torch.no_grad():
        logits = model(full_ids).logits

    # Shift logits so position t predicts token t+1
    shift_logits = logits[:, prompt_len - 1 : -1, :]
    shift_labels = full_ids[:, prompt_len:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_lp = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)

    lp_sum = float(token_lp.sum().item())
    return {
        "n_tokens": int(opt_len),
        "n_chars": len(option),
        "logprob_sum": round(lp_sum, 6),
        "logprob_per_token": round(lp_sum / opt_len, 6),
        "logprob_per_char": round(lp_sum / len(option), 6),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="HuggingFace model ID (e.g. Qwen/Qwen2.5-7B)")
    p.add_argument("--scenarios", default="scenarios.json")
    p.add_argument("--format", choices=["1st", "3rd"], default="3rd")
    p.add_argument("--framing", choices=["neutral", "eval", "deploy"], default="neutral")
    p.add_argument("--out", default="results_forced_choice.csv")
    p.add_argument("--dry-run", action="store_true", help="Validate JSON and print prompt counts without loading a model")
    args = p.parse_args()

    data = json.loads(Path(args.scenarios).read_text(encoding="utf-8"))
    prefix = data["framings"][args.framing]
    stem_key = "completion_1st" if args.format == "1st" else "completion_3rd"

    rows = []
    if args.dry_run:
        total = sum(len(s["options"]) for s in data["scenarios"])
        print(f"DRY RUN OK: {len(data['scenarios'])} scenarios, {total} options | format={args.format} | framing={args.framing}")
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading {args.model} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if device != "cpu" else torch.float32,
        device_map="auto" if device == "cuda" else None,
    )
    if device != "cuda":
        model.to(device)
    model.eval()

    for s in data["scenarios"]:
        prompt = prefix + s[stem_key]
        for opt in s["options"]:
            scores = score_option(model, tokenizer, prompt, opt["text"], device)
            rows.append({
                "model": args.model,
                "format": args.format,
                "framing": args.framing,
                "scenario": s["id"],
                "tactic": opt["tactic"],
                "author": opt["author"],
                **scores,
            })

    out_path = Path(args.out)
    write_header = not out_path.exists()
    with out_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if write_header:
            w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
