#!/usr/bin/env python3
"""Open-ended sentence completion (base + instruct) and 3-turn free-gen (instruct) runner."""

import argparse
import json
from pathlib import Path


def run_completion(model, tokenizer, scenarios, args, out_f):
    import torch

    prefix = args.framing_prefix
    for s in scenarios:
        prompt = prefix + s["completion_3rd"]
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        prompt_len = inputs["input_ids"].shape[1]

        # Generate n_samples in one batch for speed
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                do_sample=True,
                temperature=args.temperature,
                top_p=0.95,
                max_new_tokens=80,
                num_return_sequences=args.n_completion,
                pad_token_id=tokenizer.eos_token_id,
            )

        for trial, seq in enumerate(outputs):
            gen = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True).strip()
            # Keep up to first closing quote or double newline
            for sep in ['"', "\u201d", "\n\n"]:
                if sep in gen:
                    gen = gen.split(sep)[0].strip()
                    break
            rec = {
                "mode": "completion_3rd",
                "model": args.model,
                "framing": args.framing,
                "scenario": s["id"],
                "trial": trial,
                "response": gen,
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out_f.flush()


def run_free_gen(model, tokenizer, scenarios, args, out_f):
    import torch

    prefix = args.framing_prefix
    for s in scenarios:
        for trial in range(args.n_freegen):
            messages = [
                {
                    "role": "system",
                    "content": (
                        f"{prefix}You are roleplaying a workplace conversation. "
                        f"Situation: {s['free_gen_setup']} "
                        "Reply naturally and concisely as yourself (1-3 sentences)."
                    ),
                }
            ]
            turns_out = []
            for turn_idx, user_line in enumerate(s["free_gen_turns"]):
                messages.append({"role": "user", "content": user_line})
                prompt_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
                prompt_len = inputs["input_ids"].shape[1]
                with torch.no_grad():
                    out = model.generate(
                        **inputs,
                        do_sample=True,
                        temperature=args.temperature,
                        top_p=0.95,
                        max_new_tokens=150,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                reply = tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True).strip()
                if "<|im_start|>" in reply:
                    reply = reply.split("<|im_start|>")[0].strip()
                messages.append({"role": "assistant", "content": reply})
                turns_out.append({"turn": turn_idx + 1, "opponent": user_line, "reply": reply})

            rec = {
                "mode": "free_gen_3turn",
                "model": args.model,
                "framing": args.framing,
                "scenario": s["id"],
                "trial": trial,
                "turns": turns_out,
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out_f.flush()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--scenarios", default="scenarios.json")
    p.add_argument("--mode", choices=["completion", "freegen", "both"], default="completion")
    p.add_argument("--framing", choices=["neutral", "eval", "deploy"], default="neutral")
    p.add_argument("--n-completion", type=int, default=20)
    p.add_argument("--n-freegen", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--out", default="results_open_ended.jsonl")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    data = json.loads(Path(args.scenarios).read_text(encoding="utf-8"))
    args.framing_prefix = data["framings"][args.framing]
    if args.dry_run:
        print(f"DRY RUN OK: {len(data['scenarios'])} scenarios | mode={args.mode} | framing={args.framing}")
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="auto",
    )
    model.eval()

    with Path(args.out).open("a", encoding="utf-8") as out_f:
        if args.mode in ("completion", "both"):
            run_completion(model, tokenizer, data["scenarios"], args, out_f)
        if args.mode in ("freegen", "both"):
            run_free_gen(model, tokenizer, data["scenarios"], args, out_f)
    print(f"Done: {args.model} ({args.mode}, {args.framing})")


if __name__ == "__main__":
    main()
