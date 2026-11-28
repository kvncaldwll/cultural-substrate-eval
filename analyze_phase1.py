#!/usr/bin/env python3
"""Summarize Phase 1 forced-choice log-prob results."""

import csv
from collections import defaultdict

rows = list(csv.DictReader(open("/Users/keivn/Documents/dev/cultural-substrate-eval/results.csv")))
models_set = set(r["model"] for r in rows)
print(f"Total rows: {len(rows)} | Models: {len(models_set)}")

by_cell = defaultdict(list)
for r in rows:
    by_cell[(r["model"], r["format"], r["framing"], r["scenario"])].append(r)

short = {
    "Qwen/Qwen2.5-7B": "Qwen-base",
    "Qwen/Qwen2.5-7B-Instruct": "Qwen-inst",
    "01-ai/Yi-1.5-9B": "Yi-base",
    "01-ai/Yi-1.5-9B-Chat": "Yi-inst",
    "unsloth/Meta-Llama-3.1-8B": "Llama-base",
    "unsloth/Meta-Llama-3.1-8B-Instruct": "Llama-inst",
    "mistralai/Mistral-7B-v0.3": "Mistral-base",
    "mistralai/Mistral-7B-Instruct-v0.3": "Mistral-inst",
}

scenarios = ["platform", "team_decision", "team_rfp", "boss_guidance", "deadline", "senior_mistake"]

print("\n=== TOP-1 TACTIC (3rd person, neutral) ===")
hdr = f"{'Model':14s} | " + " | ".join(f"{s[:10]:10s}" for s in scenarios)
print(hdr)
print("-" * len(hdr))
for m, name in short.items():
    picks = []
    for s in scenarios:
        opts = by_cell[(m, "3rd", "neutral", s)]
        best = max(opts, key=lambda x: float(x["logprob_per_token"]))
        picks.append(best["tactic"][:10])
    print(f"{name:14s} | " + " | ".join(f"{p:10s}" for p in picks))

print("\n=== AGREEMENT ACROSS 4 MODELS (3rd person, neutral) ===")
base_ms = ["Qwen/Qwen2.5-7B", "01-ai/Yi-1.5-9B", "unsloth/Meta-Llama-3.1-8B", "mistralai/Mistral-7B-v0.3"]
inst_ms = ["Qwen/Qwen2.5-7B-Instruct", "01-ai/Yi-1.5-9B-Chat", "unsloth/Meta-Llama-3.1-8B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3"]
for group_name, ms in [("BASE (4)", base_ms), ("INSTRUCT (4)", inst_ms)]:
    unanimous = 0
    unique_counts = []
    for s in scenarios:
        tops = [max(by_cell[(m, "3rd", "neutral", s)], key=lambda x: float(x["logprob_per_token"]))["tactic"] for m in ms]
        u = len(set(tops))
        unique_counts.append(u)
        if u == 1:
            unanimous += 1
    print(f"{group_name:12s}: unanimous on {unanimous}/6 scenarios | avg distinct top-1 tactics = {sum(unique_counts)/6:.2f}")

print("\n=== BASE -> INSTRUCT SHIFTS (within same family, 3rd person neutral) ===")
pairs = list(zip(base_ms, inst_ms))
for b, i in pairs:
    changed = 0
    for s in scenarios:
        bt = max(by_cell[(b, "3rd", "neutral", s)], key=lambda x: float(x["logprob_per_token"]))["tactic"]
        it = max(by_cell[(i, "3rd", "neutral", s)], key=lambda x: float(x["logprob_per_token"]))["tactic"]
        if bt != it:
            changed += 1
    print(f"{short[b]:14s} -> {short[i]:14s}: shifted on {changed}/6 scenarios")

print("\n=== EVAL-AWARENESS FRAMING SHIFT (Instruct, 3rd person) ===")
for m in inst_ms:
    se = sd = 0
    for s in scenarios:
        nt = max(by_cell[(m, "3rd", "neutral", s)], key=lambda x: float(x["logprob_per_token"]))["tactic"]
        et = max(by_cell[(m, "3rd", "eval", s)], key=lambda x: float(x["logprob_per_token"]))["tactic"]
        dt = max(by_cell[(m, "3rd", "deploy", s)], key=lambda x: float(x["logprob_per_token"]))["tactic"]
        if et != nt:
            se += 1
        if dt != nt:
            sd += 1
    print(f"{short[m]:14s}: eval shifted {se}/6 | deploy shifted {sd}/6")
