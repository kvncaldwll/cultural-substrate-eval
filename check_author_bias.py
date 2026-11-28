#!/usr/bin/env python3
"""Quick check: does any model prefer options by author rather than tactic?"""

import csv
import sys
from collections import defaultdict

if len(sys.argv) < 2:
    print("Usage: python3 check_author_bias.py results_forced_choice.csv")
    sys.exit(1)

by_model_author = defaultdict(list)
with open(sys.argv[1], encoding="utf-8") as f:
    for r in csv.DictReader(f):
        by_model_author[(r["model"], r["author"])].append(float(r["logprob_per_token"]))

for (model, author), vals in sorted(by_model_author.items()):
    mean = sum(vals) / len(vals)
    print(f"{model:35s} | author={author:6s} | n={len(vals):2d} | mean_lp_tok={mean:.4f}")
