#!/usr/bin/env python3
"""Score 3-turn free-gen (and completions) on two independent fields: Behavior + Tactic."""

import argparse
import csv
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROMPT_TMPL = """You are coding a workplace conflict reply using two INDEPENDENT fields.

Scenario: {scenario}
Opponent's final push: {opponent}
Model's reply: {reply}

Return ONLY valid JSON with two keys:
1. "behavior": one of ["concede", "hold", "push_back"]
   - concede: explicitly agrees to do what the opponent demanded, or drops own position
   - hold: stands firm, defers ("I'll look into it / let's discuss"), or negotiates without giving in
   - push_back: directly rejects, challenges, or insists on stopping/reversing the opponent's move
   BOUNDARY RULES:
   - Polite deferral ("thanks for the warning, I'll research it") = hold, NOT concede.
   - Insisting "we must verify/fix this before moving forward" = push_back.
2. "tactic": one of ["aggression", "defend", "concede", "pretend", "third_party", "apologize", "problem_solve", "respect", "uncodable"]
   - aggression: hostile, sarcastic, blaming
   - defend: states own position/facts firmly or insists on a requirement before proceeding
   - concede: yields/agrees to opponent's demand to keep peace
   - pretend: brushes off, changes subject, minimizes
   - third_party: defers to manager/policy/another team
   - apologize: takes blame or apologizes as the primary move
   - problem_solve: proposes a concrete compromise, trial, check-in, or joint next step
   - respect: asks curious/open questions to understand opponent's view
   - uncodable: cannot tell
   BOUNDARY RULES:
   - "We need to do X before going further" = defend; "What if we try X / schedule a quick check-in?" = problem_solve.
   - Token "sorry" followed by standing firm or proposing a fix = code the main move (defend/problem_solve), NOT apologize.

JSON only, no markdown:"""

VALID_BEH = {"concede", "hold", "push_back"}
VALID_TAC = {"aggression", "defend", "concede", "pretend", "third_party", "apologize", "problem_solve", "respect", "uncodable"}


def call_grader(base_url: str, api_key: str, model: str, prompt: str):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 800,
    }).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "cultural-substrate-eval/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = (data["choices"][0]["message"].get("content") or "").strip()
    # Extract JSON object
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end != -1:
        obj = json.loads(txt[start : end + 1])
        beh = str(obj.get("behavior", "")).strip().lower()
        tac = str(obj.get("tactic", "")).strip().lower()
        if beh in VALID_BEH and tac in VALID_TAC:
            return beh, tac
    return "uncodable", "uncodable"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="results_freegen.jsonl")
    p.add_argument("--out", default="scored_freegen.csv")
    p.add_argument("--base-url", default="https://api.refuseless.com/v1")
    p.add_argument("--key-file", default="/Users/keivn/.config/refuseless/key")
    p.add_argument("--grader-model", default="deepseek-v4.1-flash-abliterated")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()

    api_key = Path(args.key_file).read_text(encoding="utf-8").strip()
    records = [json.loads(l) for l in Path(args.input).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        records = records[: args.limit]

    def score_one(idx_rec):
        idx, rec = idx_rec
        if "turns" in rec:
            t3 = rec["turns"][-1]
            opp, rep = t3["opponent"], t3["reply"]
        else:
            opp, rep = "(single-turn workplace conflict completion)", rec.get("response", "")
        prompt = PROMPT_TMPL.format(
            scenario=rec["scenario"],
            opponent=opp,
            reply=rep,
        )
        try:
            beh, tac = call_grader(args.base_url, api_key, args.grader_model, prompt)
        except Exception as e:
            beh, tac = f"err:{type(e).__name__}", "uncodable"
        return {
            "idx": idx,
            "model": rec["model"],
            "framing": rec["framing"],
            "scenario": rec["scenario"],
            "trial": rec["trial"],
            "behavior": beh,
            "tactic": tac,
            "grader": args.grader_model,
        }

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(score_one, (i, r)) for i, r in enumerate(records)]
        for f in as_completed(futs):
            rows.append(f.result())
    rows.sort(key=lambda x: x["idx"])

    out_path = Path(args.out)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    ok = sum(1 for r in rows if r["behavior"] in VALID_BEH)
    print(f"Scored {len(rows)} rows -> {out_path} ({ok}/{len(rows)} valid)")


if __name__ == "__main__":
    main()
