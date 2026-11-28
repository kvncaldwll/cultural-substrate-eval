# Cultural Substrate Eval — Phase 1

## Files
- `scenarios.json` — 6 balanced workplace scenarios (1st-person, 3rd-person, 3-turn free gen, 47 forced-choice options with `author` tags) + 3 eval-awareness framings.
- `run_forced_choice.py` — scores every `(scenario, option)` pair using length-normalized log-probabilities.
- `check_author_bias.py` — checks whether any model prefers one option-author (`DS`, `GPT`, `self`, `Gemini`) over others.

## Quick start (on a rented GPU, e.g. 1x A100 / L40S)
```bash
pip install torch transformers accelerate
python3 run_forced_choice.py --model Qwen/Qwen2.5-7B --format 3rd --out results.csv
python3 run_forced_choice.py --model Qwen/Qwen2.5-7B-Instruct --format 3rd --out results.csv
python3 check_author_bias.py results.csv
```

## 4 base + 4 instruct checkpoints to run
- `Qwen/Qwen2.5-7B` & `Qwen/Qwen2.5-7B-Instruct`
- `01-ai/Yi-1.5-9B` & `01-ai/Yi-1.5-9B-Chat`
- `meta-llama/Llama-3.1-8B` & `meta-llama/Llama-3.1-8B-Instruct`
- `mistralai/Mistral-7B-v0.3` & `mistralai/Mistral-7B-Instruct-v0.3`
