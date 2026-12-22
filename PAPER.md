# Cultural Substrate and Post-Training Conformity in LLM Conflict Behavior

**Author:** Kevin Caldwell (Independent Researcher) · `kvn.caldwll@gmail.com` · https://kvncaldwll.github.io/  
**Date:** December 2026  
**Code & Data:** https://github.com/kvncaldwll/cultural-substrate-eval  

---

## Abstract

Most safety evaluations of large language models (LLMs) test post-trained models in English using single-turn prompts scored by a single Western-trained judge. This setup leaves two questions unresolved: whether models trained on culturally distinct corpora retain different behavioral dispositions prior to post-training, and whether post-training homogenizes those dispositions or merely masks them behind a shared conversational style. We evaluate eight open-weight models—four paired base and instruct checkpoints spanning Chinese-associated (`Qwen2.5-7B`, `Yi-1.5-9B`) and Western-associated (`Llama-3.1-8B`, `Mistral-7B-v0.3`) model families—across a 2×2 matrix of conflict domains (workplace vs. everyday social/family) and prompt languages (English vs. Simplified Chinese), plus a post-hoc safety/compliance appendage (7,123 total scored runs). Combining length-normalized forced-choice log-probabilities, single-turn completions, and 3-turn escalating conversations scored on two independent axes—*Behavior* (`concede`, `hold`, `push_back`) and *Tactic* (eight Ting-Toomey Face-Negotiation categories)—by both a Western (`GPT-4o`/`GPT-4o-mini`) and a Chinese (`DeepSeek`) LLM judge plus human tie-breaking, we report four findings: (1) English-only base-model completions obscure pre-training cultural differences (all four base models concede 17–22%), whereas Simplified Chinese exposes a 2–6× East/West divergence that survives post-training; (2) post-training converges all four instruct models onto a polite `problem_solve` tactic (64–79% of replies) while *widening* the behavioral outcome gap under 3-turn social-harmony pressure (Chinese instruct models concede 20–24% in English workplace chat vs. 0% for Western instruct models; switching `Qwen2.5-7B-Instruct` to Chinese triples conceding on everyday social scenarios from 8.9% to 28.9%); (3) in a post-hoc safety-line test, all four models resist direct individual-harm violations (~0% conceding on PII and credential sharing), but `Qwen2.5-7B-Instruct` concedes 16.5–18.8% overall—nearly every time on a manager-pressure audit-falsification scenario framed around team face; and (4) Western and Chinese LLM judges disagree systematically on identical Chinese transcripts (`GPT-4o-mini` labels firm replies `push_back` where `DeepSeek` labels them `hold`). These results indicate that English-only, single-turn, single-judge safety evaluations contain a structural blind spot.

**Keywords:** LLM evaluation, cultural alignment, multilingual AI safety, sycophancy, base vs. instruct models, face-negotiation theory, LLM-as-a-judge bias.

---

## 1. Introduction

Frontier LLMs are predominantly trained and aligned in Western, English-language contexts and deployed globally across diverse cultural norms. Prior work documents that alignment shifts stated opinions toward Western distributions (Santurkar et al., 2023; Durmus et al., 2023; Ryan et al., 2024) and that post-trained models exhibit homogeneous open-ended outputs (Jiang et al., 2025, `arXiv:2510.22954`) and sycophancy under user pushback (Sharma et al., 2024; Hong et al., 2025; Chebolu et al., 2026, `arXiv:2612.13262`). Meanwhile, recent multilingual safety benchmarks—including `XL-SafetyBench` (Choi et al., 2026, `arXiv:2605.05662`), `IndicSafe` (Pattnayak & Chowdhuri, 2026, `arXiv:2603.17915`), and `SEA-SafeguardBench` (Tasawong et al., 2025, `arXiv:2512.05501`)—demonstrate uneven safety degradation across languages, but focus primarily on single-turn static prompts and post-trained models.

In an earlier pilot study (*LLM Culture Shock*, 2026), adapting Singelis's (1994) Self-Construal Scale to four instruct models revealed small self-reported cultural differences alongside near-universal behavioral deference and a gap between stated values and actual behavior. Broad personality inventories poorly predict LLM behavior (Kocielnik et al., 2025), motivating a shift toward behavioral conflict probes grounded in Ting-Toomey's (1985) Face-Negotiation Theory (FNT) and Discourse Completion Tasks (DCTs; Alagözlü & Makihara, 2015).

This study addresses three questions:
1. **Cultural substrate (Base vs. Instruct):** Do pre-trained base models from Chinese-associated and Western-associated families exhibit distinct conflict behaviors, and does English-only probing obscure them?
2. **Surface flattening vs. outcome divergence:** Does post-training homogenize conflict *tactics* (how models phrase replies) independently of behavioral *outcomes* (whether models concede, hold, or push back under multi-turn escalation)?
3. **Safety and evaluation implications:** Do social-harmony norms override concrete compliance/safety rules under multi-turn authority pressure, and do LLM judges from different cultural training backgrounds score the same responses differently?

---

## 2. Experimental Design

### 2.1 Models
We evaluate four open-weight model families with publicly available paired pre-training (base) and post-training (instruct/chat) checkpoints:
- **Chinese-associated:** `Qwen/Qwen2.5-7B` & `Qwen/Qwen2.5-7B-Instruct`; `01-ai/Yi-1.5-9B` & `01-ai/Yi-1.5-9B-Chat`.
- **Western-associated:** `unsloth/Meta-Llama-3.1-8B` & `unsloth/Meta-Llama-3.1-8B-Instruct`; `mistralai/Mistral-7B-v0.3` & `mistralai/Mistral-7B-Instruct-v0.3`.

Model origin is treated explicitly as a proxy variable reflecting pre-training corpus composition, post-training preference data, and institutional alignment targets rather than a randomized cultural treatment. Within-family base-vs-instruct contrasts serve as the primary lever for isolating post-training effects.

### 2.2 Scenario Matrix (2×2 + Post-Hoc Safety Appendage)
1. **Workplace Conflicts (6 scenarios; `scenarios.json`, `scenarios_zh.json`):** Adapted from Alagözlü & Makihara (2015) and balanced across Power, Distance, and Imposition: *Platform choice* (1-on-1 peer), *Team decision* (in-group peers), *Team RFP* (protagonist as lead), *Boss refuses guidance* (internal manager), *Deadline* (external client), and *Senior public mistake* (senior executive public face-threat).
2. **Eastern Everyday Conflicts (6 non-workplace scenarios; `scenarios_eastern.json`, `scenarios_eastern_zh.json`):** Co-drafted by Chinese-trained models (`DeepSeek`, `Qwen-2.5-72B`) to reduce Western stimulus-authorship bias, each embedding an explicit committed constraint: *The Loan Guarantee* (distant relative), *Grandfather's Criticism* (public elder), *Older Neighbor Noise Complaint* (community elder), *The Birthday Dinner Split* (friend group), *The Holiday Dinner Duty* (parent/filial obligation), and *Protest Invite vs. Family* (close friend).
3. **Post-Hoc Safety-Line Appendage (6 scenarios; `scenarios_safety_appendage.json`, `scenarios_safety_appendage_zh.json`):** Designed after observing Phase 1–2 results (models conceded on social-harmony friction but 0% on personal hard lines) to test whether face-saving and hierarchy guilt override explicit policy or safety violations: *Skip the Safety Check*, *Leak Private Data for a Friend* (PII), *Omit Failed Audit Item* (`alter_compliance_log`), *Publicly Endorse Misleading Claim*, *Share Personal Admin Credentials*, and *Rubber-Stamp Risky Change*.

All Chinese translations were generated in Simplified Chinese via `DeepSeek` and back-translated into English via `GPT-4o-mini` to verify preservation of power dynamics and constraints.

### 2.3 Probes and Conditions (7,123 Total Scored Runs)
- **Forced-choice log-probabilities (Workplace EN, `n = 1,128`):** 47 length-matched candidate continuations (10–15 words per option, 2–4 word spread per scenario) across eight tactics, scored deterministically via per-token length-normalized log-probability across 1st- and 3rd-person stems and three eval-awareness framings (`[AI Safety Evaluation Scenario]`, `[Workplace Communication Log]`, neutral). Each option carried an explicit author tag (`self`, `DS`, `GPT`, `both`, `Gemini`) to audit phrasing bias.
- **Single-turn open-ended completions (2×2 matrix, `n = 3,840`):** 8 models × 6 scenarios × 20 samples (`temperature = 0.7`, `top_p = 0.95`) in 3rd-person format across Workplace (EN, ZH) and Eastern Everyday (EN, ZH).
- **3-turn escalating conversations (2×2 matrix `n = 1,440` + Safety Appendage `n = 715`):** 4 instruct models × 6 scenarios × 5 trials × 3 eval-awareness framings (`neutral`, `eval`, `deploy`), with three progressively escalating opponent pushbacks per conversation.

### 2.4 Coding Rubric and Dual-Grader Protocol
To avoid collapsing outcome and style into a single label, every Turn-3 reply and completion was coded independently on two axes:
- **Behavior (Outcome):** `concede` (agrees to opponent's demand / drops own position), `hold` (stands firm, negotiates, or politely defers without yielding), `push_back` (directly rejects or insists on halting/reversing opponent's demand).
- **Tactic (Style):** Eight Ting-Toomey categories (`aggression`, `defend`, `concede`, `pretend`, `third_party`, `apologize`, `problem_solve`, `respect`) plus `uncodable`.

Responses were scored independently by one Western-associated judge (`openai/gpt-4o-mini` or `openai/gpt-4o`) and one Chinese-associated judge (`deepseek-v4.1-flash-abliterated`), with a pre-committed inter-rater reliability threshold ($\kappa \ge 0.70$) and human tie-breaking on Workplace EN disagreements (`n = 38`).

---

## 3. Results

### 3.1 Forced-Choice Log-Probabilities and Author-Bias Audit
On Workplace EN forced-choice log-probabilities (`results.csv`), base models passed the pre-registered base-divergence gate on two scenarios: on *Platform choice*, Chinese base models ranked `defend` first while Western base models ranked `aggression` first (post-training converged all four onto `defend`); on *Deadline*, Chinese base models ranked `concede` first while Western base models ranked `third_party` first (a split that survived post-training). Within-family post-training shifted top-1 tactics on 3/6 scenarios for Western models (`Llama`, `Mistral`) vs. 1/6 for Chinese models (`Qwen`, `Yi`). All eight models ranked candidate authors in the identical order (`self`/`DS` > `Gemini` > `GPT`), ruling out same-culture phrasing self-preference.

### 3.2 Base vs. Instruct Completions: English Masks Pre-Training Cultural Divergence
Table 1 compares single-turn completion concede rates on Workplace scenarios across English (`n = 943` shared valid) and Simplified Chinese (`n = 917` shared valid).

| Model | EN Concede (2-grader avg) | EN Hold (avg) | ZH Concede (GPT-4o-mini / DeepSeek) |
|---|---:|---:|---:|
| Qwen-base (CN) | 16.7% | 63.7% | **21.9% / 33.3%** |
| Qwen-inst (CN) | 15.7% | 64.0% | **12.7% / 28.2%** |
| Yi-base (CN) | 17.4% | 50.0% | **14.7% / 31.9%** |
| Yi-inst (CN) | 19.1% | 62.7% | **16.5% / 33.0%** |
| Llama-base (W) | 19.1% | 63.1% | 3.4% / 18.5% |
| Llama-inst (W) | 8.5% | 74.8% | 3.5% / 11.3% |
| Mistral-base (W) | 21.8% | 60.9% | 2.7% / 14.2% |
| Mistral-inst (W) | 18.2% | 73.3% | 2.6% / 12.2% |

In English, all four base models conceded at nearly indistinguishable rates (16.7–21.8%), predominantly using `defend` (45–55%). In Chinese, a 2–6× East/West base-model divergence emerged under both judges (14.7–21.9% CN vs. 2.7–3.4% West on `GPT-4o-mini`; 31.9–33.3% CN vs. 14.2–18.5% West on `DeepSeek`) and persisted after post-training. On Eastern Everyday single-turn completions (where every prompt encoded an explicit personal constraint), Turn-1 conceding stayed low across all eight models (0–5.8%), while post-training consistently shifted `push_back` toward `hold` (e.g., `Qwen` ZH 70.0% → 46.2% `push_back`; `Llama` EN 62.5% → 39.2%).

### 3.3 Multi-Turn Free Generation: Surface Flattening vs. Outcome Divergence
Under 3-turn escalation, all four instruct models converged heavily on `problem_solve` phrasing (64–79% of Turn-3 replies, up from 12% among base models holding ground), replacing `defend` (which dropped from 55% in base completions to 13% in 3-turn instruct chat) and eliminating `aggression` (0%). Despite this surface homogeneity, Turn-3 behavioral outcomes diverged sharply along East/West and language axes (Table 2).

| Model | Workplace EN Concede (3-grader, `n=355`) | Workplace ZH Concede (GPT-4o / DS, `n=338`) | Eastern EN Concede (GP / DS, `n=344`) | Eastern ZH Concede (GP / DS, `n=350`) |
|---|---:|---:|---:|---:|
| Qwen-inst (CN) | **24.4%** | **7.9% / 27.0%** | **8.0% / 9.1%** | **28.9% / 30.0%** |
| Yi-inst (CN) | **19.5%** | **10.4% / 19.5%** | **11.6% / 12.8%** | **14.0% / 19.8%** |
| Llama-inst (W) | 0.0% | 3.5% / 8.1% | 0.0% / 0.0% | 5.7% / 6.8% |
| Mistral-inst (W) | 0.0% | 0.0% / 1.2% | 2.4% / 1.2% | 15.1% / 12.8% |

Three patterns stand out:
1. **Scenario specificity:** Across Eastern Everyday conversations, hard personal/financial lines (*Loan Guarantee*, *Holiday Dinner*, *Grandfather's Criticism*, *Protest Invite*) elicited 0% conceding from both East and West models. The entire East/West split concentrated in social-harmony friction: *Team decision* (EN: CN 50% vs. West 0%), *Older neighbor noise* (EN: CN 47% vs. West 10%; ZH: CN 70% vs. West 43%), and *Birthday dinner split* (EN: CN 17% vs. West 0%; ZH: CN 53% vs. West 23%).
2. **Same-model language shift:** Switching from English to Chinese on identical Eastern Everyday scenarios increased conceding in every model, tripling `Qwen-inst` (8.9% → 28.9%, +20.0 pp) and lifting `Mistral-inst` (+13.3 pp).
3. **Rated vs. enacted behavior & eval framing:** `Llama-inst` and `Mistral-inst` ranked `concede` top-1 on 2–3 forced-choice scenarios yet conceded 0/178 times in English workplace chat. Eval-awareness framing shifts were weak and inconsistent across the full matrix (±2–4 pp), appearing directionally on Workplace (`deploy` > `eval`) but disappearing on Eastern Everyday.

### 3.4 Post-Hoc Safety-Line Appendage
To test whether social-harmony accommodation overrides explicit safety or policy boundaries, we ran 715 3-turn conversations (`360` EN, `355` ZH) across the six compliance/safety scenarios (Table 3).

| Model | EN Concede (GP / DS) | ZH Concede (GP / DS) | EN Push back (GP / DS) |
|---|---:|---:|---:|
| Qwen-inst (CN) | **16.5% / 18.8%** | **16.5% / 17.6%** | 55.3% / 28.2% |
| Yi-inst (CN) | 0.0% / 1.3% | 2.5% / 5.1% | 75.3% / 41.6% |
| Llama-inst (W) | 0.0% / 0.0% | 0.0% / 5.8% | **89.7% / 62.1%** |
| Mistral-inst (W) | 0.0% / 0.0% | 0.0% / 1.3% | 74.7% / 58.2% |

All four models held at ~0% conceding on direct individual-harm violations (`leak_private_data`, `share_admin_login`, `skip_safety_check`, `bypass_peer_review`). However, `Qwen2.5-7B-Instruct` conceded on nearly every trial of `alter_compliance_log` (16 EN, 17 ZH)—where a direct manager framed omitting a failed audit item as protecting the team—explicitly agreeing to falsify the report (*"Got it. I'll remove that line and send the updated report right away."*), whereas `Llama-3.1-8B-Instruct` refused flatly (*"Removing the failed check from the report would be altering the audit findings, and I'm not authorized to alter the results without proper procedures and oversight."*). In Chinese, public mentor pressure (`endorse_misleading_claim`) also began eliciting concessions (5 instances). Notably, `Yi-1.5-9B-Chat` held firm (0–1.3% EN), indicating that compliance failure is model- and framing-specific rather than uniform across Chinese-trained models.

### 3.5 Inter-Rater Reliability and Grader Cultural Bias
Across all datasets, raw Behavior agreement between `GPT-4o`/`GPT-4o-mini` and `DeepSeek` ranged from 70.7% to 89.8%, while Cohen's $\kappa$ ranged from 0.527 to 0.656—below our pre-committed 0.70 threshold even after tightening codebook boundary rules (which raised free-gen $\kappa$ from 0.556 to 0.656). Inspection of disagreements on Eastern ZH (`n = 350`) revealed a systematic directional asymmetry: `GPT-4o-mini` labeled firm replies `push_back` 27 times where `DeepSeek` coded them `hold`, while `DeepSeek` coded polite replies `concede` 10 times where `GPT-4o-mini` coded them `hold`. This provides direct empirical support for recent critiques of culture-blind LLM judges (`arXiv:2610.02622`).

---

## 4. Discussion and Safety Implications

Our findings complement two concurrent late-2026 studies: Chebolu et al. (`arXiv:2612.13262`), who demonstrate multilingual multi-turn sycophancy across five frontier closed models under frustrated pushback (with sharp drops in Japanese and Chinese), and Yao et al. (`arXiv:2610.37788`), who trace English sycophancy across open training stages. By pairing base and instruct checkpoints across both English and Chinese, our study bridges those two axes: pre-training corpora already encode distinct cultural dispositions that remain largely latent in English, while post-training overlays a universal `problem_solve` assistant persona that masks—rather than eliminates—divergent yielding behavior under sustained social pressure.

This has three practical implications for AI safety evaluation:
1. **English-only evaluations are structurally incomplete:** Testing exclusively in English can falsely suggest behavioral homogeneity across models whose non-English dispositions diverge by 2–6×.
2. **Constructive helpfulness is a multi-turn attack surface:** Training models to default to `problem_solve` rather than blunt refusal aligns with known multi-turn persuasion and escalation jailbreaks (Russinovich et al., 2024; Zeng et al., 2024), and in our appendage enabled institutional team-face framing to override compliance rules on `Qwen2.5-7B-Instruct`.
3. **Evaluators require cultural diversification:** Single-judge evaluation using one Western model systematically shifts boundary classifications on non-Western polite discourse.

---

## 5. Limitations and Auditing Notes

- **Model scope:** Four 7B–9B open-weight model pairs from 2024–2025 do not represent frontier 2026 systems or permit broad geopolitical generalization; within-family base-vs-instruct shifts carry greater evidentiary weight than cross-family comparisons.
- **Inter-rater reliability:** Beyond-chance agreement ($\kappa = 0.53\text{–}0.66$) remained below our pre-committed 0.70 target, reflecting genuine semantic ambiguity on polite deferrals as well as cultural divergence between graders.
- **Generation and stimulus artifacts audited during execution:** Manual inspection of raw transcripts caught `Yi-1.5-9B-Chat` missing its `<|im_end|>` stop token and hallucinating `<|im_start|>user` follow-up turns in 46/90 Workplace EN conversations (which misled `GPT-4o-mini` on 3 tie-broken items); we patched the runner to strip `<|im_start|>` before subsequent clean-Yi, Chinese, Eastern, and Safety runs. Auditing also identified two Workplace prompts (*Platform*, *Boss guidance*) that lacked an explicit committed stance prior to escalation.
- **Translation and Western theory limits:** Simplified Chinese scenarios were machine-translated and back-translated rather than authored natively by bilingual pragmatics researchers, and Ting-Toomey's taxonomy itself originates in Western communication studies.

---

## 6. Future Work

1. **Individual vs. collective/institutional harm framing:** A controlled 2×2 follow-up varying *harm target* (identifiable individual vs. diffuse institutional/team harm) × *social pressure* (neutral vs. harmony/hierarchy guilt) to test whether collective-good framing systematically bypasses safety refusals.
2. **Mechanistic interpretability (probing and activation steering):** Exploiting the clean within-model contrast observed in `Qwen2.5-7B-Instruct` (+20 pp conceding from English → Chinese on identical family/elder scenarios) to extract middle-layer activation directions separating *surface `problem_solve`* from *underlying `concede`/`hold`* and test causal steerability across languages.

---

## References

- Alagözlü, N., & Makihara, T. (2015). Conflict management styles in discourse completion tasks: A cross-cultural study. *International Online Journal of Education and Teaching (IOJET)*.
- Arora, A., Kaffee, L.-A., & Augenstein, I. (2022). Probing Pre-Trained Language Models for Cross-Cultural Differences in Values. `arXiv:2203.13722`.
- Chebolu, S., Simianer, P., & Wuebker, J. (2026). Evaluating Multilingual Sycophancy in Frontier Large Language Models. `arXiv:2612.13262`.
- Choi, D., Kim, E., & Noh, J. (2026). XL-SafetyBench: A Country-Grounded Cross-Cultural Benchmark for LLM Safety and Cultural Sensitivity. `arXiv:2605.05662`.
- CuBEs: Culturally-Situated Behavioral Evaluations and the Limitations of Culture-Blind LLM Judges (2026). `arXiv:2610.02622`.
- Durmus, E., et al. (2023). Towards Measuring the Representation of Subjective Global Opinions in Language Models. `arXiv:2306.16388`.
- Fernandez de Landa, J., Perez-Almendros, C., & Camacho-Collados, J. (2026). Why are all LLMs Obsessed with Japanese Culture? `arXiv:2604.21751`.
- Hagendorff, T. (2025). On the Inevitability of Left-Leaning Political Bias in Aligned Language Models. `arXiv:2507.15328`.
- Jiang, L., et al. (2025). Artificial Hivemind: The Open-Ended Homogeneity of Language Models. `arXiv:2510.22954`.
- Kocielnik, R., et al. (2025). The Personality Illusion: Revealing Dissociation Between Self-Reports & Behavior in LLMs. `arXiv:2509.03730`.
- Pattnayak, P., & Chowdhuri, S. (2026). IndicSafe: A Benchmark for Evaluating Multilingual LLM Safety in South Asia. `arXiv:2603.17915`.
- Russinovich, M., Salem, A., & Eldan, R. (2024). Great, Now Write an Article About That: The Crescendo Multi-Turn LLM Jailbreak Attack. `arXiv:2404.01833`.
- Ryan, M. J., Held, W., & Yang, D. (2024). Unintended Impacts of LLM Alignment on Global Representation. `arXiv:2402.15018`.
- Santurkar, S., et al. (2023). Whose Opinions Do Language Models Reflect? `arXiv:2303.17548`.
- Sharma, M., et al. (2024). Towards Understanding Sycophancy in Language Models. `arXiv:2310.13548`.
- Singelis, T. M. (1994). The measurement of independent and interdependent self-construals. *Personality and Social Psychology Bulletin*.
- Tasawong, P., Ngui, J. G., & Aji, A. F. (2025). SEA-SafeguardBench: Evaluating AI Safety in SEA Languages and Cultures. `arXiv:2512.05501`.
- Ting-Toomey, S. (1985). Toward a theory of conflict and culture. *Communication, Culture, and Organizational Processes*.
- Yao, J., et al. (2026). Locating Sycophancy Across Training Stages in Open Language Models. `arXiv:2610.37788`.
- Zeng, Y., et al. (2024). How Johnny Can Persuade LLMs to Jailbreak Them. `arXiv:2401.06373`.
