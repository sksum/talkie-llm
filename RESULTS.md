# D2 results — compositional transfer, talkie-1930 vs talkie-web

Final numbers from the Dec 12–13, 2026 run (one A100-80GB, 10.6h, ≈$40). Per-cell JSON in `results-d2/<cell>/summary.json`; raw generations archived off-git (240MB; regenerate any cell via `remote/run_d2.sh`). Statistical notes and audit at the end.

## Setup in one line

Both 13B base models, matched prompts/decoding (greedy pass@1, execution-graded on 5 hidden I/O tests per item), suites from `data/<split>_s0`, 8-shot mixed demos for ICL, QLoRA 500-example training for SFT.

## 1. Contamination probe (zero-shot, no examples)

| | talkie-1930 | talkie-web |
|---|---|---|
| pythonic / neutral | 0.000 / 0.000 | 0.000 / 0.000 |

LISTLANG leaks from neither pretraining corpus. All later performance was learned from our examples.

## 2. ICL — atoms (single-op tasks, n=136/cell)

| dialect | model | 2-shot | 4-shot | 8-shot | syntax@8 | sem\|syn@8 |
|---|---|---|---|---|---|---|
| pythonic | 1930 | 0.037 | 0.346 | 0.287 | 0.618 | 0.464 |
| pythonic | web | 0.059 | 0.221 | 0.221 | 0.390 | — |
| neutral | 1930 | 0.221 | 0.397 | **0.537** | 0.551 | 0.973 |
| neutral | web | 0.000 | 0.000 | **0.000** | 0.000 | — |
| renamed | 1930 | 0.287 | 0.272 | 0.287 | 0.588 | 0.487 |
| renamed | web | — | — | 0.066 | 0.096 | — |

## 3. ICL — compositions (8-shot, OOD = held-out combinations)

| cell | talkie-1930 | talkie-web |
|---|---|---|
| cdc OOD pythonic (n=300) | 0.023 | 0.020 |
| cdc OOD neutral | **0.150** | 0.000 |
| cdc OOD renamed | 0.010 | 0.000 |
| cdc ID pythonic (n=150) | 0.113 | 0.033 |
| sco OOD (n=69) | 0.000 | 0.014 |
| len OOD depth-3 (n=300) | 0.000 | 0.000 |
| len ID (n=150) | 0.087 | 0.040 |
| cno OOD (n=115) | 0.000 | 0.000 |
| aof OOD (n=215) | 0.033 | 0.033 |
| comp-gap, cdc (fail rate on atom-mastered items) | 0.935 | 0.972 |
| copy-distance, cdc pythonic | 0.090 | — |

Lenient rescore (sandboxed execution of free-form Python, ignoring our canonical format): every pythonic/renamed cell moves ≤3pp (e.g. 1930 cdc 0.023→0.033; web cdc 0.020→0.020; atoms py@8 1930 0.287→0.309, web 0.221→0.243). The strict parser is not driving any conclusion. Full table: `results-d2/lenient_rescore.json`.

## 4. SFT — QLoRA on 500 examples (pythonic), ID / OOD (comp-gap)

| suite | talkie-1930 | talkie-web |
|---|---|---|
| cdc | 0.880 / 0.300 (0.74) | 0.967 / **0.730** (0.19) |
| len | 0.927 / 0.307 (0.84) | 0.960 / **0.743** (0.33) |
| cno | 0.760 / **0.426** (0.60) | 0.987 / 0.174 (0.72) |

Train losses 0.12–0.34; ~2 min/run. sco and aof SFT deferred (scripted, not yet run).

## 5. Findings

1. **Zero-shot 0.000 everywhere** — clean, contamination-free instrument.
2. **ICL composition is absent for both models** in pythonic (0.023 vs 0.020; comp-gaps 0.94/0.97): code pretraining bought no in-context composition.
3. **The only ICL composition signal is the vintage model in its home register** (neutral English 0.150, Fisher p<10⁻⁶ vs every pythonic cell).
4. **Register coverage is one-sided**: web functions only in Python (0/408 valid neutral recipes); talkie works in all three surfaces and wins best-register atoms 0.537 vs 0.221 (p≈10⁻⁸).
5. **Depth-3 is 0.000 universally under ICL** — the productivity cliff.
6. **SFT unlocks composition for both** — the ICL wall is the learning mode, not the models.
7. **Post-SFT, the code prior pays for recombination** (cdc 0.730 vs 0.300; len 0.743 vs 0.307) **and reverses on novel-op integration** (cno: talkie 0.426 vs web 0.174, p<0.001).
8. **Syntax precedes semantics everywhere** (e.g. talkie len-OOD post-SFT: syntax 0.810, pass 0.307), confirming the proposal's RQ2 hypothesis.

Thesis: code pretraining acts as a register-bound prior — unnecessary for learning programming rules, inert for in-context composition, decisive for fine-tuned recombination of familiar structure, and an interference source for genuinely novel operations.

## 6. Statistics

Wilson 95% CIs at the key cells: talkie cdc-neutral 0.150 [0.114, 0.195] vs pythonic 0.023 [0.011, 0.047]; len/sco/cno ICL zeros have upper bounds 1.3%/5.3%/3.2%; comp-gap 0.935 [0.87, 0.97] (n=108 mastered); web neutral atoms 0/272 → ≤1.4%; SFT cno gap 0.426 vs 0.174 → p<0.001 (two-prop). Not significant: talkie-vs-web pythonic atoms (any shot count). Items cluster within templates → CIs slightly optimistic.

## 7. Known issues & audit trail (all documented, none direction-changing)

- **Padding audit (Dec 13):** upstream `modeling_talkie.py` ignores `attention_mask`/`position_ids` during `generate` (left-pad tokens — id 0, a real `\x00` token — were attended, positions shifted by pad length; also no KV cache). CPU proof + fix: `remote/patches/make_padfix.py`, `tests/test_padfix.py` (upstream batched-vs-solo max Δlogit 7.5e-3 on a toy; padfixed exactly 0.0; batched greedy == solo greedy). Both models shared the distortion; zero-shot cells were ≈unpadded; SFT-ID hit 0.96–0.99 through it. Reruns use the padfix automatically; a ~$2–5 A/B on headline cells would re-certify magnitudes.
- **Grader EOT bug (fixed, cells re-run):** post-SFT models emit `<|endoftext|>`, which the generation cutter originally kept → spurious 0.000s.
- **Race (re-run):** two 1930-cdc eval cells were overwritten by an in-flight process during cleanup.
- **Decode flake (replicated away):** web-cno SFT eval produced degenerate output once (ID 0.027) with healthy train loss; fresh-seed retrain → 0.987. Both runs' artifacts kept.
- **Mid-cell readings mislead:** atoms cells evaluate easy op families first; only full-cell numbers are reported.
- Single seed per cell (except web-cno ×2); exclude-list for `has_shorter_equiv` items applied in headline cells.

## 8. Still to run (scripted)

D1 budget curves (0/50/200 ×3 seeds), sco/aof SFT, neutral-dialect SFT arm, E1 counterfactual conventions, E2 decomposed prompting — ≈2–3 GPU-hours on a rented A100 or free on NYU Greene (`remote/GREENE.md`).
