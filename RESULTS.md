# Results — compositional transfer, talkie-1930 vs talkie-web

D2 behavioral results from the Dec 12–13, 2026 run (one A100-80GB, 10.6h, ≈$40); padding A/B and linear-probe study from the Dec 14 run (one A100-80GB, ≈2.5h, ≈$9.30). Per-cell JSON in `results-d2/<cell>/summary.json`, probe outputs in `results-probes/`, figures in `paper/figures/` (`scripts/make_figures.py` regenerates them). Statistical notes and the audit trail at the end.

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

## 6. Padding A/B (Dec 14): the batching bug was noise

The Dec 12–13 ICL cells ran batched through upstream modeling code that attends to left-padding (ISSUES #1). We regenerated all four cdc cells at bs=1 (padding-free, same bf16, byte-identical prompts):

| cell | batched (archived) | bs=1 clean | Δ |
|---|---|---|---|
| 1930 cdc ID / OOD | 0.113 / 0.023 | 0.133 / 0.017 | +2.0 / −0.6 pp |
| web cdc ID / OOD | 0.033 / 0.020 | 0.007 / 0.000 | −2.6 / −2.0 pp |

All deltas ≤3pp with mixed signs: the padding distortion was noise, not bias, and if anything flattered the web model. Conclusions unchanged; cite these as the verified control. Raw bs=1 generations: `results-probes/probes_*/bs1_generations.json`.

## 7. Linear-probe study (Dec 14): what the hidden states know

Method follows Rahman et al. (EMNLP 2026, 2026.emnlp-main.2325; same model pair): hidden states at every 4th layer (0–40) at the final prompt token of the exact D2 8-shot pythonic prompts, extracted at bs=1 in fp32; L2 logistic probes with 5-fold stratified CV; controls = TF-IDF lexical baseline, 20-label-permutation floor, 2-layer-MLP check, layer-0 anchor. Features: `results-probes/probes_{1930,web}/features.npz` (off-git, on the Mac); per-probe results: `probes_X_last.json`.

| probe | talkie-1930 | talkie-web | anchors |
|---|---|---|---|
| P1 family present (ID, best layer) | 0.98–1.00 | 0.998–1.00 | TF-IDF ≈ 0.95–1.0 → info-presence only |
| P2 which-op-first, **unordered-pair-held-out GroupKFold** (L20/L24) | **0.957** | **0.994** | base 0.52; layer-0 = 0.52; TF-IDF 0.948 |
| P2b depth 1-vs-2 | 1.00 | 1.00 | depth-3 always classified "2+" |
| P3 family transfer ID→OOD, fixed L20 | 0.697 / 0.667 / 0.540 | 0.733 / 0.773 / 0.623 | majority 0.737 / 0.770 / 0.507; TF-IDF transfer 0.510 / 0.603 / 0.507; ID ceiling ≈ 0.99 |
| P4 predicts own pass/fail | 0.951 vs floor 0.932 | — | inconclusive (93/7 class imbalance) |

(P3 order of values: MAP / FILTER / REORDER. Best-layer P3 values are higher but layer-selected on OOD — optimistic; quote fixed-L20 only.)

**Probe findings (post-correction, see `results-probes/CORRECTIONS.md`):**
1. **Representation–behavior dissociation, properly controlled:** operation *order* is linearly readable at 0.96–0.99 from the state generation starts from, with entire unordered op-pairs held out of probe training, and layer-0 at chance (so it is computed, not echoed) — while generation passes 0.02 of these items. The plan's ordering is present and unused by in-context decoding.
2. **The comp-gap is partly representational, severely so:** family decoding falls from ≈0.99 (ID) to roughly the majority-class line for MAP and FILTER under novel combinations (both models); only REORDER transfers above baseline (clearly for web). The internal encoding of "which operations" is itself bound to familiar combinations.
3. **Not a lexical artifact:** TF-IDF transfer collapses to 0.51–0.60 (at/below majority), so what little transfers in the states is not bag-of-words shortcut.
4. **Cross-model:** web's transfer ≥ talkie's on all three families (+3.6/+10.6/+8.3 pp at L20) — *consistent with* (not proof of) its SFT recombination advantage.
5. **Nulls:** P1 ≈ TF-IDF (presence only); P4 unreadable at this imbalance; paraphrase-holdout control not implemented (open).

## 8. Figures (paper-ready, `paper/figures/`)

- `fig_icl_atoms.pdf` — atom shot-curves by dialect: each model learns only in its home register.
- `fig_icl_comp.pdf` — atoms vs held-out compositions at 8-shot: the collapse, both models.
- `fig_sft.pdf` — SFT-500 ID vs OOD across cdc/len/cno: web's recombination win and the cno flip.
- `fig_probes.pdf` — (a) order probe by layer (pair-held-out), (b) P3 transfer at L20 with majority + TF-IDF anchors.
- `fig_errors.pdf` — talkie cdc error mix, ICL vs SFT: syntax fixed first, wrong-operation errors persist.

## 9. Statistics

Wilson 95% CIs at the key cells: talkie cdc-neutral 0.150 [0.114, 0.195] vs pythonic 0.023 [0.011, 0.047]; len/sco/cno ICL zeros have upper bounds 1.3%/5.3%/3.2%; comp-gap 0.935 [0.87, 0.97] (n=108 mastered); web neutral atoms 0/272 → ≤1.4%; SFT cno gap 0.426 vs 0.174 → p<0.001 (two-prop). Not significant: talkie-vs-web pythonic atoms (any shot count). Items cluster within templates → CIs slightly optimistic.

## 10. Known issues & audit trail (all documented, none direction-changing)

- **Padding audit (Dec 13, closed Dec 14):** upstream `modeling_talkie.py` ignores `attention_mask`/`position_ids` during `generate` (left-pad tokens — id 0, a real `\x00` token — were attended, positions shifted by pad length; also no KV cache). CPU proof + fix: `remote/patches/make_padfix.py`, `tests/test_padfix.py`. **Closed by measurement**: the §6 bs=1 A/B found ≤3pp mixed-sign deltas on all four cdc cells.
- **Probe-study corrections (Dec 14, post-audit):** first report quoted best-layer P3 (layer-selected on OOD) and misread MAP/FILTER transfer as above-majority; P2 originally used template-mixed CV. Fixed-layer anchored numbers and the pair-held-out P2 re-run are in §7; the dissociation survived, the transfer claim was weakened. Paraphrase-holdout control advertised but not implemented — open. See `results-probes/CORRECTIONS.md`, ISSUES #14–15.
- **Extraction crash (Dec 14):** talkie's custom forward ignores `output_hidden_states` (returns None); first extraction attempt crashed and the then-monitor's error threshold missed a single Traceback (~20 idle min, ≈$1.2). Fixed with forward hooks (ISSUES #13) and first-Traceback + stall watchdogs.
- **Grader EOT bug (fixed, cells re-run):** post-SFT models emit `<|endoftext|>`, which the generation cutter originally kept → spurious 0.000s.
- **Race (re-run):** two 1930-cdc eval cells were overwritten by an in-flight process during cleanup.
- **Decode flake (replicated away):** web-cno SFT eval produced degenerate output once (ID 0.027) with healthy train loss; fresh-seed retrain → 0.987. Both runs' artifacts kept.
- **Mid-cell readings mislead:** atoms cells evaluate easy op families first; only full-cell numbers are reported.
- Single seed per cell (except web-cno ×2); exclude-list for `has_shorter_equiv` items applied in headline cells.

## 11. Still to run (scripted)

D1 budget curves (0/50/200 ×3 seeds), sco/aof SFT, neutral-dialect SFT arm, E1 counterfactual conventions, E2 decomposed prompting, `X_mean` probe robustness pass, paraphrase-holdout probe control — ≈2–3 GPU-hours on a rented A100 or free on NYU Greene (`remote/GREENE.md`); the probe items are CPU-only from saved features.
