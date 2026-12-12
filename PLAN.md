# Experiment plan

The main plan: three core directions from [the proposal](PROPOSAL.md) plus extensions drawn from the literature's own recommendations. Status as of Dec 12, 2026.

## Core directions

**D1 — Sample efficiency (SFT budget curves).** QLoRA on 0/50/200/500 examples (stretch 2000), both twins, pythonic dialect; ≥3 seeds at budgets ≤200. Report pass@1 on `test_id` and every OOD split vs budget; headline = OOD/ID ratio vs budget.
*Hypothesis:* ID curves rise fast; the OOD ratio stays nearly flat (SCAN/CFQ canon); the open question is whose ratio is higher at matched atom mastery.
**Status: budget-500 cells running (inside D2 batch); curve + seeds = week 3.**

**D2 — Compositional transfer.** Five splits (`cdc` compose-different-concepts, `sco` switch-concept-order, `len` depth 2→3, `cno` compose-new-operation, `aof` add-operation-functionality) × both models × {OOD, ID} × {8-shot ICL, SFT-500}. Metrics per cell: exec pass@1, syntax validity, semantics|syntax, compositionality gap (1 − P(pass | atoms mastered)), copy-distance, error taxonomy.
*Hypotheses:* syntax saturates before semantics; difficulty len > sco > cdc > cno; comp-gap comparable across twins unless the Python prior specifically buys composition.
**Status: RUNNING NOW on A100-80GB (46 ICL cells + 10 SFT runs).**

**D3 — ICL vs SFT at matched budget + surface form.** Same k ∈ {2,4,8} examples as demos vs LoRA-trained; dialect sweep pythonic / neutral / renamed.
*Hypotheses:* SFT ≥ ICL in-distribution, modes converge OOD (Ghosh et al. 2026); dialect asymmetry — web drops pythonic→renamed, talkie flat (Wu et al. 2024 counterfactual logic). **Status: dialect ICL arms running; matched-budget SFT = week 3.**

## Extensions (from papers' recommendations; ranked by value per GPU-hour)

| ID | Idea (source) | Cost | When |
|---|---|---|---|
| E1 | Counterfactual conventions dialect: flipped sort order, 1-indexing (Wu et al. 2024) | 1 renderer + rerun grid | W3 |
| E2 | Decomposed/step-by-step prompting arm (ExeDec LLM finding) | 1 prompt builder | W3 |
| E3 | Demo-selection policies: atoms/mixed/similar/random (An et al. 2023) | free (in grid) | W2 ✅ |
| E4 | Memorization accounting: success ~ copy-distance + subcomponent frequency (Dziri et al. 2023) | analysis only | W4 |
| E5 | Data factors: 500 examples from 40 vs 400 templates; simple:hard mix (Zhou et al. 2023) | 4 SFT runs/model | W3–4 |
| E6 | Execution-trace supervision for length split (scratchpad) | 2 SFT runs/model | W4 stretch |
| E7 | MLC-style meta-ICL episodes: is in-context composition itself trainable? (Lake & Baroni 2023) | new data pipeline | W5 stretch |
| E8 | FT-vs-ICL inductive-bias correlation per item (Ghosh et al. 2026) | analysis only | W4 |

## Analysis standards (locked)

- IID dev only for tuning; each OOD test set touched once per final config.
- Wilson 95% CIs; exclude `has_shorter_equiv` items from headlines (reported separately).
- Identical prompts/decoding across models; greedy pass@1 primary, temp-0.8 pass@10 on a 100-item subset secondary.
- Base checkpoints only for headline claims.

## Compute

Per-second-billed single A100-80GB VM (~$3.8/h all-in) per batch; full D2 ≈ $25–30. Setup is one script (`remote/run_d2.sh`), so sessions are disposable. Big sweeps can also run free on NYU Greene via the same scripts.

## Milestones

1. **W1 ✅ (Nov 17):** benchmark, splits, runners, local validation.
2. **W2 ◐ (Dec 12):** D2 full matrix + leakage/atom gates on GPU.
3. **W3:** D1 curves, D3 matched-budget, E1, E2.
4. **W4:** E5 arms; E4/E8 analyses; variance passes.
5. **W5:** write-up; E6/E7 only if ahead.
