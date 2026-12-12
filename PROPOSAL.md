# Can a 1930 Language Model Learn to Program? Low-Data Acquisition of Programming Rules in Vintage vs. Modern LMs

DS-GA 1011 Final Project Proposal • Maanas Lalwani (ml10092), Rishit Maheshwari (rm7336), Saksham Mrig (sm13552)

> 1:1 copy of the submitted proposal. **Bold blocks** are live status / execution notes, mapped to the direction IDs in [PLAN.md](PLAN.md). Last updated Dec 12, 2026.

## Motivation and Research Question

Modern language models encounter code during pretraining, making it difficult to distinguish learning programming rules from recalling familiar patterns. The talkie project provides a 13B model pretrained on pre-1931 text and an architecture- and compute-matched modern-web counterpart [1]. Although code adaptation of these models has been explored [2], an important question remains: *can limited supervision teach a vintage model to combine programming operations in ways it has never seen, and how does this compare with a modern model?* We will study the acquisition of syntax versus executable, compositional behavior rather than benchmark scores alone.

**STATUS: Both base checkpoints (`talkie-lm/talkie-1930-13b-base`, `talkie-lm/talkie-web-13b-base`) are converted to HF bf16 and running on a rented A100-80GB. We use the base (not `-it`) checkpoints: the instruct model was post-trained with Claude judges, an indirect modern-influence channel. Zero-shot on our DSL doubles as the contamination probe — first live read: talkie-1930 = 0.00, as expected for a clean model.**

## Research Questions

- **Sample efficiency.** How does execution accuracy change after 0, 50, 200, and 500 supervised examples for the vintage and modern checkpoints?

  **STATUS → D1. QLoRA runner (`scripts/run_sft.py`) built and validated; budget-500 runs for all 5 splits × both models are in today's D2 batch; the 0/50/200 curve + 3 seeds at 50 is week-3 work. LoRA targets matched to talkie's layer names (`attn_query/key/value/resid`, `mlp_gate/linear/resid`).**

- **Compositional transfer.** Do models generalize to unseen combinations of individually familiar operations, or mainly reproduce training templates? Does syntax improve before semantics?

  **STATUS → D2, RUNNING NOW. Five ExeDec-style splits (`cdc`, `sco`, `len`, `cno`, `aof`) × both models × {OOD, ID} under 8-shot ICL, then SFT-500. "Reproduce templates" is measured, not eyeballed: copy-distance to nearest train/demo program + error taxonomy; "syntax before semantics" via syntax-validity vs semantics-given-valid-syntax curves.**

- **Learning and surface form.** At matched small demonstration budgets, how does in-context learning (ICL) compare with supervised fine-tuning (SFT)? Are results robust to systematically renamed programming keywords?

  **STATUS → D3. The renamed dialect (bijective pseudo-word keyword map: `def→dask, sorted→ordent, …`) is built and in today's matrix (atoms 2/4/8-shot × 3 dialects + CDC-OOD dialect arms). Matched-budget ICL-vs-SFT (same k examples in prompt vs trained-in) is week-3. Registered prediction: the web twin drops pythonic→renamed; talkie stays flat.**

## Method and Evaluation

**Data.** We will build a deterministic generator of short English instructions paired with executable programs using arithmetic, comparisons, conditionals, bounded loops, and list operations. A reference interpreter and automatically generated tests will establish correctness. We will separate (i) familiar program structures, (ii) unseen combinations of known operations at matched depth, and (iii) longer compositions, grouping equivalent templates into the same split to reduce leakage.

**STATUS: DONE — this is LISTLANG (`src/listlang/`, suites in `data/`). 20 ops in 6 concept families; typed pipelines (map/filter/reorder → aggregate → arithmetic/guard); AST interpreter, no Python `exec`; 5 held-out I/O tests per item with rejection sampling (every op must change the output; order-sensitivity and shorter-equivalent flags). (i)=`test_id`, (ii)=`cdc`/`sco`/`cno`/`aof`, (iii)=`len` (depth 2→3). Splits are over canonical templates (constants abstracted) — zero train/OOD template overlap, asserted at build time. One extra design beyond the proposal: every item renders in 3 surface dialects (pythonic / neutral English / renamed) over the same AST.**

**Training and comparison.** We will first compare zero-shot and 2/4/8-shot ICL with LoRA/QLoRA SFT using the same demonstrations where context length permits; larger 50/200/500-example budgets will be evaluated as SFT learning curves. We will test both talkie-1930 and its modern counterpart under matched prompting and decoding.

**STATUS: ICL grid (0/2/4/8-shot, 4 demo-selection policies) running today; context is safe — measured with the real talkie BPEs, 8-shot prompts are 530–690 tokens vs the 2048 pretraining context. QLoRA path validated end-to-end. Matched prompting/decoding enforced by one shared runner (`scripts/run_many.py`), greedy pass@1 primary.**

**Metrics.** Primary: execution pass@1 on held-out inputs. Secondary: syntax validity, semantic correctness given valid syntax, generalization gaps, and error categories. A renamed-keyword dialect will test sensitivity to surface forms; HumanEval/MBPP [6] are optional external checks.

**STATUS: all implemented (`src/listlang/metrics.py`), plus two additions from the literature: the compositionality gap — 1 − P(pass | all component atoms individually solved) — which makes the vintage-vs-web comparison fair despite unequal atom accuracy (Press et al. 2023), and copy-distance (normalized token edit distance to nearest train/demo program) to quantify template reproduction (Dziri et al. 2023). HumanEval/MBPP stay optional; they cannot support compositional claims for the web twin (pretraining contamination).**

## Five-Week Plan and Feasibility

- **Week 1:** Build generator, interpreter, structural splits, and zero-shot baselines.

  **STATUS: DONE (Nov 17). 7/7 unit tests; benchmark regenerates deterministically from seeds.**

- **Week 2:** Run matched ICL and a 50-example vintage SFT pilot.

  **STATUS: IN PROGRESS (Dec 12) — full ICL matrix + SFT-500 running on A100-80GB (~46 eval cells, 10 SFT runs, ≈$25–30). 50-example budget arm is next.**

- **Weeks 3–4:** Extend SFT curves and add the modern comparison, subject to GPU availability.

  **STATUS: modern comparison is already in every run (both twins in the same batch). Week 3–4 = budget curves (D1), matched-budget ICL-vs-SFT (D3), counterfactual-convention dialect (E1), decomposed prompting (E2), data-diversity arms (E5). GPU path de-risked: per-second-billed A100 VM, fully scripted setup (`remote/run_d2.sh`).**

- **Week 5:** Analyze syntax-versus-semantics gaps, held-out compositions, and renamed keywords.

  **STATUS: analysis stack ready (`scripts/collect_results.py` → one table; memorization accounting E4 and FT-vs-ICL bias correlation E8 are pure post-processing of saved generations).**

A 13B QLoRA pilot will establish memory and runtime needs before full training [5]. **Fallback:** a completed synthetic benchmark and vintage ICL–SFT comparison still provide analyzable results, including negative findings.

**STATUS: memory/runtime established — 13B QLoRA fits one A100-80GB (4-bit NF4 + LoRA, bf16 compute); 500-example run ≈ 10 min. The fallback is already banked: the benchmark is complete and the harness validated on a small open model (ID 0.95 vs OOD 0.725 after SFT-50 — the design detects exactly the gap we study).**

## Relation to Prior Work and Expected Contribution

This project builds on talkie [1], existing talkie-coder adaptation work [2], compositional program synthesis [3], and comparisons of ICL with fine-tuning [4]. Its proposed contribution is a controlled measurement of low-data programming-rule acquisition, distinguishing executable transfer from syntactic imitation. Historical pretraining reduces expected code exposure but does not guarantee zero leakage; differences between corpora also limit causal claims.

**STATUS: split taxonomy and names follow ExeDec (Shi et al., ICLR 2024 — the published version of [3]); atom-distribution control follows CFQ/DBCA (Keysers et al. 2020); template-split hygiene follows Finegan-Dollak et al. 2018. The leakage hedge is operationalized: zero-shot probe per model per dialect in every run batch. Corpus-difference caveat stays in the write-up (OCR noise costs the vintage corpus learning efficiency per the talkie report).**

## References

1. Levine, Duvenaud & Radford (2026). Introducing talkie: A 13B Vintage Language Model from 1930.
2. rdolmedo (2026). From 1930 to SWE-bench: talkie-coder.
3. Shi et al. (2022). Compositional Generalization and Decomposition in Neural Program Synthesis. *(Use the ICLR 2024 version: "ExeDec: Execution Decomposition for Compositional Generalization in Neural Program Synthesis".)*
4. Ghosh et al. (2026). Fine-tuning vs. In-context Learning in Large Language Models: A Formal Language Learning Perspective.
5. Weyssow et al. (2023). Exploring Parameter-Efficient Fine-Tuning Techniques for Code Generation with Large Language Models.
6. Austin et al. (2021). Program Synthesis with Large Language Models.
