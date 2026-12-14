# Issue registry — every pitfall found, and the guard that prevents it

Rule: any new run (probe extraction, D1, reruns) must pass `python -m pytest tests -q`
and use the entry points below. If you add a script that generates or scores model
output, add its guard here and a test that fails without it.

| # | issue (found) | guard (now) | test/check |
|---|---|---|---|
| 1 | Upstream `modeling_talkie.py` drops `attention_mask`/`position_ids` in generate: left-pad tokens attended, positions shifted (Dec 13) | padfix applied to templates in `remote/run_d2.sh`; probe extraction uses **bs=1** (no padding exists) | `tests/test_padfix.py` (upstream Δlogit>0; padfix Δ=0; batched==solo) |
| 2 | Pad id 0 is a real token (`\x00`); old decode deleted interior 0s | decode truncates at EOS then strips only trailing pad fill | `test_padfix` + decode path in `run_icl_eval.generate_batch` |
| 3 | Post-SFT models emit `<|endoftext|>`; cutter kept it → spurious 0.000 (Dec 13) | `cut_generation` strips EOT; `eos_token_id` passed per tokenizer | covered by SFT rerun cells; cutter unit-tested in `test_probes.py` |
| 4 | `pkill -f <pattern>` matched its own `vm exec` command line, killed the shell mid-script (twice) | ops rule: kill by PID only; never put the pattern's plain text in the same command | practice (see memory notes/lor-gpu-waves) |
| 5 | Deleting result cells while a writer process was in flight re-created stale cells (race) | never `rm` cells while a runner lives; rerun any cell whose summary mtime predates its runner's exit | practice + audit in RESULTS.md §7 |
| 6 | One SFT eval produced degenerate output with healthy train loss (web-cno) | rerun anomalous cells with a fresh seed before theorizing | documented; both artifacts kept |
| 7 | Mid-cell progress reads are biased (easy op families evaluated first) | only full-cell summaries are reported | practice; noted in RESULTS.md |
| 8 | talkie `lm_head` initializes to zeros → random-weight logit tests pass vacuously | tests randomize `lm_head` and assert nonzero before comparing | `test_padfix.py` assertion |
| 9 | Rahman et al. (EMNLP'26) report these models are numerically fragile at low precision in their reference stack (whitespace collapse); our bf16 HF path generated coherently, but hidden-state *probing* is more sensitive than argmax | probe feature extraction runs **fp32** (`--dtype float32` default in `extract_features.py`) | extraction manifest records dtype; probe sanity in `test_probes.py` |
| 10 | Probe-specific: instructions lexically name the operations → probes can look good by echoing input | TF-IDF baseline, layer-0 reference, 20-label-permutation floor, paraphrase holdout, and ID→OOD transfer are mandatory columns in probe reports | `scripts/run_probes.py` emits all five or refuses |
| 11 | Probe leakage: same template in probe-train and probe-test | P3 splits by *template* (and by item everywhere); asserted at runtime | `test_probes.py::test_p3_no_template_overlap` |
| 12 | Large files in git (adapters, generations) | `.gitignore` rules; summaries only | push hook experience (Dec 13) |
| 13 | talkie's custom forward ignores `output_hidden_states` (returns None) — first extraction attempt crashed; completion-monitor threshold also missed the single Traceback | extraction taps layers via forward hooks; watchdogs fire on first Traceback + stall detection | caught live Dec 14; `extract_features.py` hooks |
| 14 | P3 "best-layer" transfer is selected after seeing OOD accuracy (optimistic) | report fixed-layer (L20) transfer alongside best; TF-IDF transfer + majority-class anchors mandatory | this row + RESULTS.md probe section |
| 15 | First probe report quoted best-layer P3 and read MAP/FILTER transfer as above-majority; P2 used template-mixed CV; paraphrase holdout advertised but absent | fixed-layer + majority anchors mandatory; P2 re-run with unordered-pair GroupKFold (survives: .957/.994); paraphrase holdout marked open | results-probes/CORRECTIONS.md |
