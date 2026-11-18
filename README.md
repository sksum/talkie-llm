# talkie-compgen

Compositional-generalization study of vintage (talkie-1930-13b) vs modern
(talkie-web-13b) language models on LISTLANG, a tiny executable DSL.
DS-GA 1011 project (Lalwani, Maheshwari, Mrig).

## Layout
- `src/listlang/` — DSL (ops/interpreter/dialect render+parse), generator,
  splits (iid/cdc/sco/len/cno/aof), prompts, metrics.
- `scripts/build_benchmark.py` — writes `data/<split>_s<seed>/{train,test_id,test_ood,atoms_eval}.jsonl`.
- `scripts/fertility.py` — tokens/program under each model's BPE (runs locally).
- `scripts/run_icl_eval.py` — GPU ICL/SFT-eval runner (transformers + tiktoken).
- `scripts/run_sft.py` — QLoRA budget-curve SFT (50/200/500).
- `remote/` — GPU-box bootstrap (download ckpts, convert to HF), pilot driver.

## Quick start (local, no GPU)
```
uv venv .venv && source .venv/bin/activate && uv pip install pytest tiktoken
python -m pytest tests/ -q
python scripts/build_benchmark.py
python scripts/fertility.py --vocab-1930 vocabs/talkie_1930_vocab.txt \
    --vocab-web vocabs/talkie_web_vocab.txt
```

## GPU box
```
bash remote/bootstrap.sh        # env + 2x53GB download + HF conversion + smoke
bash remote/run_pilot.sh        # leakage probe, atom calibration, first CDC eval
```

## Design sources
Splits follow ExeDec (Shi et al., ICLR 2024) naming; atom-distribution control
follows CFQ/DBCA (Keysers et al. 2020); template grouping follows
Finegan-Dollak et al. 2018; comp-gap metric follows Press et al. 2023.
See the Task artifacts "Compositional generalization playbook" and
"Research directions & experiment plan".
