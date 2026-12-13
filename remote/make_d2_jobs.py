#!/usr/bin/env python3
"""Emit the D2 job list (gates + ICL matrix) as JSON for run_many.py."""
import json
import pathlib
import sys

CK = sys.argv[1] if len(sys.argv) > 1 else "/root/ckpts"
REPO = sys.argv[2] if len(sys.argv) > 2 else "/root/talkie-compgen"
RES = f"{REPO}/results"
MODELS = {"1930": f"{CK}/talkie-1930-hf", "web": f"{CK}/talkie-web-hf"}
SPLITS = ["cdc", "sco", "len", "cno", "aof"]

jobs = []
for m, md in MODELS.items():  # grouped per model: one load each
    vo = f"{md}/vocab.txt"
    base = dict(model_dir=md, vocab=vo)
    # Gate A: zero-shot leakage probe
    for d in ("pythonic", "neutral"):
        jobs.append({**base, "suite": f"{REPO}/data/iid_s0", "part": "test_id",
                     "dialect": d, "shots": 0, "limit": 100, "no_atoms": True,
                     "out": f"{RES}/{m}_zeroshot_{d}"})
    # Gate B: atom calibration 2/4/8-shot x 3 dialects (atoms_eval as the part)
    for s in (2, 4, 8):
        for d in ("pythonic", "neutral", "renamed"):
            if d == "renamed" and s != 8:
                continue  # cost trim: renamed shot-curve only at 8-shot
            jobs.append({**base, "suite": f"{REPO}/data/iid_s0", "part": "atoms_eval",
                         "dialect": d, "shots": s, "policy": "atoms_only",
                         "limit": 160, "no_atoms": True,
                         "out": f"{RES}/{m}_atoms_{d}_{s}shot"})
    # D2-ICL core: 5 splits x {ood, id}, 8-shot mixed, pythonic
    for sp in SPLITS:
        jobs.append({**base, "suite": f"{REPO}/data/{sp}_s0", "part": "test_ood",
                     "dialect": "pythonic", "shots": 8, "policy": "mixed",
                     "limit": 300, "atoms_limit": 60,
                     "out": f"{RES}/{m}_{sp}_ood_py_8shot"})
        if sp in ("cdc", "len"):  # cost trim: per-split ID controls only for headliners
            jobs.append({**base, "suite": f"{REPO}/data/{sp}_s0", "part": "test_id",
                         "dialect": "pythonic", "shots": 8, "policy": "mixed",
                         "limit": 150, "no_atoms": True,
                         "out": f"{RES}/{m}_{sp}_id_py_8shot"})
    # Dialect arms on CDC (surface-form hypothesis)
    for d in ("neutral", "renamed"):
        jobs.append({**base, "suite": f"{REPO}/data/cdc_s0", "part": "test_ood",
                     "dialect": d, "shots": 8, "policy": "mixed",
                     "limit": 300, "atoms_limit": 60,
                     "out": f"{RES}/{m}_cdc_ood_{d}_8shot"})

out = pathlib.Path(REPO) / "remote" / "d2_jobs.json"
out.write_text(json.dumps(jobs, indent=1))
print(f"{len(jobs)} jobs -> {out}")
