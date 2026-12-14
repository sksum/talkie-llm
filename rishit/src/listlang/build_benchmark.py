#!/usr/bin/env python3
"""Build all split suites into data/."""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from listlang.splits import build_suite, write_suite  # noqa: E402

SPLITS = ["iid", "cdc", "sco", "len", "cno", "aof"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parents[2] / "data" / "listlang"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--splits", nargs="*", default=SPLITS)
    ap.add_argument("--n-train", type=int, default=1200)
    ap.add_argument("--n-test-id", type=int, default=150)
    ap.add_argument("--n-test-ood", type=int, default=300)
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    for sp in args.splits:
        suite = build_suite(sp, seed=args.seed, n_train=args.n_train,
                            n_test_id=args.n_test_id, n_test_ood=args.n_test_ood)
        write_suite(suite, out / f"{sp}_s{args.seed}")
        m = suite["meta"]
        print(f"[{sp}] train={m['n_train']} ({m['train_templates']} templates) "
              f"id={m['n_test_id']} ood={m['n_test_ood']} ({m['ood_templates']} templates)")
        print(f"    train pairs: {m['train_concept_pairs']}")
        print(f"    ood pairs:   {m['ood_concept_pairs']}")
    print(json.dumps({"ok": True}))
