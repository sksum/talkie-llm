"""Build train/test suites for each compositional-generalization split.

Split designs (ExeDec naming):
  iid  control: train and test share templates (fresh constants/inputs)
  cdc  Compose-Different-Concepts: train same-concept + X-AGG pairs; test cross-concept pairs
  sco  Switch-Concept-Order: train (MAP,FILTER),(MAP,REORDER); test reversed orders
  len  Length: train depth<=2; test depth 3
  cno  Compose-New-Operation: holdout ops appear only as atoms in train; test compositions with them
  aof  Add-Operation-Functionality: mirror ops absent from train entirely; test them

Every suite also carries atoms_eval (fresh depth-1 items per op) for atom-mastery
conditioning, and a meta report (atom frequencies, concept-pair coverage).

NOTE (design): (FILTER,REORDER) pairs commute semantically; they are kept in CDC
(still unseen *programs*) but flagged via item.order_sensitive for analysis, and
excluded from SCO where order must matter.
"""
from __future__ import annotations

import collections
import json
import pathlib
import random

from .core import OPS
from .gen import (templates_depth1, templates_depth2, templates_depth3,
                  concept_pair, make_item)

CNO_HOLDOUT = {"reverse", "map_negate"}
AOF_HOLDOUT = {"filter_lt_k", "agg_min"}

CDC_TRAIN_PAIRS = {("MAP", "MAP"), ("FILTER", "FILTER"),
                   ("MAP", "AGG"), ("FILTER", "AGG"), ("REORDER", "AGG"),
                   ("AGG", "ARITH")}
CDC_TEST_PAIRS = {("MAP", "FILTER"), ("FILTER", "MAP"),
                  ("MAP", "REORDER"), ("REORDER", "MAP"),
                  ("FILTER", "REORDER"), ("REORDER", "FILTER")}
SCO_TRAIN_ORDERS = {("MAP", "FILTER"), ("MAP", "REORDER")}
SCO_TEST_ORDERS = {("FILTER", "MAP"), ("REORDER", "MAP")}


def _sample_items(templates, n_target, rng, tag, max_per_template=8,
                  require_order_sensitive=False):
    items, seen, idx = [], set(), 0
    per_t = collections.Counter()
    templates = list(templates)
    tries = 0
    while len(items) < n_target and tries < n_target * 30:
        tries += 1
        t = templates[rng.randrange(len(templates))]
        if per_t[t] >= max_per_template:
            if all(per_t[tt] >= max_per_template for tt in templates):
                break
            continue
        it = make_item(list(t), rng, idx)
        if it is None:
            continue
        if require_order_sensitive and not it.order_sensitive:
            continue
        key = (it.template, tuple(tuple(o["args"]) for o in it.ops))
        if key in seen:
            continue
        seen.add(key)
        it.item_id = f"{tag}-{idx}"
        items.append(it)
        per_t[t] += 1
        idx += 1
    return items


def _atoms_eval(rng, per_op=8):
    out = []
    for i, t in enumerate(templates_depth1()):
        for j in range(per_op):
            it = make_item(list(t), rng, i * 100 + j)
            if it is not None:
                it.item_id = f"atom-{t[0]}-{j}"
                out.append(it)
    return out


def _meta(train, test_id, test_ood):
    def op_counts(items, compositions_only=False):
        c = collections.Counter()
        for it in items:
            if compositions_only and it.depth == 1:
                continue
            for o in it.ops:
                c[o["name"]] += 1
        return dict(c)

    def pair_cov(items):
        return sorted({"|".join(it.concepts) for it in items if it.depth >= 2})

    train_templates = {it.template for it in train}
    ood_templates = {it.template for it in test_ood}
    return {
        "n_train": len(train), "n_test_id": len(test_id), "n_test_ood": len(test_ood),
        "train_templates": len(train_templates),
        "ood_templates": len(ood_templates),
        "template_leak": sorted("-".join(t) for t in (train_templates & ood_templates)),
        "train_op_counts_in_compositions": op_counts(train, True),
        "train_concept_pairs": pair_cov(train),
        "ood_concept_pairs": pair_cov(test_ood),
    }


def build_suite(split: str, seed: int = 0, n_train=1200, n_test_id=150, n_test_ood=300):
    rng = random.Random(f"{split}-{seed}")
    d1, d2, d3 = templates_depth1(), templates_depth2(), templates_depth3()
    no = lambda tset, bad: [t for t in tset if not (set(t) & bad)]
    has = lambda tset, bad: [t for t in tset if set(t) & bad]
    bypair = lambda tset, pairs: [t for t in tset if concept_pair(t) in pairs]

    req_os = False
    if split == "iid":
        train_t = d1 + d2
        ood_t = []
    elif split == "cdc":
        train_t = d1 + bypair(d2, CDC_TRAIN_PAIRS)
        ood_t = bypair(d2, CDC_TEST_PAIRS)
    elif split == "sco":
        train_t = d1 + bypair(d2, SCO_TRAIN_ORDERS | {("MAP", "MAP"), ("FILTER", "FILTER"),
                                                      ("MAP", "AGG"), ("FILTER", "AGG"),
                                                      ("REORDER", "AGG"), ("AGG", "ARITH")})
        ood_t = bypair(d2, SCO_TEST_ORDERS)
        req_os = True
    elif split == "len":
        train_t = d1 + d2
        ood_t = d3
    elif split == "cno":
        train_t = d1 + no(d2, CNO_HOLDOUT)
        ood_t = has(d2, CNO_HOLDOUT)
    elif split == "aof":
        train_t = no(d1, AOF_HOLDOUT) + no(d2, AOF_HOLDOUT)
        ood_t = has(d1, AOF_HOLDOUT) + has(d2, AOF_HOLDOUT)
    else:
        raise ValueError(split)

    train = _sample_items(train_t, n_train, rng, f"{split}-tr")
    test_id = _sample_items(list({it.template for it in train}), n_test_id,
                            rng, f"{split}-id")
    test_ood = _sample_items(ood_t, n_test_ood, rng, f"{split}-ood",
                             require_order_sensitive=req_os) if ood_t else []
    atoms = _atoms_eval(random.Random(f"atoms-{seed}"))
    meta = _meta(train, test_id, test_ood)
    meta["split"] = split
    meta["seed"] = seed
    assert not meta["template_leak"], f"template leak in {split}: {meta['template_leak'][:5]}"
    return {"train": train, "test_id": test_id, "test_ood": test_ood,
            "atoms_eval": atoms, "meta": meta}


def write_suite(suite, outdir: pathlib.Path):
    outdir.mkdir(parents=True, exist_ok=True)
    for part in ("train", "test_id", "test_ood", "atoms_eval"):
        with open(outdir / f"{part}.jsonl", "w") as f:
            for it in suite[part]:
                f.write(json.dumps(it.to_json()) + "\n")
    with open(outdir / "meta.json", "w") as f:
        json.dump(suite["meta"], f, indent=2)
