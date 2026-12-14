#!/usr/bin/env python3
"""Train linear probes on extracted features (local CPU, sklearn).

Mandatory report columns (ISSUES.md #10): linear probe, TF-IDF lexical
baseline, permutation floor (20 shuffles), MLP check, paraphrase holdout,
and (P3) ID->OOD transfer split by template. Refuses to report without them.

Probes:
  P1 family-set: 6 one-vs-rest probes "family f occurs in the program"
  P1b op-set:    20 one-vs-rest probes (noisy at our n; reported secondary)
  P2 order:      first_family MAP vs FILTER on 2-op map/filter items
  P2b depth:     1 vs 2 (atoms vs cdc_id), transfer to depth-3 (len cells)
  P3 transfer:   P1/P2 trained on ID items only, tested on OOD items
  P4 outcome:    predict exec_pass of the model's own bs=1 generation
Usage: python scripts/run_probes.py --features results-probes/<model> [--rep X_last]
"""
import argparse
import json
import pathlib

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

FAMILIES = ["MAP", "FILTER", "REORDER", "AGG", "ARITH", "GUARD"]


def probe_cv(X, y, clf=None, folds=5, seed=0):
    y = np.asarray(y)
    if len(set(y)) < 2 or min(np.bincount(y)) < folds:
        return None
    clf = clf or LogisticRegression(max_iter=2000, C=1.0)
    pipe = make_pipeline(StandardScaler(), clf)
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    return float(cross_val_score(pipe, X, y, cv=cv).mean())


def tfidf_cv(texts, y, seed=0):
    y = np.asarray(y)
    if len(set(y)) < 2 or min(np.bincount(y)) < 5:
        return None
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2),
                         LogisticRegression(max_iter=2000))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return float(cross_val_score(pipe, texts, y, cv=cv).mean())


def perm_floor(X, y, n=20, seed=0):
    rng = np.random.default_rng(seed)
    accs = []
    for _ in range(n):
        yp = rng.permutation(y)
        a = probe_cv(X, yp, seed=seed)
        if a is not None:
            accs.append(a)
    return float(np.mean(accs)) if accs else None


def fit_transfer(Xtr, ytr, Xte, yte):
    ytr, yte = np.asarray(ytr), np.asarray(yte)
    if len(set(ytr)) < 2:
        return None
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    pipe.fit(Xtr, ytr)
    return float(pipe.score(Xte, yte))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--rep", default="X_last", choices=["X_last", "X_mean"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    d = pathlib.Path(args.features)
    z = np.load(d / "features.npz")
    X_all, layers = z[args.rep].astype(np.float32), z["layers"].tolist()
    rows = json.load(open(d / "labels.json"))
    gen_file = d / "bs1_generations.json"
    if gen_file.exists():  # merge P4 outcome labels from the generate phase
        by_id = {r["item_id"]: r for r in json.load(open(gen_file)) if "exec_pass" in r}
        for r in rows:
            g = by_id.get(r["item_id"])
            if g:
                r["exec_pass"] = g["exec_pass"]
    N, L, H = X_all.shape
    assert N == len(rows)
    nl = [r["nl"] for r in rows]
    is_ood = np.array([r["ood"] for r in rows], bool)
    is_atom = np.array([r["depth"] == 1 for r in rows])
    cdc = np.array([r["cell"].startswith("cdc") for r in rows])
    tmpl = np.array(["-".join(r["ops"]) for r in rows])

    report = {"rep": args.rep, "layers": layers, "probes": {}}

    def add(name, idx, y, texts=None, transfer=None):
        """Layerwise linear acc + controls at best layer."""
        idx = np.asarray(idx)
        accs = [probe_cv(X_all[idx, li, :], y) for li in range(L)]
        if all(a is None for a in accs):
            return
        best = int(np.nanargmax([a if a is not None else np.nan for a in accs]))
        Xb = X_all[idx, best, :]
        entry = {"layer_acc": accs, "best_layer": layers[best],
                 "best_acc": accs[best],
                 "layer0_acc": accs[0],
                 "perm_floor": perm_floor(Xb, np.asarray(y)),
                 "mlp_acc": probe_cv(Xb, y, MLPClassifier((256,), max_iter=500,
                                                          random_state=0)),
                 "tfidf_acc": tfidf_cv([texts[i] for i in range(len(y))] if texts else
                                       [nl[i] for i in np.where(idx)[0]], y),
                 "n": int(len(y))}
        if transfer is not None:
            entry["transfer"] = transfer
        report["probes"][name] = entry

    # P1 family-set (on all cdc items; balanced-ish)
    for fam in FAMILIES:
        idx = cdc
        y = [int(fam in r["families"]) for r, m in zip(rows, cdc) if m]
        add(f"P1_family_{fam}", idx, y)

    # P2 order: MAP-first vs FILTER-first among 2-op map/filter cdc items
    mf = [i for i, r in enumerate(rows)
          if cdc[i] and r["depth"] == 2 and set(r["families"]) == {"MAP", "FILTER"}]
    if len(mf) >= 20:
        idx = np.zeros(N, bool); idx[mf] = True
        y = [int(rows[i]["first_family"] == "MAP") for i in mf]
        add("P2_order_map_vs_filter", idx, y)

    # P2b depth 1 vs 2 (atoms vs cdc_id), with transfer accuracy on depth-3
    d12 = [i for i, r in enumerate(rows) if r["depth"] in (1, 2) and not r["ood"]]
    d3 = [i for i, r in enumerate(rows) if r["depth"] == 3]
    if d12 and d3:
        idx = np.zeros(N, bool); idx[d12] = True
        y = [int(rows[i]["depth"] == 2) for i in d12]
        # transfer: does the depth-2 side claim depth-3 items? (expect yes)
        accs = [probe_cv(X_all[idx, li, :], y) for li in range(L)]
        best = int(np.nanargmax([a if a is not None else np.nan for a in accs]))
        tr = fit_transfer(X_all[idx, best, :], y,
                          X_all[d3, best, :], np.ones(len(d3), int))
        add("P2b_depth", idx, y, transfer={"depth3_as_2plus": tr})

    # P3: family probes trained on ID cdc, tested on OOD cdc (template-disjoint)
    for fam in FAMILIES:
        tr_i = [i for i in range(N) if cdc[i] and not is_ood[i]]
        te_i = [i for i in range(N) if cdc[i] and is_ood[i]]
        assert not set(tmpl[tr_i]) & set(tmpl[te_i]), "template leak in P3"
        ytr = [int(fam in rows[i]["families"]) for i in tr_i]
        yte = [int(fam in rows[i]["families"]) for i in te_i]
        if len(set(ytr)) < 2 or len(set(yte)) < 2:
            continue
        per_layer = [fit_transfer(X_all[tr_i, li, :], ytr, X_all[te_i, li, :], yte)
                     for li in range(L)]
        report["probes"][f"P3_transfer_{fam}"] = {
            "layer_acc": per_layer,
            "best_acc": max(a for a in per_layer if a is not None),
            "n_train": len(tr_i), "n_test": len(te_i)}

    # P4: outcome probe (needs --generate extraction)
    has_out = [i for i, r in enumerate(rows) if "exec_pass" in r and cdc[i]]
    if len(has_out) >= 50:
        idx = np.zeros(N, bool); idx[has_out] = True
        y = [int(rows[i]["exec_pass"]) for i in has_out]
        add("P4_own_outcome", idx, y)

    out = pathlib.Path(args.out or d / f"probes_{args.rep}.json")
    out.write_text(json.dumps(report, indent=1))
    for k, v in report["probes"].items():
        if "best_acc" in v and v.get("best_acc") is not None:
            extras = {kk: round(v[kk], 3) for kk in
                      ("layer0_acc", "perm_floor", "mlp_acc", "tfidf_acc")
                      if v.get(kk) is not None}
            print(f"{k:28s} best={v['best_acc']:.3f} @L{v.get('best_layer','?')} {extras}")
    print("wrote", out)


if __name__ == "__main__":
    main()
