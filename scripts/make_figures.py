#!/usr/bin/env python3
"""Paper figures from archived results. Outputs paper/figures/*.pdf (+png).

fig_icl_atoms   shot curves by dialect, both models
fig_icl_comp    atoms vs held-out compositions, both models
fig_sft         SFT-500 ID vs OOD, 3 splits x 2 models
fig_probes      (a) order-probe accuracy by layer (pair-held-out CV)
                (b) family-transfer at L20 vs majority + TF-IDF anchors
fig_errors      talkie-1930 cdc error mix, ICL vs SFT
"""
import json
import pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results-d2"
PRB = ROOT / "results-probes"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

C1930, CWEB = "#d95f02", "#1f77b4"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})


def summ(cell):
    p = RES / cell / "summary.json"
    return json.load(open(p)) if p.exists() else None


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ---------- fig 1: atom shot curves by dialect ----------
fig, ax = plt.subplots(figsize=(3.3, 2.3))
shots = [2, 4, 8]
series = [("1930", "pythonic", C1930, "-"), ("1930", "neutral", C1930, "--"),
          ("1930", "renamed", C1930, ":"), ("web", "pythonic", CWEB, "-"),
          ("web", "neutral", CWEB, "--"), ("web", "renamed", CWEB, ":")]
for m, d, c, ls in series:
    xs, ys = [], []
    for s in shots:
        r = summ(f"{m}_atoms_{d}_{s}shot")
        if r:
            xs.append(s); ys.append(r["part"]["exec_pass"])
    if xs:
        ax.plot(xs, ys, ls, color=c, marker="o", ms=3,
                label=f"{'talkie-1930' if m=='1930' else 'talkie-web'}, {d}")
ax.set_xlabel("examples in prompt (k)"); ax.set_ylabel("pass@1")
ax.set_xticks(shots); ax.set_ylim(0, 0.6)
ax.legend(fontsize=6, frameon=False, ncol=2)
save(fig, "fig_icl_atoms")

# ---------- fig 2: atoms vs compositions ----------
fig, ax = plt.subplots(figsize=(3.3, 2.2))
cats = ["atoms", "cdc", "sco", "len", "cno", "aof"]
vals = {"1930": [], "web": []}
for m in vals:
    vals[m].append(summ(f"{m}_atoms_pythonic_8shot")["part"]["exec_pass"])
    for sp in cats[1:]:
        vals[m].append(summ(f"{m}_{sp}_ood_py_8shot")["part"]["exec_pass"])
x = np.arange(len(cats)); w = 0.38
ax.bar(x - w/2, vals["1930"], w, color=C1930, label="talkie-1930")
ax.bar(x + w/2, vals["web"], w, color=CWEB, label="talkie-web")
for xi, (a, b) in enumerate(zip(vals["1930"], vals["web"])):
    for off, v in ((-w/2, a), (w/2, b)):
        ax.text(xi + off, v + 0.008, f"{v:.2f}".lstrip("0") if v > 0 else "0",
                ha="center", fontsize=5.5)
ax.set_xticks(x); ax.set_xticklabels(["atoms"] + [c + "\n(OOD)" for c in cats[1:]], fontsize=7)
ax.set_ylabel("pass@1 (8-shot)"); ax.set_ylim(0, 0.37)
ax.legend(fontsize=7, frameon=False)
save(fig, "fig_icl_comp")

# ---------- fig 3: SFT ID vs OOD ----------
fig, ax = plt.subplots(figsize=(3.3, 2.3))
splits = ["cdc", "len", "cno"]
x = np.arange(len(splits)); w = 0.2
for i, (m, c, lab) in enumerate([("1930", C1930, "talkie-1930"), ("web", CWEB, "talkie-web")]):
    idv = [summ(f"eval_sft_{m}_{sp}_test_id")["part"]["exec_pass"] for sp in splits]
    ood = [summ(f"eval_sft_{m}_{sp}_test_ood")["part"]["exec_pass"] for sp in splits]
    ax.bar(x + (i - 0.5) * 2 * w - w/2, idv, w, color=c, alpha=0.35, label=f"{lab} ID")
    ax.bar(x + (i - 0.5) * 2 * w + w/2, ood, w, color=c, label=f"{lab} OOD")
ax.set_xticks(x); ax.set_xticklabels(splits)
ax.set_ylabel("pass@1 after SFT-500"); ax.set_ylim(0, 1.05)
ax.legend(fontsize=6, frameon=False, ncol=2)
save(fig, "fig_sft")

# ---------- fig 4: probes ----------
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer

fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.3))
for m, c, lab in [("1930", C1930, "talkie-1930"), ("web", CWEB, "talkie-web")]:
    d = PRB / f"probes_{m}"
    z = np.load(d / "features.npz"); X = z["X_last"].astype(np.float32)
    layers = z["layers"].tolist()
    rows = json.load(open(d / "labels.json"))
    idx = [i for i, r in enumerate(rows) if r["cell"].startswith("cdc") and r["depth"] == 2
           and set(r["families"]) == {"MAP", "FILTER"}]
    y = np.array([int(rows[i]["first_family"] == "MAP") for i in idx])
    g = np.array(["|".join(sorted(rows[i]["ops"])) for i in idx])
    accs = []
    for li in range(len(layers)):
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        accs.append(cross_val_score(pipe, X[idx, li, :], y, cv=GroupKFold(5), groups=g).mean())
    a1.plot(layers, accs, "-o", ms=3, color=c, label=lab)
a1.axhline(0.52, color="gray", lw=0.8, ls=":")
a1.text(0.5, 0.535, "chance", fontsize=6, color="gray")
a1.set_xlabel("layer"); a1.set_ylabel("order-probe accuracy")
a1.set_ylim(0.4, 1.02); a1.legend(fontsize=7, frameon=False, loc="lower right")
a1.set_title("(a) which operation comes first?\n(unseen op-pairs held out)", fontsize=8)

fams = ["MAP", "FILTER", "REORDER"]
rows0 = json.load(open(PRB / "probes_1930" / "labels.json"))
cdc_tr = [r for r in rows0 if r["cell"].startswith("cdc") and not r["ood"]]
cdc_te = [r for r in rows0 if r["cell"].startswith("cdc") and r["ood"]]
maj, tfid = [], []
for f in fams:
    yte = np.array([int(f in r["families"]) for r in cdc_te])
    maj.append(max(yte.mean(), 1 - yte.mean()))
    ytr = [int(f in r["families"]) for r in cdc_tr]
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2),
                         LogisticRegression(max_iter=2000))
    pipe.fit([r["nl"] for r in cdc_tr], ytr)
    tfid.append(pipe.score([r["nl"] for r in cdc_te], yte))
x = np.arange(len(fams)); w = 0.3
for i, (m, c, lab) in enumerate([("1930", C1930, "talkie-1930"), ("web", CWEB, "talkie-web")]):
    j = json.load(open(PRB / f"probes_{m}" / "probes_X_last.json"))
    i20 = j["layers"].index(20)
    v = [j["probes"][f"P3_transfer_{f}"]["layer_acc"][i20] for f in fams]
    a2.bar(x + (i - 0.5) * w, v, w * 0.9, color=c, label=lab)
a2.plot(x, maj, "k_", ms=16, label="majority class")
a2.plot(x, tfid, "kx", ms=6, label="TF-IDF transfer")
a2.set_xticks(x); a2.set_xticklabels(fams, fontsize=7)
a2.set_ylabel("ID$\\rightarrow$OOD probe accuracy (L20)")
a2.set_ylim(0.4, 1.02); a2.legend(fontsize=6, frameon=False)
a2.set_title("(b) which operations are needed?\n(trained ID, tested OOD)", fontsize=8)
save(fig, "fig_probes")

# ---------- fig 5: error mix, talkie cdc ICL vs SFT ----------
fig, ax = plt.subplots(figsize=(3.3, 2.0))
conds = [("ICL 8-shot", summ("1930_cdc_ood_py_8shot")),
         ("SFT-500", summ("eval_sft_1930_cdc_test_ood"))]
kinds = ["parse_fail", "wrong_op_set", "right_ops_wrong_order", "constant_error"]
labels = ["does not parse", "wrong operations", "right ops, wrong order", "wrong constants"]
colors = ["#888888", "#d95f02", "#7570b3", "#1b9e77"]
y = np.arange(len(conds))
left = np.zeros(len(conds))
for k, lab, c in zip(kinds, labels, colors):
    v = np.array([cond["part"].get("errors", {}).get(k, 0) / cond["part"]["n"]
                  for _, cond in conds])
    ax.barh(y, v, left=left, color=c, label=lab, height=0.5)
    left += v
pass_v = np.array([cond["part"]["exec_pass"] for _, cond in conds])
ax.barh(y, pass_v, left=left, color="#e6e6e6", label="correct", height=0.5)
ax.set_yticks(y); ax.set_yticklabels([n for n, _ in conds], fontsize=8)
ax.set_xlabel("fraction of cdc OOD items (talkie-1930)")
ax.set_xlim(0, 1); ax.legend(fontsize=6, frameon=False, ncol=2)
save(fig, "fig_errors")
print("done ->", OUT)
