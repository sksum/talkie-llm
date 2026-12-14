"""Figures for the paper, from results/graded.jsonl (run analyze_results.py first).

    python make_figures.py                    # writes results/figures/*.pdf and *.png

  fig1_fewshot     pass rate against number of examples in the prompt, per test split
  fig2_finetune    pass rate against number of fine-tuning examples, per test split
  fig3_errors      what goes wrong, as a share of all test items: zero-shot, 8 in the prompt, fine-tuned
  fig4_rq3         the same 2/4/8 examples in the prompt or by fine-tuning, Python and renamed
  fig8_depth       pass rate against program depth after fine-tuning on 50 and 500
  fig9_syntax      valid syntax vs correct programs against number of fine-tuning examples

    python make_figures.py --graded results/listlang/graded.jsonl --out results/listlang/figures

  fig5_listlang_curve   LISTLANG len split: pass rate against fine-tuning examples (RQ1)
  fig6_listlang_splits  LISTLANG composition splits, 8 examples in the prompt vs fine-tuned on 500
  fig7_listlang_rq3     LISTLANG cdc split: the same 2/4/8 examples in the prompt or by fine-tuning

Error bars are 95% bootstrap intervals over structures (several seeds: the range across seeds).
The copy baseline is deterministic and has none.
Figures skip whatever has not been run yet.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_results import interval, mean
from dataset import LISTLANG_SPLITS, TEST_SPLITS

# Validated colour-blind-safe categorical slots (dataviz reference palette), in fixed order.
# Same colours, markers and line styles as the team's LISTLANG RQ1 figures.
MODEL_COLORS = {"talkie-1930": "#B65C00", "talkie-web": "#1764A3"}
MODEL_STYLES = {"talkie-1930": ("o", "--"), "talkie-web": ("s", "-")}
REFERENCE_COLOR = "#00b894"  # the modern reference model
METHOD_COLORS = {"prompt": "#00b894", "fine-tune": "#6a4ce2"}
BASELINE = "#666666"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NAMES = {"talkie-1930": "talkie-1930 (vintage)", "talkie-web": "talkie-web (modern)",
         "copy_edit": "copy + swap numbers"}
SPLIT_NAMES = {"single": "Single operation", "seen": "Seen pair", "new_combo": "Unseen pair",
               "new_order": "Reversed order", "longer": "Longer (3–4 ops)", "all": "All test items",
               "ll_len_id": "LISTLANG len · familiar depth", "ll_len_ood": "LISTLANG len · deeper (OOD)",
               "ll_cdc_ood": "cdc (new concept pairs)", "ll_sco_ood": "sco (swapped order)",
               "ll_cno_ood": "cno (op only seen alone)", "ll_aof_ood": "aof (untrained mirror op)"}
ERRORS = [  # (label, error codes), in stacking order
    ("Correct", {None}),
    ("No function", {"no_function", "wrong_dialect"}),
    ("Syntax error", {"syntax"}),
    ("Wrong signature", {"wrong_signature"}),
    ("Crash or timeout", {"runtime", "timeout", "forbidden"}),
    ("Skipped or misordered step", {"did_nothing", "skipped_step", "wrong_order"}),
    ("Wrong number", {"wrong_number"}),
    ("Other wrong output", {"other_wrong"}),
]
ERROR_COLORS = ["#008a17", "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2", "#ec4647"]

plt.rcParams.update({
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK_2, "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8, "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True,
    "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "pdf.fonttype": 42,
})


def model_color(model):
    return MODEL_COLORS.get(model, REFERENCE_COLOR)


def model_name(model):
    return NAMES.get(model, model.removeprefix("hf:").split("/")[-1] + " (code model)")


def point(rows):
    """(mean, lower error, upper error) over items; several seeds give their range instead."""
    by_seed = defaultdict(list)
    for r in rows:
        by_seed[r["seed"]].append(r)
    if len(by_seed) > 1:
        means = [mean(x["passed"] for x in rs) for rs in by_seed.values()]
        m = mean(means)
        return m, m - min(means), max(means) - m
    m = mean(r["passed"] for r in rows)
    low, high = interval(rows)
    return m, m - low, high - m


def model_style(model):
    return MODEL_STYLES.get(model, ("D", "-"))


def line(ax, xs, rows_per_x, color, label, style="-", bars=True, marker="o"):
    pts = [(x, point(rows)) for x, rows in zip(xs, rows_per_x) if rows]
    if not pts:
        return
    x = [p[0] for p in pts]
    y = [p[1][0] for p in pts]
    if bars:
        ax.vlines(x, [p[1][0] - p[1][1] for p in pts], [p[1][0] + p[1][2] for p in pts],
                  color=color, linewidth=1, zorder=2)
    ax.plot(x, y, color=color, linestyle=style, label=label, marker=marker, markersize=6,
            markeredgecolor="white", markeredgewidth=1.5, zorder=3)


def finish_panel(ax, title, xs, xlabel):
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels([str(x) for x in xs])
    ax.set_xlabel(xlabel)
    ax.tick_params(length=0)


def save(fig, out, name, legend_axes):
    handles, labels = legend_axes.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / name}.pdf")


def select(rows, split=None, **where):
    return [r for r in rows if (split in (None, "all") or r["split"] == split)
            and all(r[k] == v for k, v in where.items())]


def models_in(rows):
    found = {r["model"] for r in rows if r["model"] not in ("copy", "copy_edit")}
    return sorted(found, key=lambda m: (m not in MODEL_COLORS, m))


def fig_fewshot(rows, out):
    ks = [0, 2, 4, 8]
    fig, axes = plt.subplots(1, len(TEST_SPLITS), figsize=(11, 2.8), sharey=True)
    for ax, split in zip(axes, TEST_SPLITS):
        for m in models_in(rows):
            per_k = [select(rows, split, model=m, task="program", dialect="python", sft=0, k=k,
                            mode="covering" if k else "none") for k in ks]
            mk, ls = model_style(m)
            line(ax, range(len(ks)), per_k, model_color(m), model_name(m), style=ls, marker=mk)
        per_k = [select(rows, split, model="copy_edit", dialect="python", k=k, mode="covering")
                 if k else [] for k in ks]
        line(ax, range(len(ks)), per_k, BASELINE, NAMES["copy_edit"], style=":", bars=False)
        finish_panel(ax, SPLIT_NAMES[split], ks, "examples in prompt")
    axes[0].set_ylabel("programs correct")
    save(fig, out, "fig1_fewshot", axes[0])


def fig_finetune(rows, out):
    sizes = [0, 50, 200, 500]
    fig, axes = plt.subplots(1, len(TEST_SPLITS), figsize=(11, 2.8), sharey=True)
    for ax, split in zip(axes, TEST_SPLITS):
        for m in [m for m in models_in(rows) if m in MODEL_COLORS]:
            per_n = [select(rows, split, model=m, task="program", dialect="python", k=0, sft=n)
                     for n in sizes]
            mk, ls = model_style(m)
            line(ax, range(len(sizes)), per_n, model_color(m), model_name(m), style=ls, marker=mk)
        finish_panel(ax, SPLIT_NAMES[split], sizes, "fine-tuning examples")
    axes[0].set_ylabel("programs correct")
    save(fig, out, "fig2_finetune", axes[0])


def fig_errors(rows, out):
    setups = []
    for m in models_in(rows):
        if m not in MODEL_COLORS:
            continue
        for name, where in (("zero-shot", dict(k=0, sft=0)), ("8 examples in prompt", dict(k=8, mode="covering", sft=0)),
                            ("fine-tuned on 50", dict(k=0, sft=50)), ("fine-tuned on 500", dict(k=0, sft=500))):
            chosen = select(rows, None, model=m, task="program", dialect="python", **where)
            if chosen:
                setups.append((f"{model_name(m)} · {name}", chosen))
    if not setups:
        return
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(setups) + 1.4))
    for y, (_, chosen) in enumerate(setups):
        left = 0.0
        for (label, codes), color in zip(ERRORS, ERROR_COLORS):
            share = mean((r["error"].split(":")[0] if r["error"] else None) in codes for r in chosen)
            ax.barh(y, share, left=left, height=0.6, color=color, edgecolor="white", linewidth=1.5,
                    label=label if y == 0 else None)
            if share >= 0.08:  # print the share only where it fits
                ax.text(left + share / 2, y, f"{share:.0%}", ha="center", va="center", fontsize=7,
                        color="#0b0b0b" if color == "#f2a600" else "white")
            left += share
    ax.set_yticks(range(len(setups)))
    ax.set_yticklabels([s for s, _ in setups])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.grid(False)
    ax.tick_params(length=0)
    ax.set_title("Outcomes on all 415 test items (fine-tuned: all seeds pooled)", fontsize=9, loc="left")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig3_errors.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / 'fig3_errors'}.pdf")


DEPTHS = [("1", lambda r: r["split"] == "single"), ("2 seen", lambda r: r["split"] == "seen"),
          ("2 unseen", lambda r: r["split"] == "new_combo"),
          ("3", lambda r: r["split"] == "longer" and r["depth"] == 3),
          ("4", lambda r: r["split"] == "longer" and r["depth"] == 4)]


def fig_depth(rows, out):
    """Pass rate by number of operations; bars are the range across seeds."""
    models = [m for m in models_in(rows) if m in MODEL_COLORS]
    sizes = [n for n in (50, 500) if any(r["sft"] == n for r in rows)]
    if not models or not sizes:
        return
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.6 * len(sizes), 2.8), sharey=True, squeeze=False)
    for ax, n in zip(axes[0], sizes):
        for m in models:
            chosen = select(rows, None, model=m, task="program", dialect="python", k=0, sft=n)
            mk, ls = model_style(m)
            line(ax, range(len(DEPTHS)), [[r for r in chosen if keep(r)] for _, keep in DEPTHS],
                 model_color(m), model_name(m), style=ls, marker=mk)
        finish_panel(ax, f"fine-tuned on {n}", [d for d, _ in DEPTHS], "operations in the program")
    axes[0][0].set_ylabel("programs correct")
    save(fig, out, "fig8_depth", axes[0][0])


def fig_syntax(rows, out):
    """Does valid syntax come before correct behaviour? Bars are the range across seeds."""
    models = [m for m in models_in(rows) if m in MODEL_COLORS]
    sizes = [n for n in (0, 2, 4, 8, 50, 200, 500) if any(r["sft"] == n for r in rows)]
    if not models or len(sizes) < 2:
        return
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 2.8), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        per_n = [select(rows, None, model=m, task="program", dialect="python", k=0, sft=n) for n in sizes]
        valid = [[{**r, "passed": bool(r["syntax_ok"])} for r in rs] for rs in per_n]
        line(ax, range(len(sizes)), valid, model_color(m), "valid syntax", style=":", marker="^")
        line(ax, range(len(sizes)), per_n, model_color(m), "correct program", style="-", marker="o")
        finish_panel(ax, model_name(m), sizes, "fine-tuning examples")
    axes[0][0].set_ylabel("share of test items")
    save(fig, out, "fig9_syntax", axes[0][0])


def fig_rq3(rows, out, split=None, name="fig4_rq3"):
    sizes = [2, 4, 8]
    models = [m for m in models_in(rows) if m in MODEL_COLORS]
    if not models:
        return
    fig, axes = plt.subplots(len(models), 2, figsize=(7, 2.6 * len(models)), sharey=True, squeeze=False)
    for row, m in zip(axes, models):
        for ax, dialect in zip(row, ("python", "renamed")):
            prompt = [select(rows, split, model=m, task="program", dialect=dialect, k=n, mode="fixed",
                             sft=0) for n in sizes]
            tuned = [select(rows, split, model=m, task="program", dialect=dialect, k=0, sft=n)
                     for n in sizes]
            line(ax, range(3), prompt, METHOD_COLORS["prompt"], "examples in the prompt")
            line(ax, range(3), tuned, METHOD_COLORS["fine-tune"], "fine-tuned on the examples")
            title = "Python" if dialect == "python" else "Renamed keywords"
            finish_panel(ax, f"{model_name(m)} · {title}", sizes, "training examples (the same ones)")
        row[0].set_ylabel("programs correct\n" + ("(all test items)" if split is None
                                                  else f"({SPLIT_NAMES.get(split, split)})"))
    save(fig, out, name, axes[0][0])


def fig_listlang_curve(rows, out):
    sizes = [0, 50, 200, 500]
    splits = ["ll_len_id", "ll_len_ood"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
    for ax, split in zip(axes, splits):
        for m in [m for m in models_in(rows) if m in MODEL_COLORS]:
            per_n = [select(rows, split, model=m, task="program", dialect="python", k=0, sft=n)
                     for n in sizes]
            mk, ls = model_style(m)
            line(ax, range(len(sizes)), per_n, model_color(m), model_name(m), style=ls, marker=mk)
        finish_panel(ax, SPLIT_NAMES[split], sizes, "fine-tuning examples")
    axes[0].set_ylabel("programs correct")
    save(fig, out, "fig5_listlang_curve", axes[0])


def fig_listlang_splits(rows, out):
    """One dot per model and split, for prompting and for fine-tuning; bars are 95% intervals."""
    splits = [f"ll_{s}_ood" for s in LISTLANG_SPLITS]
    methods = (("8 examples in the prompt", dict(k=8, mode="covering", sft=0)),
               ("fine-tuned on 500", dict(k=0, sft=500)))
    models = [m for m in models_in(rows) if m in MODEL_COLORS]
    if not models:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8), sharey=True)
    for ax, (title, where) in zip(axes, methods):
        for j, m in enumerate(models):
            offset = (j - (len(models) - 1) / 2) * 0.22
            mk, _ = model_style(m)
            for x, split in enumerate(splits):
                chosen = select(rows, split, model=m, task="program", dialect="python", **where)
                if not chosen:
                    continue
                y, lo, hi = point(chosen)
                ax.vlines(x + offset, y - lo, y + hi, color=model_color(m), linewidth=1, zorder=2)
                ax.plot(x + offset, y, marker=mk, color=model_color(m), markersize=6, linestyle="none",
                        markeredgecolor="white", markeredgewidth=1.5, zorder=3,
                        label=model_name(m) if x == 0 else None)
        finish_panel(ax, title, [s.split("_")[1] for s in splits], "LISTLANG split (held-out part)")
    axes[0].set_ylabel("programs correct\n(held-out compositions)")
    save(fig, out, "fig6_listlang_splits", axes[0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--graded", default="results/graded.jsonl")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(args.graded)]
    rows = [r for r in rows if not r["split"].startswith("dev")]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(r["split"].startswith("ll_") for r in rows):
        fig_listlang_curve(rows, out)
        fig_listlang_splits(rows, out)
        fig_rq3(rows, out, split="ll_cdc_ood", name="fig7_listlang_rq3")
    else:
        for make in (fig_fewshot, fig_finetune, fig_errors, fig_rq3, fig_depth, fig_syntax):
            make(rows, out)
