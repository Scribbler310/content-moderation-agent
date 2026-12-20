"""README figures from saved runs (no model calls).

    PYTHONUTF8=1 .venv-train/Scripts/python.exe -m scripts.make_figures

docs/img/familiar_vs_unfamiliar.png: every pipeline on the same 400 eval_v1 posts and 406 HateCheck cases.
docs/img/overrules.png: how often the classifier is wrong, and how often each agent overrules it,
by the classifier's confidence (HateCheck 406, from the replayed traces).
Colours: validated categorical slots 1 to 5 (light surface); every bar carries a value label because
slots 2 to 5 are below 3:1 contrast on white.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eval.confirm import correctness, ids_from, macro_f1, preds
from eval.disagreement import BINS, FLAGS, correct, load, tool
from eval.runs import load_eval

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "img"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PIPES = [  # (pipeline id, display name, colour): fixed order, colour follows the pipeline
    ("classifier", "Fine-tuned classifier\n(DeBERTa-v3-small)", "#257de0"),
    ("plain", "Plain prompt, 4B", "#f47230"),
    ("agent_v2", "Agent, 4B", "#00b894"),
    ("agent_v2-no_classifier_score", "Agent, 4B,\nno classifier tool", "#f2a600"),
    ("agent_v2@qwen3.5:9b", "Agent, 9B", "#ee7fac"),
]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK, "axes.edgecolor": AXIS})


def scores():
    sets = {"eval_v1": "data/eval/eval_v1_400.txt", "ood_hatecheck_v1": "data/eval/hatecheck_406.txt"}
    out = {}
    for ev, sub in sets.items():
        rows_all = {r["id"]: r for r in load_eval(ev)}
        rows = [rows_all[i] for i in ids_from(sub)]
        for p, _, _ in PIPES:
            pr = preds(p, ev)
            out[(p, ev)] = macro_f1(rows, pr) if ev == "eval_v1" else float(np.mean(correctness(rows, pr)))
    return out


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_familiar(sc):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    panels = [("eval_v1", "Familiar data: eval_v1 (400 posts)", "macro F1"),
              ("ood_hatecheck_v1", "Unfamiliar data: HateCheck (406 cases)", "accuracy (abusive or not)")]
    y = np.arange(len(PIPES))[::-1]
    for ax, (ev, title, xl) in zip(axes, panels):
        vals = [sc[(p, ev)] for p, _, _ in PIPES]
        best = int(np.argmax(vals))
        ax.barh(y, vals, height=0.62, color=[c for _, _, c in PIPES], edgecolor="white", linewidth=2)
        for yi, v, k in zip(y, vals, range(len(vals))):
            ax.text(v + 0.008, yi, f"{v:.3f}", va="center", fontsize=10, color=INK, fontweight="bold" if k == best else "normal")
        ax.set_xlim(0.5, 0.95)
        ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
        ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
        ax.set_xlabel(xl)
        style(ax)
    axes[0].set_yticks(y, [n for _, n, _ in PIPES])
    fig.suptitle("The classifier wins on familiar data and loses on unfamiliar data;\n"
                 "the 4B agent tracks it until its classifier tool is removed",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=INK)
    fig.text(0.01, 0.01, "x axis starts at 0.5. Same posts for every pipeline. 4B = Qwen3-4B, 9B = Qwen3.5-9B, both local.",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    fig.subplots_adjust(wspace=0.12)
    fig.savefig(OUT / "familiar_vs_unfamiliar.png", dpi=160, facecolor="white")
    plt.close(fig)


def overrule_by_bin():
    ev = "ood_hatecheck_v1"
    rows = {r["id"]: r for r in load_eval(ev)}
    ref = load("agent_v2", ev)
    models = {"agent_v2": ref, "agent_v2@qwen3.5:9b": load("agent_v2@qwen3.5-9b", ev)}
    fl = lambda lab: lab in FLAGS
    res = {"clf_wrong": [], "agent_v2": [], "agent_v2@qwen3.5:9b": [], "n": []}
    for lo, hi in BINS:
        ids = [i for i in ref if (c := tool(ref[i], "classifier_score")) and lo <= max(c["probs"].values()) < hi
               and correct(rows[i], c["top"]) >= 0]
        res["n"].append(int(len(ids)))
        res["clf_wrong"].append(np.mean([correct(rows[i], tool(ref[i], "classifier_score")["top"]) == 0 for i in ids]))
        for m, tr in models.items():
            res[m].append(np.mean([fl(tr[i]["label"]) != fl(tool(ref[i], "classifier_score")["top"]) for i in ids if i in tr]))
    return res


def fig_overrules(r):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    labels = [f"{lo:.2f} to {min(hi, 1):.2f}\n(n {n})" for (lo, hi), n in zip(BINS, map(int, r["n"]))]
    x = np.arange(len(BINS)); w = 0.26
    series = [("clf_wrong", "Classifier is wrong", "#257de0"),
              ("agent_v2", "Agent, 4B, overrules it", "#00b894"),
              ("agent_v2@qwen3.5:9b", "Agent, 9B, overrules it", "#ee7fac")]
    for k, (key, name, col) in enumerate(series):
        vals = np.array(r[key]) * 100
        ax.bar(x + (k - 1) * w, vals, width=w, color=col, edgecolor="white", linewidth=2, label=name)
        for xi, v in zip(x + (k - 1) * w, vals):
            ax.text(xi, v + 0.8, f"{v:.0f}%", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, labels)
    ax.set_xlabel("classifier's confidence in its top label")
    ax.set_ylabel("share of posts (%)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    ax.set_title("Below 0.95 confidence the classifier is wrong a quarter to a third of the time;\n"
                 "the 4B agent rarely overrules it; the 9B overrules about twice as often",
                 loc="left", fontsize=12, fontweight="bold", color=INK, pad=12)
    fig.text(0.01, 0.01, "HateCheck, 406 cases. Overrule = a different abusive-or-not decision from the classifier's top label. "
             "Overrules below 0.95 are 80% to 100% correct for both agents.", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "overrules.png", dpi=160, facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sc = scores()
    fig_familiar(sc)
    r = overrule_by_bin()
    fig_overrules(r)
    print({f"{p}|{e}": round(v, 3) for (p, e), v in sc.items()})
    print({k: [round(float(v), 3) for v in vs] for k, vs in r.items()})


if __name__ == "__main__":
    main()
