"""Plot measured learning curves, distributions, sensitivity and stress effects."""
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prepare import CFG, ROOT

RESULTS = ROOT / "results"
OUT = ROOT / "figures"
METHODS = CFG["main"]["methods"]
COLORS = ["#4c6474", "#1a7f75", "#ca6927", "#8d5577",
          "#3266a0", "#aa3a3a", "#6d761f", "#51479e"]


def read(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.21, axis="y")
    ax.set_axisbelow(True)


def out(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def trends(comparison):
    target = float(CFG["main"]["threshold"])
    learning = defaultdict(list)
    loss = defaultdict(list)
    lrs = {r["method"]: r["lr"] for r in comparison}
    for r in read("convergence.csv"):
        if r["variant"] == "grid" and r["lr"] == lrs[r["method"]] and r["validation_f1"]:
            learning[r["method"], int(r["step"])].append(float(r["validation_f1"]))
    for r in read("training_steps.csv"):
        if r["variant"] == "grid" and r["lr"] == lrs[r["method"]] and r["loss"]:
            loss[r["method"], (int(r["step"])-1)//20].append(float(r["loss"]))
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.8, 5.2), layout="constrained")
    for color, method in zip(COLORS, METHODS):
        steps = sorted(step for name, step in learning if name == method)
        values = [learning[method, step] for step in steps]
        a.plot(steps, [np.mean(y) for y in values], marker="o", ms=3, color=color, label=method)
        a.fill_between(steps, [min(y) for y in values], [max(y) for y in values], color=color, alpha=.05)
        spans = sorted(k for name, k in loss if name == method)
        b.plot([k*20+10 for k in spans], [np.mean(loss[method, k]) for k in spans], color=color)
    a.axhline(target, color="#222222", ls=":", lw=1.2, label=f"Порог {target:.2f}")
    a.set(ylabel="Macro-F1 (validation)", xlim=(0, 360))
    b.set(xlabel="Шаг обновления", ylabel="BCE (train)", xlim=(0, 360))
    for ax in (a, b):
        style(ax)
    a.legend(ncol=5, fontsize=8, loc="lower center", bbox_to_anchor=(.5, 1))
    out(fig, "convergence")


def distribution(comparison):
    grouped = defaultdict(list)
    for r in read("test_runs.csv"):
        if r["test_f1"]:
            grouped[r["method"]].append(float(r["test_f1"]))
    fig, ax = plt.subplots(figsize=(7.8, 3.4), layout="constrained")
    for i, (color, r) in enumerate(zip(COLORS, comparison)):
        average = float(r["mean"])
        ax.errorbar(i, average, [[average-float(r["low"])], [float(r["high"])-average]], fmt="D",
                    c=color, ms=5, capsize=4, zorder=3)
        seen = grouped[r["method"]]
        ax.scatter(i+np.linspace(-.19,.19,len(seen)), seen, c=color, s=22, alpha=.57)
    ax.set(xticks=range(len(METHODS)), xticklabels=METHODS, ylabel="Macro-F1 (test)")
    style(ax)
    out(fig, "distributions")


def sensitive():
    variants = ["lr_x_third","lr_x3","batch_64","batch_256","decay_0","decay_0.1","iid_mixture","markov"]
    values = {(r["method"], r["variant"]): r for r in read("sensitivity.csv")}
    matrix = np.array([[float(values[m, v]["delta_mean"]) for v in variants] for m in METHODS]) * 100
    vmax = max(1., abs(matrix).max())
    fig, ax = plt.subplots(figsize=(7.8, 3.15), layout="constrained")
    heat = ax.imshow(matrix, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set(xticks=range(len(variants)), yticks=range(len(METHODS)), yticklabels=METHODS,
           xticklabels=["LR / 3","LR × 3","B=64","B=256","WD=0","WD=0,1","IID смесь","Марков"])
    for i in range(len(METHODS)):
        for j in range(len(variants)):
            char = "*" if int(values[METHODS[i], variants[j]]["unstable"]) else ""
            ax.text(j, i, f"{matrix[i,j]:+.2f}{char}".replace(".",","), ha="center", va="center",
                    color="white" if abs(matrix[i,j]) > vmax*.6 else "#171717", fontsize=9)
    fig.colorbar(heat, ax=ax, label="Δ Macro-F1, п. п.")
    out(fig, "sensitivity")


def noise_focus(selected):
    rows = [r for r in read("gradient_probes.csv") if r["method"] == selected]
    display = {"shuffle":"Перестановка","iid_mixture":"IID смесь","markov":"Марков"}
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 2.85), layout="constrained")
    for (regime, label), color in zip(display.items(), (COLORS[0], COLORS[3], COLORS[2])):
        for ax, metric in zip(axes, ("trace_cov", "vector_lag1")):
            by_step = {step: [float(r[metric]) for r in rows if r["regime"] == regime and int(r["step"]) == step]
                       for step in [0, 180, 360]}
            avg = [np.mean(v) for v in by_step.values()]
            ax.plot(list(by_step), avg, marker="o", label=label, color=color)
            ax.fill_between(list(by_step), [min(v) for v in by_step.values()],
                            [max(v) for v in by_step.values()], color=color, alpha=.10)
    axes[0].set_ylabel("След ковариации градиента")
    axes[1].set_ylabel("Лаг-1 центрированных векторов")
    axes[1].axhline(0, color="grey", lw=.8)
    for ax in axes:
        ax.set(xlabel="Шаг обучения", xticks=[0,180,360])
        style(ax)
    axes[0].legend(fontsize=8, frameon=False)
    out(fig, "gradient_noise")


def transfer():
    report = read("transfer/comparison.csv")
    fig, ax = plt.subplots(figsize=(7.8, 2.75), layout="constrained")
    friendly = {"ndcg5":"nDCG@5","recall5":"Recall@5","recall10":"Recall@10","mrr10":"MRR@10"}
    for i, r in enumerate(report):
        avg, lo, hi = [100*float(r[k]) for k in ("delta","low","high")]
        ax.errorbar(avg, i, xerr=[[avg-lo], [hi-avg]], fmt="D", color=COLORS[4], capsize=5)
    ax.axvline(0, color="grey", ls="--", lw=1)
    ax.set(xlabel=f"Δ ({report[0]['selected']} − {report[0]['baseline']}), п. п.",
           yticks=range(len(report)), yticklabels=[friendly[r["metric"]] for r in report])
    ax.invert_yaxis()
    style(ax)
    out(fig, "transfer")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    main = read("comparison.csv")
    trends(main)
    distribution(main)
    sensitive()
    import json
    selection = json.loads((RESULTS / "selection.json").read_text(encoding="utf-8"))
    noise_focus(selection["selected_method"])
    if (RESULTS / "transfer/comparison.csv").is_file():
        transfer()

