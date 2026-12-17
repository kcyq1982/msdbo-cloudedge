"""Generate the extra publication figures (convergence, distribution, Gantt, framework).

Usage:  python make_figures.py [--quick]
Output: ../results/figs/*.png  (+ copy of the framework diagram)
"""
import argparse
import csv
import heapq
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
FIGS = os.path.join(RES, "figs")
sys.path.insert(0, HERE)

from benchmarks import get_suite            # noqa: E402
from optimizers import optimize, ALGORITHMS  # noqa: E402
from scheduling import CloudEdge, make_objective, decode, WEIGHTS  # noqa: E402
from dax import load_dax                    # noqa: E402

ALGOS = ["PSO", "GWO", "WOA", "SMA", "DBO", "MSDBO"]
COLORS = {"PSO": "#1f77b4", "GWO": "#ff7f0e", "WOA": "#2ca02c", "SMA": "#d62728",
          "DBO": "#9467bd", "MSDBO": "#111111"}
STYLES = {"PSO": "-", "GWO": "--", "WOA": "-.", "SMA": ":", "DBO": (0, (3, 1, 1, 1)), "MSDBO": "-"}


# --------------------------------------------------------------------------
# 1. convergence on two classical functions
# --------------------------------------------------------------------------
def fig_convergence_bench(runs=5, iters=500, pop=30):
    suite = {f[0]: f for f in get_suite("classic", 30)}
    picks = ["F9_Rastrigin", "F5_Rosenbrock"]
    fig, axes = plt.subplots(1, len(picks), figsize=(10, 3.8), dpi=200)
    for ax, fname in zip(axes, picks):
        name, d, lb, ub, fstar, fn = suite[fname]
        for algo in ALGOS:
            curves = []
            for r in range(runs):
                _, _, curve = optimize(algo, fn, lb, ub, d, pop, iters, 20260701 + 7919 * r)
                curves.append(curve)
            m = np.mean(curves, axis=0)
            ax.plot(np.arange(1, iters + 1), np.maximum(m - fstar, 1e-12), color=COLORS[algo],
                    linestyle=STYLES[algo], lw=1.6, label=algo)
        ax.set_yscale("log")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Mean best-so-far gap to f*" if fname == picks[0] else "")
        ax.set_title(name.replace("_", " "), fontsize=10)
        ax.grid(alpha=0.3, which="both")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = os.path.join(FIGS, "fig_convergence_bench.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("written", out)


# --------------------------------------------------------------------------
# 2. convergence on two DAX scheduling scenarios
# --------------------------------------------------------------------------
def fig_convergence_sched(runs=3, iters=150, pop=30):
    scen = [("Montage", 100), ("Epigenomics", 100)]
    fig, axes = plt.subplots(1, len(scen), figsize=(10, 3.8), dpi=200)
    for ax, (kind, sz) in zip(axes, scen):
        wf = load_dax(kind, sz)
        env = CloudEdge()
        fun, lb, ub, ref = make_objective(wf, env)
        for algo in ALGOS:
            curves = []
            for r in range(runs):
                _, _, curve = optimize(algo, fun, lb, ub, wf.n, pop, iters, 20260702 + 7919 * r)
                curves.append(curve)
            m = np.mean(curves, axis=0)
            ax.plot(np.arange(1, iters + 1), m, color=COLORS[algo], linestyle=STYLES[algo],
                    lw=1.6, label=algo)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Mean best-so-far composite fitness" if kind == "Montage" else "")
        ax.set_title(f"{kind}_{sz} (n={wf.n})", fontsize=10)
        ax.grid(alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = os.path.join(FIGS, "fig_convergence_sched.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("written", out)


# --------------------------------------------------------------------------
# 3. distribution of final fitness over the 20 runs (3 large scenarios)
# --------------------------------------------------------------------------
def fig_sched_box():
    path = os.path.join(RES, "sched_runs.csv")
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    picks = [("Montage", 1000), ("Epigenomics", 997), ("Sipht", 968)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), dpi=200)
    for ax, (kind, n) in zip(axes, picks):
        data = []
        for a in ALGOS:
            vals = [float(r["fitness"]) for r in rows if r["kind"] == kind and int(r["n"]) == n and r["algo"] == a]
            data.append(vals)
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=True,
                        medianprops=dict(color="black", lw=1.2))
        for patch, a in zip(bp["boxes"], ALGOS):
            patch.set_facecolor(COLORS[a] if a != "MSDBO" else "#bfbfbf")
            patch.set_alpha(0.65)
            patch.set_edgecolor("black")
        for patch, a in zip(bp["boxes"], ALGOS):
            patch.set_facecolor(COLORS[a] if a != "MSDBO" else "#bfbfbf")
        ax.set_xticklabels(ALGOS, rotation=25, fontsize=8)
        ax.set_title(f"{kind} (n={n})", fontsize=10)
        ax.set_ylabel("Final fitness (lower is better)" if kind == "Montage" else "")
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(FIGS, "fig_sched_box.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("written", out)


# --------------------------------------------------------------------------
# 4. Gantt chart of the MS-DBO schedule on Montage_100
# --------------------------------------------------------------------------
def _decode_trace(x, wf, env):
    n = wf.n
    nodes = env.n_nodes
    node = np.minimum((x[:n] * nodes).astype(np.int64), nodes - 1).tolist()
    finish = [0.0] * n
    start = [0.0] * n
    slots = [[0.0] * c for c in env.cap]
    assign = [0.0] * n
    for u in wf.order:
        k = node[u]
        r = 0.0
        for p in wf.preds[u]:
            t = finish[p]
            if node[p] != k:
                tt = wf.out_size[p] / (env.bw_ec if (k == env.cloud_idx or node[p] == env.cloud_idx) else env.bw_ee)
                t += tt
            if t > r:
                r = t
        avail = slots[k][0]
        st = r if r > avail else avail
        dur = wf.workload[u] / env.speed[k]
        fin = st + dur
        heapq.heapreplace(slots[k], fin)
        finish[u] = fin
        start[u] = st
        assign[u] = k
    return np.array(assign), np.array(start), np.array(finish)


def fig_gantt(kind="Montage", size=100, iters=150, pop=30):
    wf = load_dax(kind, size)
    env = CloudEdge()
    fun, lb, ub, ref = make_objective(wf, env)
    gbest, fbest, _ = optimize("MSDBO", fun, lb, ub, wf.n, pop, iters, 20260703)
    node, start, finish = _decode_trace(gbest, wf, env)
    labels = ["Edge 0", "Edge 1", "Edge 2", "Edge 3", "Cloud"]
    colors = plt.cm.tab20(np.linspace(0, 1, 20))
    fig, ax = plt.subplots(figsize=(11, 3.4), dpi=200)
    for i in range(wf.n):
        k = int(node[i])
        ax.barh(k, finish[i] - start[i], left=start[i], height=0.72,
                color=colors[i % 20], edgecolor="none")
    ax.set_yticks(range(5))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Time (s)")
    ax.set_title(f"MS-DBO schedule on {kind}_{size} (n={wf.n}, fitness={fbest:.4f}, "
                 f"makespan={finish.max():.1f} s, cloud makespan baseline={ref['makespan']:.1f} s)", fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(FIGS, "fig_gantt.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("written", out)


# --------------------------------------------------------------------------
# 5. framework schematic (matplotlib vector, editable)
# --------------------------------------------------------------------------
def fig_framework():
    fig, ax = plt.subplots(figsize=(13, 5.4), dpi=220)
    ax.set_xlim(0, 130)
    ax.set_ylim(0, 54)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, fs=8.5):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                           linewidth=1.1, facecolor=fc, edgecolor=ec)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="center", fontsize=fs + 1.2,
                fontweight="bold")
        ax.text(x + w / 2, y + (h - 3.4) / 2, body, ha="center", va="center", fontsize=fs,
                linespacing=1.35)

    def arrow(x1, y1, x2, y2, label="", color="#444444"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
                                     linewidth=1.3, color=color))
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.6, label, ha="center", fontsize=7.5, color="#222222")

    # Panel A: problem
    ax.text(2, 49, "A. Cloud-edge offloading problem", fontsize=9.5, fontweight="bold")
    box(2, 22, 30, 22, "Workflow DAG",
        "real Pegasus DAX\n(Montage, CyberShake,\nEpigenomics, Inspiral, Sipht)\n"
        "tasks i: workload w_i, output d_i\nprecedence edges (u -> v)\ntasks: 24 - 1000",
        "#eaf2fb", "#4c78a8")
    box(2, 4, 30, 14, "Resources",
        "4 heterogeneous edge servers\n+ 1 cloud centre (5 nodes)\n"
        "speed / power / price / slots\nbw_ee = 50 MB/s, bw_ec = 10 MB/s",
        "#eaf2fb", "#4c78a8")
    arrow(17, 22, 17, 18)

    # Panel B: decoder
    ax.text(37, 49, "B. Encoding & decoder", fontsize=9.5, fontweight="bold")
    box(37, 20, 26, 24, "Continuous encoding",
        "x in [0,1]^n  (n = number of tasks)\nnode_i = min(floor(5 x_i), 4)\n\n"
        "static task order:\n(topological level asc,\n upward rank desc)\n\n"
        "F(x) = 0.4 MS/MS_ref + 0.2 C/C_ref\n+ 0.2 E/E_ref + 0.2 (1 - LB)",
        "#eef7ee", "#59a14f")
    ax.text(50, 17.4, "schedule -> 4 metrics -> scalar fitness", ha="center", fontsize=7.5, color="#333333")

    # Panel C: MS-DBO
    ax.text(68, 49, "C. Proposed MS-DBO", fontsize=9.5, fontweight="bold")
    box(68, 25, 27, 19, "Baseline DBO",
        "ball-rolling / dancing (20%)\nbreeding (20%), small (25%)\nthief beetles (35%)\ngreedy selection + gbest",
        "#fdf1e6", "#e8853c")
    box(68, 3, 8.6, 16, "S1", "chaotic\ninit +\nopposition", "#f6e8f7", "#8e44ad", fs=7.5)
    box(78.5, 3, 8.6, 16, "S2", "adaptive\nweight\nw(t)", "#f6e8f7", "#8e44ad", fs=7.5)
    box(89, 3, 8.6, 16, "S3", "annealed\nLevy +\nelite OBL", "#f6e8f7", "#8e44ad", fs=7.5)
    for x in (72.3, 82.8, 93.3):
        arrow(x, 19.2, x, 24.6)
    ax.text(68.5, 1.2, "ablation: full / noS1 / noS2 / noS3", fontsize=7.2, color="#444444")

    # Panel D: outputs
    ax.text(101, 49, "D. Validation and outputs", fontsize=9.5, fontweight="bold")
    box(101, 27, 27, 17, "Benchmarks",
        "23 classical + 29 CEC2017\n(52 functions, dim = 30)\n"
        "6 metaheuristics + 3 ablations\nFriedman / Wilcoxon (alpha=0.05)",
        "#fff4e6", "#d97b16")
    box(101, 4, 27, 19, "Scheduling evaluation",
        "5 DAX families x 4 scales\n= 20 scenarios x 20 runs\n"
        "makespan, cost, energy,\nload balance, composite fitness\nFriedman rank 1.25 (16/20 wins)",
        "#fff4e6", "#d97b16")
    arrow(95, 34, 100.4, 34)
    arrow(95, 12, 100.4, 12)
    ax.text(65, 52.4, "Objective-weighted selection of encoding -> decoder -> fitness -> MS-DBO loop",
            fontsize=8, style="italic", color="#555555")

    fig.tight_layout()
    out = os.path.join(FIGS, "fig_framework.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("written", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.makedirs(FIGS, exist_ok=True)
    fig_framework()
    fig_sched_box()
    fig_gantt()
    if not a.quick:
        fig_convergence_bench(runs=5, iters=500, pop=30)
        fig_convergence_sched(runs=3, iters=150, pop=30)
