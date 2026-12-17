"""Hyper-parameter sensitivity of MS-DBO (one-factor-at-a-time) on the 23 classical functions.

Default setting:  s2_gain=0.75, s2_exp=1.5, s3_scale=0.08, levy_beta=1.5
Each row of CONFIGS changes exactly one of them.

Usage:  python sensitivity.py [--runs 10] [--pop 30] [--iters 300] [--workers 4]
Output: results/sensitivity_runs.csv, results/sensitivity.md, results/latex/tab_sensitivity.tex
"""
import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
sys.path.insert(0, HERE)

from benchmarks import get_suite   # noqa: E402
from optimizers import optimize    # noqa: E402
import stats as st                 # noqa: E402

CONFIGS = [
    ("MSDBO (default)", {}),
    ("s2_gain=0.50", {"s2_gain": 0.50}),
    ("s2_gain=1.00", {"s2_gain": 1.00}),
    ("s2_exp=1.0", {"s2_exp": 1.0}),
    ("s2_exp=2.0", {"s2_exp": 2.0}),
    ("s3_scale=0.04", {"s3_scale": 0.04}),
    ("s3_scale=0.16", {"s3_scale": 0.16}),
    ("levy_beta=1.0", {"levy_beta": 1.0}),
    ("levy_beta=2.0", {"levy_beta": 2.0}),
]


def _worker(task):
    fi, ci, run, pop, iters, seed = task
    suite = get_suite("classic", 30)
    name, d, lb, ub, _fstar, fn = suite[fi]
    label, kw = CONFIGS[ci]
    _, fbest, _ = optimize("MSDBO", fn, lb, ub, d, pop, iters, seed + 104729 * run, **kw)
    return {"func": name, "config": label, "run": run, "best": float(fbest)}


def _avg_ranks(means):
    k = len(means)
    order = sorted(range(k), key=lambda i: means[i])
    rk = [0.0] * k
    i = 0
    while i < k:
        j = i
        while j + 1 < k and abs(means[order[j + 1]] - means[order[i]]) <= 1e-12 * max(1.0, abs(means[order[i]])):
            j += 1
        avg = (i + j + 2) / 2.0
        for t in range(i, j + 1):
            rk[order[t]] = avg
        i = j + 1
    return rk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--pop", type=int, default=30)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20260003)
    a = ap.parse_args()

    suite = get_suite("classic", 30)
    n_f = len(suite)
    tasks = [(fi, ci, r, a.pop, a.iters, a.seed)
             for fi in range(n_f) for ci in range(len(CONFIGS)) for r in range(a.runs)]
    os.makedirs(RES, exist_ok=True)
    out_csv = os.path.join(RES, "sensitivity_runs.csv")
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(_worker, tasks, chunksize=8), 1):
            rows.append(r)
            if i % 400 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)}  ({time.time() - t0:.0f}s)", flush=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["func", "config", "run", "best"])
        w.writeheader()
        w.writerows(rows)

    # ---------------- summary ----------------
    labels = [c[0] for c in CONFIGS]
    funcs = []
    data = {}
    for r in rows:
        if r["func"] not in funcs:
            funcs.append(r["func"])
        data.setdefault((r["func"], r["config"]), []).append(r["best"])

    ranks = []
    wins = {c: 0 for c in labels}
    for f in funcs:
        means = [float(np.mean(data[(f, c)])) for c in labels]
        ranks.append(_avg_ranks(means))
        mn = min(means)
        for c, m in zip(labels, means):
            if abs(m - mn) <= 1e-12 * max(1.0, abs(mn)):
                wins[c] += 1
    avg_rank = np.mean(ranks, axis=0)
    chi2, p, _ = st.friedman(ranks)

    lines = ["# MS-DBO hyper-parameter sensitivity (23 classical functions, dim=30)", "",
             f"runs={a.runs}, pop={a.pop}, iters={a.iters}, seed={a.seed}; "
             f"one factor changed at a time; default: s2_gain=0.75, s2_exp=1.5, s3_scale=0.08, levy_beta=1.5", "",
             "| Config | Avg rank | Best-or-tied funcs | #p<0.05 vs default (Wilcoxon) |",
             "|---|---|---|---|"]
    for i, c in enumerate(labels):
        sig = 0
        for f in funcs:
            pv = st.wilcoxon_signed_rank(data[(f, "MSDBO (default)")], data[(f, c)])
            if pv < 0.05:
                sig += 1
        lines.append(f"| {c} | {avg_rank[i]:.3f} | {wins[c]}/{n_f} | {sig}/{n_f} |")
    lines += ["", f"Friedman chi2 = {chi2:.3f}, p = {p:.3e} ({len(funcs)} functions, {len(labels)} configurations)"]
    with open(os.path.join(RES, "sensitivity.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # LaTeX table
    os.makedirs(os.path.join(RES, "latex"), exist_ok=True)
    trows = []
    for i, c in enumerate(labels):
        sig = 0
        for f in funcs:
            if st.wilcoxon_signed_rank(data[(f, "MSDBO (default)")], data[(f, c)]) < 0.05:
                sig += 1
        trows.append(f"{c.replace('_', chr(92) + '_')} & {avg_rank[i]:.3f} & {wins[c]}/{n_f} & {sig}/{n_f} \\\\")
    tab = "\n".join([
        "\\begin{table}[htbp]", "\\centering",
        "\\caption{Hyper-parameter sensitivity of MS-DBO on the 23 classical functions (dim=30, pop=30, 300 iterations, 10 runs)}",
        "\\label{tab:sensitivity}", "\\small",
        "\\begin{tabular}{lccc}", "\\toprule",
        "Configuration & Average rank & Best-or-tied & $p<0.05$ vs.\\ default \\\\", "\\midrule",
        *trows,
        "\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    with open(os.path.join(RES, "latex", "tab_sensitivity.tex"), "w", encoding="utf-8") as f:
        f.write(tab)


if __name__ == "__main__":
    main()
