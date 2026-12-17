"""Generate camera-ready LaTeX (booktabs) tables from results/*.csv.

Usage:  python make_latex.py        ->  results/latex/*.tex
"""
import csv
import glob
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "latex")
sys.path.insert(0, HERE)
import stats as st  # noqa: E402

ALGO_ORDER = ["PSO", "GWO", "WOA", "SMA", "DBO", "MSDBO", "MSDBO_noS1", "MSDBO_noS2", "MSDBO_noS3"]


def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _mean(v):
    return sum(v) / len(v)


def _std(v):
    if len(v) < 2:
        return 0.0
    m = _mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def _fmt(x):
    if x == 0:
        return "0"
    a = abs(x)
    if a >= 1e4 or a < 1e-3:
        s = f"{x:.2e}"
        m, e = s.split("e")
        return f"${m}\\times10^{{{int(e)}}}$"
    return f"{x:.3f}"


def _cell(vals):
    return f"{_fmt(_mean(vals))}$\\pm${_fmt(_std(vals))}"


def _table(caption, label, colspec, header, rows, note=None):
    out = ["\\begin{table}[htbp]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
           "\\small", f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header, "\\midrule"]
    out += rows
    out += ["\\bottomrule", "\\end{tabular}", note or "", "\\end{table}"]
    return "\n".join([x for x in out if x != ""])


def load_bench():
    data, funcs, algos = {}, [], []
    for bf in sorted(glob.glob(os.path.join(RES, "bench_runs*.csv"))):
        for r in _read(bf):
            f, a = r["func"], r["algo"]
            if f not in funcs:
                funcs.append(f)
            if a not in algos:
                algos.append(a)
            data.setdefault((f, a), []).append(float(r["best"]))
    algos = [a for a in ALGO_ORDER if a in algos] + [a for a in algos if a not in ALGO_ORDER]
    return data, funcs, algos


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


def _ranks(data, funcs, algos):
    return [_avg_ranks([_mean(data[(f, a)]) for a in algos]) for f in funcs]


def bench_tables(data, funcs, algos):
    os.makedirs(OUT, exist_ok=True)
    header = "Function & " + " & ".join(a.replace("_", "\\_") for a in algos) + " \\\\"
    colspec = "l" + "c" * len(algos)
    groups = [("classic", [f for f in funcs if not f.startswith("CEC17")]),
              ("cec", [f for f in funcs if f.startswith("CEC17")])]
    for gname, gf in groups:
        if not gf:
            continue
        rows = []
        for f in gf:
            means = {a: _mean(data[(f, a)]) for a in algos}
            best = min(means.values())
            cells = []
            for a in algos:
                c = _cell(data[(f, a)])
                if abs(means[a] - best) <= 1e-12 * max(1.0, abs(best)):
                    c = "\\textbf{" + c + "}"
                cells.append(c)
            rows.append(f.replace("_", "\\_") + " & " + " & ".join(cells) + " \\\\")
        rk = _ranks(data, gf, algos)
        avg = [sum(r[i] for r in rk) / len(rk) for i in range(len(algos))]
        rows.append("\\midrule")
        rows.append("Average rank & " + " & ".join(f"{x:.2f}" for x in avg) + " \\\\")
        cap = ("Mean and standard deviation of the best fitness on the 23 classical benchmark functions"
               if gname == "classic" else
               "Mean and standard deviation of the best fitness on the CEC2017 benchmark suite")
        tab = _table(cap, f"tab:{gname}", colspec, header, rows,
                     "\\vspace{1mm}\\parbox{\\textwidth}{\\footnotesize Note: best mean in each row is in bold.}")
        with open(os.path.join(OUT, f"tab_{gname}.tex"), "w", encoding="utf-8") as fh:
            fh.write(tab + "\n")
        print("written", f"tab_{gname}.tex", len(gf), "functions")


def stats_tables(data, funcs, algos):
    os.makedirs(OUT, exist_ok=True)
    if "MSDBO" not in algos:
        return
    rk = _ranks(data, funcs, algos)
    chi2, p, avg = st.friedman(rk)
    rows = []
    for a, r in sorted(zip(algos, avg), key=lambda t: t[1]):
        rows.append(a.replace("_", "\\_") + f" & {r:.3f} \\\\")
    tab = _table(f"Friedman average ranks over all {len(funcs)} benchmark functions",
                 "tab:friedman", "lc", "Algorithm & Average rank", rows,
                 f"\\vspace{{1mm}}\\parbox{{\\textwidth}}{{\\footnotesize $\\chi^2={chi2:.3f}$, $p={p:.3e}$, $N={len(funcs)}$.}}")
    open(os.path.join(OUT, "tab_friedman.tex"), "w", encoding="utf-8").write(tab + "\n")

    rows = []
    for a in algos:
        if a == "MSDBO":
            continue
        w = l = sig = 0
        ps = []
        for f in funcs:
            av, bv = data[(f, "MSDBO")], data[(f, a)]
            if _mean(av) < _mean(bv):
                w += 1
            elif _mean(av) > _mean(bv):
                l += 1
            pv = st.wilcoxon_signed_rank(av, bv)
            ps.append(pv)
            if pv < 0.05:
                sig += 1
        ps.sort()
        med = ps[len(ps) // 2]
        rows.append(f"MS-DBO vs. {a.replace('_', chr(92) + '_')} & {w}/{len(funcs) - w - l}/{l} & {sig}/{len(funcs)} & {_fmt(med)} \\\\")
    tab = _table("Wilcoxon signed-rank test of MS-DBO against each competitor ($\\alpha=0.05$)",
                 "tab:wilcoxon", "lccc", "Comparison & W/T/L & $p<0.05$ & Median $p$", rows)
    open(os.path.join(OUT, "tab_wilcoxon.tex"), "w", encoding="utf-8").write(tab + "\n")

    abl = [a for a in algos if a.startswith("MSDBO")]
    if len(abl) > 1:
        ark = _ranks(data, funcs, abl)
        wins = {a: 0 for a in abl}
        for f in funcs:
            vals = {a: _mean(data[(f, a)]) for a in abl}
            mn = min(vals.values())
            for a, v in vals.items():
                if abs(v - mn) <= 1e-12 * max(1.0, abs(mn)):
                    wins[a] += 1
        rows = []
        for a, r in sorted(zip(abl, [sum(x[i] for x in ark) / len(ark) for i in range(len(abl))]), key=lambda t: t[1]):
            rows.append(f"{a.replace('_', chr(92) + '_')} & {r:.3f} & {wins[a]} \\\\")
        tab = _table("Ablation study: average rank among MS-DBO variants", "tab:ablation",
                     "lcc", "Variant & Average rank & Best-or-tied functions", rows)
        open(os.path.join(OUT, "tab_ablation.tex"), "w", encoding="utf-8").write(tab + "\n")
    print("written stats tables")


def sched_tables():
    path = os.path.join(RES, "sched_runs.csv")
    if not os.path.exists(path):
        return
    os.makedirs(OUT, exist_ok=True)
    rows = _read(path)
    scen, algos, data = [], [], {}
    for r in rows:
        k = (r["kind"], int(r["n"]))
        if k not in scen:
            scen.append(k)
        if r["algo"] not in algos:
            algos.append(r["algo"])
        data.setdefault((k, r["algo"]), []).append(
            (float(r["fitness"]), float(r["makespan"]), float(r["cost"]), float(r["energy"]), float(r["lb"])))
    metrics = [("fitness", 0, "Fitness"), ("makespan", 1, "Makespan (s)"), ("cost", 2, "Cost"),
               ("energy", 3, "Energy (J)"), ("lb", 4, "Load balance index")]
    header = "Workflow & $n$ & " + " & ".join(algos) + " \\\\"
    for mname, mi, mlabel in metrics:
        trows = []
        srows = {}
        for k in scen:
            means = {a: _mean([x[mi] for x in data[(k, a)]]) for a in algos}
            best = min(means.values()) if mname != "lb" else max(means.values())
            cells = []
            for a in algos:
                v = means[a]
                c = f"{v:.4f}" if mname in ("fitness", "cost", "lb") else f"{v:.1f}"
                if abs(v - best) <= 1e-9 * max(1.0, abs(best)):
                    c = "\\textbf{" + c + "}"
                cells.append(c)
            trows.append(f"{k[0]} & {k[1]} & " + " & ".join(cells) + " \\\\")
            srows[k] = means
        tab = _table(f"Cloud-edge offloading: {mlabel} (mean over runs; bold = best per scenario)",
                     f"tab:sched_{mname}", "ll" + "c" * len(algos), header, trows)
        open(os.path.join(OUT, f"tab_sched_{mname}.tex"), "w", encoding="utf-8").write(tab + "\n")
    if "MSDBO" in algos:
        bl = [a for a in algos if a != "MSDBO"]
        rows_i = []
        for k in scen:
            base = _mean([x[0] for x in data[(k, "MSDBO")]])
            cells = []
            for a in bl:
                o = _mean([x[0] for x in data[(k, a)]])
                cells.append(f"{(o - base) / o * 100:+.2f}")
            rows_i.append(f"{k[0]} & {k[1]} & " + " & ".join(cells) + " \\\\")
        tab = _table("Fitness improvement of MS-DBO over each competitor (\\%, mean over runs)",
                     "tab:sched_improve", "ll" + "c" * len(bl), "Workflow & $n$ & " + " & ".join(bl) + " \\\\", rows_i)
        open(os.path.join(OUT, "tab_sched_improve.tex"), "w", encoding="utf-8").write(tab + "\n")
    print("written scheduling tables")


if __name__ == "__main__":
    data, funcs, algos = load_bench()
    if funcs:
        bench_tables(data, funcs, algos)
        stats_tables(data, funcs, algos)
    sched_tables()
    print("latex output ->", OUT)
