"""Experiment runner for MS-DBO on benchmarks and the cloud-edge offloading problem.

Usage:
  python run_all.py bench  --algos PSO,GWO,WOA,SMA,DBO,MSDBO,MSDBO_noS1,MSDBO_noS2,MSDBO_noS3 \
                           --runs 8 --pop 25 --iters 150 --dim 30 --workers 4
  python run_all.py sched  --algos PSO,GWO,WOA,SMA,DBO,MSDBO --sizes 25,50,100,1000 \
                           --kinds Montage,CyberShake,Epigenomics,Inspiral,Sipht \
                           --runs 20 --pop 30 --iters 150 --workers 5
  (--sizes are requested scales; each is resolved to the nearest published DAX file,
   e.g. 1000 -> Epigenomics_997 / Sipht_1000, 25 -> CyberShake_30)
  python run_all.py report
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

from benchmarks import get_suite          # noqa: E402
from optimizers import optimize           # noqa: E402
from scheduling import CloudEdge, make_objective, decode  # noqa: E402
from dax import load_dax, available, pick_nearest  # noqa: E402
import stats as st                        # noqa: E402


# --------------------------------------------------------------------------
# workers (module level for pickling)
# --------------------------------------------------------------------------
def _bench_worker(task):
    which, dim, fi, algo, run, pop, iters, base_seed = task
    suite = get_suite(which, dim)
    name, d, lb, ub, fstar, fn = suite[fi]
    seed = base_seed + 100003 * run
    _, fbest, _ = optimize(algo, fn, lb, ub, d, pop, iters, seed)
    return {"func": name, "algo": algo, "run": run, "best": float(fbest)}


_WF_CACHE = {}


def _get_problem(kind, size):
    """Load a DAX workflow once per worker process and cache (wf, env, objective)."""
    key = (kind, size)
    p = _WF_CACHE.get(key)
    if p is None:
        wf = load_dax(kind, size)
        env = CloudEdge()
        fun, lb, ub, _ = make_objective(wf, env)
        p = (wf, env, fun, lb, ub)
        _WF_CACHE[key] = p
    return p


def _sched_worker(task):
    kind, size, algo, run, pop, iters, base_seed = task
    wf, env, fun, lb, ub = _get_problem(kind, size)
    dim = wf.n
    seed = base_seed + 7919 * run
    gbest, _, _ = optimize(algo, fun, lb, ub, dim, pop, iters, seed)
    fit, m = decode(gbest, wf, env)
    return {"kind": kind, "n": wf.n, "dax": f"{kind}_{size}", "algo": algo, "run": run,
            "fitness": float(fit), "makespan": m["makespan"], "cost": m["cost"],
            "energy": m["energy"], "lb": m["lb"]}


def _run_pool(worker, tasks, workers, out_csv, fieldnames):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(worker, tasks, chunksize=4), 1):
            rows.append(r)
            if i % 200 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} done  ({time.time() - t0:.0f}s)", flush=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return rows



def _avg_ranks(means):
    """Competition ranking with ties averaged (standard Friedman ranks)."""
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


# --------------------------------------------------------------------------
# bench
# --------------------------------------------------------------------------
def bench_main(a):
    suite = get_suite(a.suite, a.dim)
    tasks = []
    for fi in range(len(suite)):
        for algo in a.algos:
            for r in range(a.runs):
                tasks.append((a.suite, a.dim, fi, algo, r, a.pop, a.iters, a.seed))
    print(f"[bench] {len(suite)} functions x {len(a.algos)} algos x {a.runs} runs = {len(tasks)}")
    tag = getattr(a, "tag", "") or ""
    fname = f"bench_runs_{tag}.csv" if tag else "bench_runs.csv"
    _run_pool(_bench_worker, tasks, a.workers, os.path.join(RES, fname),
              ["func", "algo", "run", "best"])


# --------------------------------------------------------------------------
# sched
# --------------------------------------------------------------------------
def sched_main(a):
    av = available()
    resolved = {}
    tasks = []
    print("[sched] scale -> DAX file mapping:")
    for kind in a.kinds:
        resolved[kind] = [pick_nearest(kind, s, av) for s in a.sizes]
        print(f"   {kind:<12} requested {a.sizes} -> {resolved[kind]}")
        for size in resolved[kind]:
            for algo in a.algos:
                for r in range(a.runs):
                    tasks.append((kind, size, algo, r, a.pop, a.iters, a.seed))
    print(f"[sched] {len(a.kinds)} kinds x {len(a.sizes)} tiers x {len(a.algos)} algos x {a.runs} runs = {len(tasks)}")
    _run_pool(_sched_worker, tasks, a.workers, os.path.join(RES, "sched_runs.csv"),
              ["kind", "n", "dax", "algo", "run", "fitness", "makespan", "cost", "energy", "lb"])


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def report_main(a):
    os.makedirs(RES, exist_ok=True)
    lines = ["# MS-DBO experiment report", ""]
    report_path = os.path.join(RES, "report.md")

    # ---------------- benchmarks ----------------
    import glob
    bp = None
    bfiles = sorted(glob.glob(os.path.join(RES, "bench_runs*.csv")))
    if bfiles:
        rows = []
        for bf in bfiles:
            rows += _read_csv(bf)
        bp = bfiles[0]
        funcs, algos = [], []
        data = {}
        for r in rows:
            f, al = r["func"], r["algo"]
            if f not in funcs:
                funcs.append(f)
            if al not in algos:
                algos.append(al)
            data.setdefault((f, al), {})[int(r["run"])] = float(r["best"])
        # order algos: baselines first, MSDBO, ablations
        pref = ["PSO", "GWO", "WOA", "SMA", "DBO", "MSDBO", "MSDBO_noS1", "MSDBO_noS2", "MSDBO_noS3"]
        algos = [x for x in pref if x in algos] + [x for x in algos if x not in pref]

        lines += ["## 1. Benchmark functions (mean of best fitness over runs)", "",
                  "| Function | " + " | ".join(algos) + " |",
                  "|---" * (len(algos) + 1) + "|"]
        for f in funcs:
            cells = []
            for al in algos:
                v = np.array([data[(f, al)][k] for k in sorted(data[(f, al)])])
                cells.append(f"{v.mean():.3e}")
            lines.append(f"| {f} | " + " | ".join(cells) + " |")

        # Friedman on mean best per function
        if "MSDBO" in algos:
            ranks = []
            for f in funcs:
                means = [float(np.mean(list(data[(f, al)].values()))) for al in algos]
                ranks.append(_avg_ranks(means))
            chi2, p, avg = st.friedman(ranks)
            lines += ["", "### Friedman ranking (rank 1 = best)", "",
                      "| Algo | Avg rank |", "|---|---|"]
            for al, r in sorted(zip(algos, avg), key=lambda t: t[1]):
                lines.append(f"| {al} | {r:.3f} |")
            lines.append(f"\nFriedman chi2 = {chi2:.3f}, p = {p:.3e}, N = {len(funcs)} problems, k = {len(algos)} algorithms")

            # Wilcoxon: MSDBO vs each other on per-function paired runs
            lines += ["", "### Wilcoxon signed-rank (MSDBO vs baseline, per-function paired runs, alpha=0.05)",
                      "", "| Comparison | win/tie/loss | #p<0.05 | median p |", "|---|---|---|---|"]
            for al in algos:
                if al == "MSDBO":
                    continue
                w = t = l = sig = 0
                ps = []
                for f in funcs:
                    a_ = data[(f, "MSDBO")]
                    b_ = data[(f, al)]
                    ks = sorted(set(a_) & set(b_))
                    if len(ks) < 3:
                        continue
                    av = [a_[k] for k in ks]
                    bv = [b_[k] for k in ks]
                    if np.mean(av) < np.mean(bv):
                        w += 1
                    elif np.mean(av) > np.mean(bv):
                        l += 1
                    else:
                        t += 1
                    pv = st.wilcoxon_signed_rank(av, bv)
                    ps.append(pv)
                    if pv < 0.05:
                        sig += 1
                lines.append(f"| MSDBO vs {al} | {w}/{t}/{l} | {sig}/{len(ps)} | {np.median(ps):.3e} |")

            # ablation summary (rank among MS-DBO variants, robust to fitness scale)
            abl = [x for x in algos if x.startswith("MSDBO")]
            if len(abl) > 1:
                a_ranks = []
                wins = {x: 0 for x in abl}
                for f in funcs:
                    means = [float(np.mean(list(data[(f, al)].values()))) for al in abl]
                    a_ranks.append(_avg_ranks(means))
                    mn = min(means)
                    for al, mm in zip(abl, means):
                        if abs(mm - mn) <= 1e-12 * max(1.0, abs(mn)):
                            wins[al] += 1
                avg_abl = np.mean(a_ranks, axis=0)
                lines += ["", "### Ablation: Friedman average rank among MS-DBO variants (rank 1 = best)", "",
                          "| Variant | avg rank | #functions best-or-tied |", "|---|---|---|"]
                for al, r in sorted(zip(abl, avg_abl), key=lambda t: t[1]):
                    lines.append(f"| {al} | {r:.3f} | {wins[al]}/{len(funcs)} |")

            # figure: average ranks
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
                order = np.argsort(avg)
                ax.bar([algos[i] for i in order], [avg[i] for i in order], color="#3b6ea5")
                ax.set_ylabel("Average rank (lower is better)")
                ax.set_title("Friedman average ranks over benchmark functions")
                ax.tick_params(axis="x", rotation=30)
                fig.tight_layout()
                fig.savefig(os.path.join(RES, "fig_bench_ranks.png"))
                plt.close(fig)
            except Exception as e:  # pragma: no cover
                print("plot skipped:", e)

    # ---------------- scheduling ----------------
    sp = os.path.join(RES, "sched_runs.csv")
    if os.path.exists(sp):
        rows = _read_csv(sp)
        data = {}
        scen = []
        algos = []
        for r in rows:
            key = (r["kind"], int(r["n"]))
            if key not in scen:
                scen.append(key)
            if r["algo"] not in algos:
                algos.append(r["algo"])
            data.setdefault((key, r["algo"]), []).append(
                (float(r["fitness"]), float(r["makespan"]), float(r["cost"]), float(r["energy"]), float(r["lb"])))
        lines += ["", "## 2. Cloud-edge offloading (mean over runs)", "",
                  "| Workflow | n | Algo | fitness | makespan(s) | cost | energy(J) | LB |", "|---|---|---|---|---|---|---|---|"]
        for key in scen:
            for al in algos:
                v = np.array(data[(key, al)])
                lines.append(f"| {key[0]} | {key[1]} | {al} | {v[:,0].mean():.4f} | {v[:,1].mean():.1f} | "
                             f"{v[:,2].mean():.4f} | {v[:,3].mean():.1f} | {v[:,4].mean():.4f} |")
        if "MSDBO" in algos:
            lines += ["", "### Fitness improvement of MSDBO vs each baseline (mean over runs, %)", "",
                      "| Workflow | n | " + " | ".join(x for x in algos if x != "MSDBO") + " |",
                      "|---" * (len(algos) + 1) + "|"]
            for key in scen:
                base = np.mean([x[0] for x in data[(key, "MSDBO")]])
                cells = []
                for al in algos:
                    if al == "MSDBO":
                        continue
                    other = np.mean([x[0] for x in data[(key, al)]])
                    cells.append(f"{(other - base) / other * 100:+.2f}%")
                lines.append(f"| {key[0]} | {key[1]} | " + " | ".join(cells) + " |")
            # Friedman across scenarios on fitness means
            ranks = []
            for key in scen:
                means = [float(np.mean([x[0] for x in data[(key, al)]])) for al in algos]
                ranks.append(_avg_ranks(means))
            chi2, p, avg = st.friedman(ranks)
            lines += ["", f"Friedman on scheduling fitness: chi2 = {chi2:.3f}, p = {p:.3e} (N={len(scen)} scenarios, k={len(algos)})"]
            lines += ["", "Average ranks: " + ", ".join(f"{al}={r:.2f}" for al, r in zip(algos, avg))]
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
                order = np.argsort(avg)
                ax.bar([algos[i] for i in order], [avg[i] for i in order], color="#a5633b")
                ax.set_ylabel("Average rank (lower is better)")
                ax.set_title("Friedman average ranks on cloud-edge offloading scenarios")
                ax.tick_params(axis="x", rotation=30)
                fig.tight_layout()
                fig.savefig(os.path.join(RES, "fig_sched_ranks.png"))
                plt.close(fig)
            except Exception as e:  # pragma: no cover
                print("plot skipped:", e)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("report written:", report_path)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bench")
    b.add_argument("--suite", default="all", choices=["classic", "cec", "all"])
    b.add_argument("--dim", type=int, default=30)
    b.add_argument("--algos", default="PSO,GWO,WOA,SMA,DBO,MSDBO,MSDBO_noS1,MSDBO_noS2,MSDBO_noS3")
    b.add_argument("--runs", type=int, default=8)
    b.add_argument("--pop", type=int, default=25)
    b.add_argument("--iters", type=int, default=150)
    b.add_argument("--workers", type=int, default=4)
    b.add_argument("--seed", type=int, default=20260001)
    b.add_argument("--tag", default="")

    s = sub.add_parser("sched")
    s.add_argument("--kinds", default="Montage,CyberShake,Epigenomics,Inspiral,Sipht")
    s.add_argument("--sizes", default="25,50,100,1000")
    s.add_argument("--algos", default="PSO,GWO,WOA,SMA,DBO,MSDBO")
    s.add_argument("--runs", type=int, default=20)
    s.add_argument("--pop", type=int, default=30)
    s.add_argument("--iters", type=int, default=150)
    s.add_argument("--workers", type=int, default=5)
    s.add_argument("--seed", type=int, default=20260002)

    r = sub.add_parser("report")

    a = ap.parse_args()
    if a.cmd == "bench":
        a.algos = [x.strip() for x in a.algos.split(",") if x.strip()]
        bench_main(a)
    elif a.cmd == "sched":
        a.algos = [x.strip() for x in a.algos.split(",") if x.strip()]
        a.kinds = [x.strip() for x in a.kinds.split(",") if x.strip()]
        a.sizes = [int(x) for x in a.sizes.split(",") if x.strip()]
        sched_main(a)
    else:
        report_main(a)


if __name__ == "__main__":
    main()
