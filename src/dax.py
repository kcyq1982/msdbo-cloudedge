"""Pegasus DAX 2.1 parser for the 5 standard workflow families (WorkflowSim distribution).

DAX XML files live in ../data/dax and were downloaded from
  https://github.com/WorkflowSim/WorkflowSim-1.0/tree/master/config/dax
Each file is a synthetic-but-standard Pegasus workflow description: <job> elements carry
id, name, runtime (seconds) and <uses file=... link=input|output size=...>.

Mapping to the cloud-edge model:
  * precedence: an edge u -> v exists iff v consumes (link="input") a file that u produces
    (link="output"). External inputs (no producer inside the file) are ignored.
  * workload (MI) = runtime (s) * REF_SPEED (MI/s), REF_SPEED = 1000 (Pegasus/WorkflowSim
    default PE speed 1000 MIPS).
  * out_size (MB) = sum of the sizes (decimal MB, 1e6 bytes) of all files v produces.

Node indices are re-ordered in a topological order so that preds[i] < i always holds
(Workflow.__init__ computes levels in index order).
"""
import os
import xml.etree.ElementTree as ET
from collections import deque

import numpy as np

from scheduling import Workflow

DAX_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "dax"))
REF_SPEED = 1000.0  # MI/s


def available():
    """Return {kind: sorted sizes} discovered in DAX_DIR (e.g. Montage: [25, 50, 100, 1000])."""
    out = {}
    for f in os.listdir(DAX_DIR):
        if not f.lower().endswith(".xml"):
            continue
        k, _, s = f[:-4].rpartition("_")
        if k and s.isdigit():
            out.setdefault(k, []).append(int(s))
    return {k: sorted(v) for k, v in out.items()}


def dax_path(kind, size):
    return os.path.join(DAX_DIR, f"{kind}_{size}.xml")


def pick_nearest(kind, target, av=None):
    """Closest available DAX size for a requested scale (e.g. 1000 -> Epigenomics 997)."""
    av = available() if av is None else av
    return min(av[kind], key=lambda s: (abs(s - target), s))


def load_dax(kind, size, ref_speed=REF_SPEED):
    """Parse DAX file and return a Workflow(kind, n, ...)."""
    path = dax_path(kind, size)
    root = ET.parse(path).getroot()
    tag = root.tag
    ns = tag.split("}")[0] + "}" if tag.startswith("{") else ""
    jobs = list(root.iter(ns + "job"))

    n_raw = len(jobs)
    runtimes = np.zeros(n_raw)
    names = [j.attrib.get("name", "") for j in jobs]
    outputs = [[] for _ in range(n_raw)]
    inputs = [[] for _ in range(n_raw)]
    producers = {}
    for i, j in enumerate(jobs):
        runtimes[i] = float(j.attrib.get("runtime", "0") or 0.0)
        for u in j.findall(ns + "uses"):
            fn = u.attrib.get("file", "")
            lnk = u.attrib.get("link", "")
            sz = float(u.attrib.get("size", "0") or 0.0)
            if lnk == "output":
                outputs[i].append((fn, sz))
            elif lnk == "input":
                inputs[i].append(fn)
    # repair non-positive runtimes (Epigenomics_997 carries 61 negative entries) using
    # the median positive runtime of jobs with the same name, else the global minimum
    pos_by_name = {}
    for i, nm in enumerate(names):
        if runtimes[i] > 0:
            pos_by_name.setdefault(nm, []).append(runtimes[i])
    global_min = float(runtimes[runtimes > 0].min()) if np.any(runtimes > 0) else 1.0
    for i in range(n_raw):
        if runtimes[i] <= 0:
            vals = pos_by_name.get(names[i])
            runtimes[i] = float(np.median(vals)) if vals else global_min
    for i in range(n_raw):
        for fn, _ in outputs[i]:
            producers.setdefault(fn, []).append(i)

    pred_sets = [set() for _ in range(n_raw)]
    for v in range(n_raw):
        for fn in inputs[v]:
            for u in producers.get(fn, ()):
                if u != v:
                    pred_sets[v].add(u)

    # ---- Kahn topological reordering (stable: original index order) ----
    indeg = [len(p) for p in pred_sets]
    succ_tmp = [[] for _ in range(n_raw)]
    for v in range(n_raw):
        for u in pred_sets[v]:
            succ_tmp[u].append(v)
    dq = deque(i for i in range(n_raw) if indeg[i] == 0)
    topo = []
    while dq:
        u = dq.popleft()
        topo.append(u)
        for v in succ_tmp[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                dq.append(v)
    if len(topo) != n_raw:
        raise ValueError(f"{kind}_{size}: not a DAG ({n_raw - len(topo)} nodes left)")
    pos = {u: i for i, u in enumerate(topo)}

    n = n_raw
    preds = [[] for _ in range(n)]
    succs = [[] for _ in range(n)]
    for v_raw in range(n_raw):
        v = pos[v_raw]
        for u_raw in pred_sets[v_raw]:
            u = pos[u_raw]
            preds[v].append(u)
            succs[u].append(v)
    for v in range(n):
        preds[v].sort()
        succs[v].sort()

    out_size = np.zeros(n)
    workload = np.zeros(n)
    for v_raw in range(n_raw):
        v = pos[v_raw]
        out_size[v] = sum(sz for _, sz in outputs[v_raw]) / 1e6  # bytes -> MB
        workload[v] = runtimes[v_raw] * ref_speed

    return Workflow(kind, n, preds, succs, out_size, workload)


if __name__ == "__main__":
    av = available()
    print("available DAX files:", av)
    print(f"{'file':<22}{'n':>6}{'edges':>7}{'rt_min':>9}{'rt_med':>9}{'rt_max':>9}"
          f"{'out_MB_med':>11}{'out_MB_max':>11}{'src':>5}{'snk':>5}{'maxdeg':>7}")
    for kind in ["Montage", "CyberShake", "Epigenomics", "Inspiral", "Sipht"]:
        for sz in av.get(kind, []):
            wf = load_dax(kind, sz)
            edges = sum(len(s) for s in wf.succs)
            rt = wf.workload / REF_SPEED
            src = sum(1 for p in wf.preds if not p)
            snk = sum(1 for s in wf.succs if not s)
            deg = max(max((len(s) for s in wf.succs), default=0), max((len(p) for p in wf.preds), default=0))
            print(f"{kind + '_' + str(sz):<22}{wf.n:>6}{edges:>7}{rt.min():>9.2f}{np.median(rt):>9.2f}{rt.max():>9.1f}"
                  f"{np.median(wf.out_size):>11.3f}{wf.out_size.max():>11.3f}{src:>5}{snk:>5}{deg:>7}")
