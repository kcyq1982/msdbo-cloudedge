"""Cloud-edge collaborative task offloading model + real DAX workflow loading (see dax.py).

Encoding (continuous, n dimensions, values in [0,1]):
    node_i = min(floor(x_i * n_nodes), n_nodes - 1)      (4 edge servers + 1 cloud)

Decoding: tasks are listed by (topological level asc, upward rank desc); each task
starts at max(predecessor-finish + transfer time, earliest free slot of its node).

Metrics: makespan (s), cost (unit), energy (J), load-balance index (Jain, closer to 1 is better).
Fitness = w1*makespan/ref_ms + w2*cost/ref_cost + w3*energy/ref_energy + w4*(1-LB),
references = the all-cloud baseline schedule of the same workflow.
"""
import heapq
import numpy as np


# --------------------------------------------------------------------------
# fallback synthetic DAGs (NOT used for the paper results; dax.py loads real WorkflowSim DAX)
# --------------------------------------------------------------------------
_PROFILES = {
    "Montage":      [0.02, 0.10, 0.20, 0.30, 0.24, 0.10, 0.04],
    "CyberShake":   [0.02, 0.16, 0.16, 0.50, 0.12, 0.04],
    "Epigenomics":  [0.02, 0.08, 0.14, 0.18, 0.22, 0.18, 0.12, 0.06],
    "Inspiral":     [0.02, 0.07, 0.12, 0.18, 0.22, 0.18, 0.13, 0.06, 0.02],
    "Sipht":        [0.02, 0.05, 0.14, 0.22, 0.24, 0.18, 0.10, 0.05],
}


class Workflow:
    __slots__ = ("kind", "n", "preds", "succs", "indeg", "out_size", "workload", "level", "up_rank", "order")

    def __init__(self, kind, n, preds, succs, out_size, workload):
        self.kind = kind
        self.n = n
        self.preds = preds
        self.succs = succs
        self.indeg = np.array([len(p) for p in preds], dtype=np.int64)
        self.out_size = out_size
        self.workload = workload
        lvl = np.zeros(n, dtype=np.int64)
        for u in range(n):
            if preds[u]:
                lvl[u] = max(int(lvl[p]) for p in preds[u]) + 1
        self.level = lvl
        up = np.zeros(n)
        for u in range(n - 1, -1, -1):
            up[u] = workload[u] + (max(up[v] for v in succs[u]) if succs[u] else 0.0)
        self.up_rank = up
        # static topological order: level asc, upward-rank desc, index asc
        self.order = sorted(range(n), key=lambda i: (int(lvl[i]), -float(up[i]), i))


def _layer_sizes(kind, n):
    prof = _PROFILES[kind]
    sizes = [max(1, int(round(p * n))) for p in prof]
    diff = n - sum(sizes)
    sizes[int(np.argmax(sizes))] += diff
    return sizes


def generate_workflow(kind, n, seed=0):
    rng = np.random.default_rng(seed)
    sizes = _layer_sizes(kind, n)
    layers = []
    idx = 0
    for s in sizes:
        layers.append(list(range(idx, idx + s)))
        idx += s
    n_actual = idx
    preds = [[] for _ in range(n_actual)]
    for l in range(1, len(layers)):
        prev, cur = layers[l - 1], layers[l]
        for v in cur:
            k = 1
            r = rng.random()
            if r < 0.25 and len(prev) >= 2:
                k = 2
            if r < 0.06 and len(prev) >= 3:
                k = 3
            ps = rng.choice(prev, size=min(k, len(prev)), replace=False)
            preds[v] = sorted(int(p) for p in ps)
        used = set(p for v in cur for p in preds[v])
        for u in prev:
            if u not in used:
                v = int(rng.choice(cur))
                if u not in preds[v]:
                    preds[v].append(u)
    succs = [[] for _ in range(n_actual)]
    for v in range(n_actual):
        preds[v].sort()
        for u in preds[v]:
            succs[u].append(v)
    if kind == "Montage":
        workload = np.clip(rng.lognormal(np.log(4500.0), 0.55, n_actual), 500, 60000)
        out_size = np.clip(rng.lognormal(np.log(9.0), 0.6, n_actual), 0.5, 200)
    elif kind == "CyberShake":
        workload = np.clip(rng.lognormal(np.log(9000.0), 0.7, n_actual), 800, 150000)
        out_size = np.clip(rng.lognormal(np.log(5.0), 0.7, n_actual), 0.5, 120)
    elif kind == "Epigenomics":
        workload = np.clip(rng.lognormal(np.log(6500.0), 0.75, n_actual), 600, 90000)
        out_size = np.clip(rng.lognormal(np.log(6.0), 0.7, n_actual), 0.5, 120)
    elif kind == "Inspiral":
        workload = np.clip(rng.lognormal(np.log(7500.0), 0.8, n_actual), 700, 100000)
        out_size = np.clip(rng.lognormal(np.log(4.0), 0.6, n_actual), 0.4, 100)
    else:
        workload = np.clip(rng.lognormal(np.log(5500.0), 0.65, n_actual), 500, 80000)
        out_size = np.clip(rng.lognormal(np.log(6.0), 0.7, n_actual), 0.5, 120)
    return Workflow(kind, n_actual, preds, succs, out_size, workload)


# --------------------------------------------------------------------------
# cloud-edge environment
# --------------------------------------------------------------------------
class CloudEdge:
    def __init__(self):
        # 4 heterogeneous edge servers + 1 cloud centre (node index 4)
        self.speed = [2200.0, 2600.0, 1800.0, 3000.0, 5000.0]    # MI/s
        self.power = [10.0, 12.0, 9.0, 14.0, 120.0]               # W
        self.price = [0.0022, 0.0026, 0.0018, 0.0030, 0.0600]     # cost unit / s
        self.cap = [2, 2, 2, 2, 4]                                # concurrent slots
        self.bw_ee = 50.0   # MB/s edge-edge
        self.bw_ec = 10.0   # MB/s edge-cloud (WAN)
        self.p_tx = 1.2     # W during transmission
        self.c_tx = 0.0006  # cost unit / s during transmission
        self.n_nodes = len(self.speed)
        self.cloud_idx = self.n_nodes - 1


WEIGHTS = (0.4, 0.2, 0.2, 0.2)  # makespan, cost, energy, (1 - LB)


def decode(x, wf, env, weights=WEIGHTS):
    """Decode continuous vector (length n) into a schedule; return (fitness, metrics)."""
    n = wf.n
    nodes = env.n_nodes
    node = np.minimum((x[:n] * nodes).astype(np.int64), nodes - 1).tolist()
    preds = wf.preds
    out_size = wf.out_size.tolist()
    work = wf.workload.tolist()
    speed = env.speed
    power = env.power
    price = env.price
    cap = env.cap
    bw_ec, bw_ee = env.bw_ec, env.bw_ee
    p_tx, c_tx = env.p_tx, env.c_tx
    cloud = env.cloud_idx

    finish = [0.0] * n
    slots = [[0.0] * c for c in cap]
    busy = [0.0] * nodes
    energy = 0.0
    cost = 0.0
    for u in wf.order:
        k = node[u]
        r = 0.0
        for p in preds[u]:
            t = finish[p]
            if node[p] != k:
                tt = out_size[p] / (bw_ec if (k == cloud or node[p] == cloud) else bw_ee)
                t += tt
                energy += p_tx * tt
                cost += c_tx * tt
            if t > r:
                r = t
        sl = slots[k]
        avail = sl[0]
        st = r if r > avail else avail
        dur = work[u] / speed[k]
        fin = st + dur
        heapq.heapreplace(sl, fin)
        finish[u] = fin
        busy[k] += dur
        energy += power[k] * dur
        cost += price[k] * dur

    makespan = max(finish)
    sb = sum(busy)
    sb2 = sum(b * b for b in busy)
    lb_idx = (sb * sb) / (nodes * sb2) if sb2 > 0 else 0.0
    metrics = {"makespan": makespan, "cost": cost, "energy": energy, "lb": lb_idx}
    w1, w2, w3, w4 = weights
    ref = env._ref
    fit = (w1 * makespan / ref["makespan"] + w2 * cost / ref["cost"] + w3 * energy / ref["energy"]
           + w4 * (1.0 - lb_idx))
    return fit, metrics


def make_objective(wf, env, weights=WEIGHTS):
    """Attach all-cloud baseline references to env and return (fun, lb, ub, ref_metrics)."""
    n = wf.n
    x_ref = np.ones(n)  # every task -> cloud
    env._ref = {"makespan": 1.0, "cost": 1.0, "energy": 1.0}
    _, m_ref = decode(x_ref, wf, env, weights)
    env._ref = m_ref
    lb = np.zeros(n)
    ub = np.ones(n)

    def fun(X):
        X = np.atleast_2d(X)
        return np.array([decode(x, wf, env, weights)[0] for x in X])

    return fun, lb, ub, m_ref
