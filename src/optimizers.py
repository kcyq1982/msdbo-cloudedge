"""Swarm optimisers: PSO, GWO, WOA, SMA, DBO and the proposed MS-DBO.

Every optimiser shares the interface
    optimize(fun, lb, ub, dim, pop, iters, rng, **kw) -> (best_x, best_f, curve)
`fun(X)` accepts X of shape (n, dim) and returns (n,) fitness values.
"""
import math
import numpy as np


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _rand_init(rng, pop, dim, lb, ub):
    return lb + rng.random((pop, dim)) * (ub - lb)


def _chaotic_population(rng, pop, dim, lb, ub):
    """Logistic-map chaotic sequence -> population, plus its opposition set."""
    z = rng.random(dim)
    seq = np.empty((pop, dim))
    for k in range(pop):
        z = 3.99 * z * (1.0 - z)
        z = np.clip(z, 1e-12, 1.0 - 1e-12)
        seq[k] = z
    p = lb + seq * (ub - lb)
    o = lb + ub - p
    return p, o


def _levy_unit(rng, dim, beta=1.5):
    """Mantegna Levy-flight random vector (unit scale, heavy tailed)."""
    num = math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
    den = math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2)
    sigma = (num / den) ** (1.0 / beta)
    u = rng.standard_normal(dim) * sigma
    v = rng.standard_normal(dim)
    return u / (np.abs(v) ** (1.0 / beta))


# --------------------------------------------------------------------------
# PSO
# --------------------------------------------------------------------------
def pso(fun, lb, ub, dim, pop, iters, rng, w=(0.9, 0.4), c1=1.5, c2=1.5, **kw):
    x = _rand_init(rng, pop, dim, lb, ub)
    v = np.zeros_like(x)
    fx = fun(x)
    pbest, fp = x.copy(), fx.copy()
    j = int(np.argmin(fp))
    gbest, fg = pbest[j].copy(), float(fp[j])
    vmax = 0.2 * (ub - lb)
    curve = np.empty(iters)
    for t in range(iters):
        wt = w[0] + (w[1] - w[0]) * t / max(iters - 1, 1)
        r1 = rng.random((pop, dim))
        r2 = rng.random((pop, dim))
        v = wt * v + c1 * r1 * (pbest - x) + c2 * r2 * (gbest - x)
        v = np.clip(v, -vmax, vmax)
        x = np.clip(x + v, lb, ub)
        fx = fun(x)
        imp = fx < fp
        pbest[imp] = x[imp]
        fp[imp] = fx[imp]
        j = int(np.argmin(fp))
        if fp[j] < fg:
            fg = float(fp[j])
            gbest = pbest[j].copy()
        curve[t] = fg
    return gbest, fg, curve


# --------------------------------------------------------------------------
# GWO
# --------------------------------------------------------------------------
def gwo(fun, lb, ub, dim, pop, iters, rng, **kw):
    x = _rand_init(rng, pop, dim, lb, ub)
    fx = fun(x)
    idx = np.argsort(fx)
    xa, xb, xd = x[idx[0]].copy(), x[idx[1]].copy(), x[idx[2]].copy()
    fa, fb, fd = float(fx[idx[0]]), float(fx[idx[1]]), float(fx[idx[2]])
    curve = np.empty(iters)
    for t in range(iters):
        a = 2.0 - 2.0 * t / max(iters - 1, 1)
        r1 = rng.random((pop, dim))
        r2 = rng.random((pop, dim))
        a1 = 2 * a * r1 - a
        c1 = 2 * r2
        d1 = np.abs(c1 * xa - x)
        x1 = xa - a1 * d1
        r1 = rng.random((pop, dim))
        r2 = rng.random((pop, dim))
        a2 = 2 * a * r1 - a
        c2 = 2 * r2
        d2 = np.abs(c2 * xb - x)
        x2 = xb - a2 * d2
        r1 = rng.random((pop, dim))
        r2 = rng.random((pop, dim))
        a3 = 2 * a * r1 - a
        c3 = 2 * r2
        d3 = np.abs(c3 * xd - x)
        x3 = xd - a3 * d3
        x = np.clip((x1 + x2 + x3) / 3.0, lb, ub)
        fx = fun(x)
        order = np.argsort(fx)
        for k in order[:3]:
            f = float(fx[k])
            if f < fa:
                xd, fd = xb, fb
                xb, fb = xa, fa
                xa, fa = x[k].copy(), f
            elif f < fb:
                xd, fd = xb, fb
                xb, fb = x[k].copy(), f
            elif f < fd:
                xd, fd = x[k].copy(), f
        curve[t] = fa
    return xa, fa, curve


# --------------------------------------------------------------------------
# WOA
# --------------------------------------------------------------------------
def woa(fun, lb, ub, dim, pop, iters, rng, b=1.0, **kw):
    x = _rand_init(rng, pop, dim, lb, ub)
    fx = fun(x)
    j = int(np.argmin(fx))
    gbest, fg = x[j].copy(), float(fx[j])
    curve = np.empty(iters)
    for t in range(iters):
        a = 2.0 - 2.0 * t / max(iters - 1, 1)
        p = rng.random((pop, 1))
        r = rng.random((pop, 1))
        big_a = 2 * a * r - a
        c = 2 * rng.random((pop, 1))
        l = rng.uniform(-1, 1, (pop, 1))
        # shrinking encircling / random search (p < 0.5)
        d_lead = np.abs(c * gbest - x)
        x_enc = gbest - big_a * d_lead
        rand_idx = rng.integers(0, pop, size=pop)
        x_rand = x[rand_idx]
        d_rand = np.abs(c * x_rand - x)
        x_search = x_rand - big_a * d_rand
        x_enc = np.where(np.abs(big_a) < 1, x_enc, x_search)
        # bubble-net (p >= 0.5)
        d = np.abs(gbest - x)
        x_spiral = d * np.exp(b * l) * np.cos(2 * np.pi * l) + gbest
        xnew = np.where(p < 0.5, x_enc, x_spiral)
        x = np.clip(xnew, lb, ub)
        fx = fun(x)
        j = int(np.argmin(fx))
        if fx[j] < fg:
            fg = float(fx[j])
            gbest = x[j].copy()
        curve[t] = fg
    return gbest, fg, curve


# --------------------------------------------------------------------------
# SMA (Li et al., 2020)
# --------------------------------------------------------------------------
def sma(fun, lb, ub, dim, pop, iters, rng, z=0.03, **kw):
    x = _rand_init(rng, pop, dim, lb, ub)
    fx = fun(x)
    j = int(np.argmin(fx))
    gbest, fg = x[j].copy(), float(fx[j])
    curve = np.empty(iters)
    for t in range(iters):
        a = math.atanh(max(1.0 - (t + 1) / iters, 1e-9)) if (t + 1) < iters else 0.0
        for i in range(pop):
            if rng.random() < z:
                xnew = lb + rng.random(dim) * (ub - lb)
            else:
                p = math.tanh(abs(fx[i] - fg))
                vb = rng.uniform(-a, a, dim)
                if rng.random() < p:
                    ia, ib = rng.integers(0, pop), rng.integers(0, pop)
                    ratio = np.clip(fx[i] / (abs(fg) + 1e-12), -20.0, 20.0) if fg != 0 else 1.0
                    w = math.exp(ratio) if np.isfinite(ratio) else 1.0
                    xnew = gbest + vb * (w * x[ia] - x[ib])
                else:
                    vc = rng.uniform(-1, 1)
                    xnew = vc * x[i]
            xnew = np.clip(xnew, lb, ub)
            fnew = float(fun(xnew[None, :])[0])
            if fnew < fx[i]:
                x[i] = xnew
                fx[i] = fnew
                if fnew < fg:
                    fg = fnew
                    gbest = xnew.copy()
        curve[t] = fg
    return gbest, fg, curve


# --------------------------------------------------------------------------
# DBO (Xue & Shen, 2022)  +  MS-DBO (three added strategies)
# --------------------------------------------------------------------------
def dbo(fun, lb, ub, dim, pop, iters, rng,
        use_chaotic_init=False, use_adaptive_weight=False, use_levy_eobl=False,
        s2_gain=0.75, s2_exp=1.5, s3_scale=0.08, levy_beta=1.5, **kw):
    """Dung Beetle Optimizer.

    Flags switch the three MS-DBO strategies on/off (used for ablation):
      use_chaotic_init     S1: logistic-map chaotic init + opposition-based selection
      use_adaptive_weight  S2: nonlinear adaptive weight w(t) on rolling/inertia terms
      use_levy_eobl        S3: Levy perturbation of gbest + elite opposition-based learning
    """
    if use_chaotic_init:
        p1, p2 = _chaotic_population(rng, pop, dim, lb, ub)
        cand = np.vstack([p1, p2])
        fc = fun(cand)
        order = np.argsort(fc, kind="stable")[:pop]
        x = cand[order].copy()
        fx = fc[order].copy()
    else:
        x = _rand_init(rng, pop, dim, lb, ub)
        fx = fun(x)

    x_prev = x.copy()
    j = int(np.argmin(fx))
    gbest, fg = x[j].copy(), float(fx[j])
    curve = np.empty(iters)

    n_roll = max(2, int(round(0.2 * pop)))
    n_brood = max(2, int(round(0.2 * pop)))
    n_small = max(2, int(round(0.25 * pop)))
    n_thief = pop - n_roll - n_brood - n_small
    if n_thief < 1:
        n_small -= (1 - n_thief)
        n_thief = 1
    i_s = slice(n_roll, n_roll + n_brood)
    i_f = slice(n_roll + n_brood, n_roll + n_brood + n_small)
    i_t = slice(n_roll + n_brood + n_small, pop)

    w_max, w_min = 0.95, 0.25
    stagnation = 0
    for t in range(iters):
        R = 1.0 - t / iters
        if use_adaptive_weight:
            w = 1.0 - s2_gain * ((t + 1) / iters) ** s2_exp
        else:
            w = 1.0
        xw = x[int(np.argmax(fx))]
        x_old = x.copy()

        # ---- ball-rolling / dancing beetles -------------------------------
        xr = x[:n_roll]
        r = rng.random(n_roll)
        rolling = r < 0.9
        alpha = np.where(rng.random(n_roll) < 0.5, 1.0, -1.0)[:, None]
        k = 0.1 + 0.2 * rng.random((n_roll, 1))
        b = 0.3 * rng.random((n_roll, 1))
        cand_r = xr + alpha * k * x_old[:n_roll] + w * b * np.abs(xr - xw)
        theta = rng.random((n_roll, 1)) * math.pi
        theta = np.where(np.abs(theta - math.pi / 2) < 1e-3, theta + 0.05, theta)
        delta_d = np.tan(theta) * np.abs(xr - x_old[:n_roll])
        delta_d = np.clip(delta_d, -2.0 * (ub - lb), 2.0 * (ub - lb))
        cand_d = xr + delta_d
        cand = np.where(rolling[:, None], cand_r, cand_d)
        cand = np.clip(cand, lb, ub)
        fc = fun(cand)
        ok = fc < fx[:n_roll]
        x[:n_roll][ok] = cand[ok]
        fx[:n_roll][ok] = fc[ok]

        # ---- breeding beetles ---------------------------------------------
        lb_s = np.maximum(lb, gbest * (1.0 - R))
        ub_s = np.minimum(ub, gbest * (1.0 + R))
        xb = x[i_s]
        b1 = rng.standard_normal(xb.shape)
        b2 = rng.standard_normal(xb.shape)
        cand = gbest + b1 * (xb - lb_s) + b2 * (xb - ub_s)
        cand = np.clip(cand, lb, ub)
        fc = fun(cand)
        ok = fc < fx[i_s]
        x[i_s][ok] = cand[ok]
        fx[i_s][ok] = fc[ok]

        # ---- small beetles (foraging) -------------------------------------
        xf = x[i_f]
        c1 = rng.standard_normal(xf.shape)
        c2 = rng.random(xf.shape)
        cand = xf + c1 * (xf - lb_s) + c2 * (xf - ub_s)
        cand = np.clip(cand, lb, ub)
        fc = fun(cand)
        ok = fc < fx[i_f]
        x[i_f][ok] = cand[ok]
        fx[i_f][ok] = fc[ok]

        # ---- thief beetles -------------------------------------------------
        xt = x[i_t]
        g = rng.standard_normal(xt.shape)
        cand = xt + g * (gbest - xt)
        cand = np.clip(cand, lb, ub)
        fc = fun(cand)
        ok = fc < fx[i_t]
        x[i_t][ok] = cand[ok]
        fx[i_t][ok] = fc[ok]

        # ---- strategy S3: Levy perturbation + elite opposition learning ---
        if use_levy_eobl:
            stagnation += 1
            if stagnation >= 2 or t % 5 == 0:
                scale = s3_scale * (1.0 - t / iters) ** 2 + 1e-3
                for _ in range(3):
                    step = scale * _levy_unit(rng, dim, beta=levy_beta) * (ub - lb)
                    cand = np.clip(gbest + step, lb, ub)
                    fcand = float(fun(cand[None, :])[0])
                    if fcand < fg:
                        gbest, fg = cand.copy(), fcand
                kbest = np.argsort(fx)[:3]
                kworst = np.argsort(fx)[-3:]
                for ii, jj in zip(kbest, kworst):
                    kk = rng.uniform(0.8, 1.2, dim)
                    opp = np.clip(kk * (lb + ub) - x[ii], lb, ub)
                    fo = float(fun(opp[None, :])[0])
                    if fo < fx[jj]:
                        x[jj] = opp
                        fx[jj] = fo
                stagnation = 0
            if fg > float(np.min(fx)):
                fg = float(np.min(fx))
                gbest = x[int(np.argmin(fx))].copy()

        # ---- update global best --------------------------------------------
        j = int(np.argmin(fx))
        if fx[j] < fg:
            fg = float(fx[j])
            gbest = x[j].copy()
            stagnation = 0
        curve[t] = fg
    return gbest, fg, curve


def msdbo(fun, lb, ub, dim, pop, iters, rng, **kw):
    return dbo(fun, lb, ub, dim, pop, iters, rng,
               use_chaotic_init=True, use_adaptive_weight=True, use_levy_eobl=True, **kw)


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------
ALGORITHMS = {
    "PSO": pso,
    "GWO": gwo,
    "WOA": woa,
    "SMA": sma,
    "DBO": dbo,
    "MSDBO": msdbo,
    # ablation variants of the proposed method
    "MSDBO_noS1": lambda f, lb, ub, d, p, it, r, **k: dbo(f, lb, ub, d, p, it, r, use_chaotic_init=False, use_adaptive_weight=True, use_levy_eobl=True),
    "MSDBO_noS2": lambda f, lb, ub, d, p, it, r, **k: dbo(f, lb, ub, d, p, it, r, use_chaotic_init=True, use_adaptive_weight=False, use_levy_eobl=True),
    "MSDBO_noS3": lambda f, lb, ub, d, p, it, r, **k: dbo(f, lb, ub, d, p, it, r, use_chaotic_init=True, use_adaptive_weight=True, use_levy_eobl=False),
}


def optimize(name, fun, lb, ub, dim, pop, iters, seed, **kw):
    rng = np.random.default_rng(seed)
    return ALGORITHMS[name](fun, lb, ub, dim, pop, iters, rng, **kw)
