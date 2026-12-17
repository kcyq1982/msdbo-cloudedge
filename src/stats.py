"""Pure-python statistics: Wilcoxon signed-rank test + Friedman test (no scipy needed)."""
import math


def _norm_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _gammaincc(a, x):
    """Regularised upper incomplete gamma Q(a, x) via series / continued fraction."""
    if x <= 0:
        return 1.0
    if x < a + 1.0:
        # series for P(a,x)
        ap = a
        s = 1.0 / a
        d = s
        for _ in range(500):
            ap += 1.0
            d *= x / ap
            s += d
            if abs(d) < abs(s) * 1e-14:
                break
        return max(0.0, 1.0 - s * math.exp(-x + a * math.log(x) - math.lgamma(a)))
    # Lentz continued fraction for Q(a,x)
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-14:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def chi2_sf(x, df):
    return _gammaincc(df / 2.0, x / 2.0)


def wilcoxon_signed_rank(a, b):
    """Two-sided Wilcoxon signed-rank test for paired samples (normal approximation with ties)."""
    d = [float(x) - float(y) for x, y in zip(a, b)]
    d = [v for v in d if v != 0.0]
    n = len(d)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    tie_sum = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(d[order[j + 1]]) - abs(d[order[i]])) < 1e-15:
            j += 1
        avg = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        t = j - i + 1
        if t > 1:
            tie_sum += t ** 3 - t
        i = j + 1
    r_plus = sum(ranks[k] for k in range(n) if d[k] > 0)
    mu = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - tie_sum / 48.0
    if var <= 0:
        return 1.0
    z = (r_plus - mu) / math.sqrt(var)
    p = 2.0 * _norm_sf(abs(z))
    return min(1.0, max(0.0, p))


def friedman(rank_rows):
    """rank_rows: list of lists, one row per test problem holding the rank of each algorithm."""
    n = len(rank_rows)
    k = len(rank_rows[0])
    rsum = [sum(row[j] for row in rank_rows) for j in range(k)]
    chi2 = 12.0 / (n * k * (k + 1)) * sum(r * r for r in rsum) - 3.0 * n * (k + 1)
    p = chi2_sf(chi2, k - 1)
    return chi2, p, [r / n for r in rsum]


if __name__ == "__main__":
    # sanity checks against textbook values
    print("wilcoxon (all positive, n=10):", round(wilcoxon_signed_rank(list(range(1, 11)), [0] * 10), 5))
    print("friedman chi2 (k=4,N=10):", friedman([[1, 2, 3, 4]] * 10)[0], "expect 30.0")
    print("chi2_sf(7.815,3) ~0.05:", round(chi2_sf(7.815, 3), 4))
