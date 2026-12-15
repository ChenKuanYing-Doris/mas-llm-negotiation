"""Exact power of a two-sided Fisher test for two groups of n games (free, no LLM)."""
from math import comb

def fisher_p(a, b, n):
    k = a + b
    pr = lambda x: comb(n, x) * comb(n, k - x) / comb(2 * n, k)
    obs = pr(a)
    return sum(pr(x) for x in range(max(0, k - n), min(k, n) + 1) if pr(x) <= obs * (1 + 1e-9))

def power(p1, p2, n, alpha=0.05):
    binom = lambda p: [comb(n, k) * p**k * (1 - p)**(n - k) for k in range(n + 1)]
    x, y = binom(p1), binom(p2)
    return sum(x[a] * y[b] for a in range(n + 1) for b in range(n + 1) if fisher_p(a, b, n) < alpha)

if __name__ == "__main__":
    for n in (10, 20, 30, 40, 50):
        print(n, {f"{int(a*100)}v{int(b*100)}": round(power(a, b, n), 2) for a, b in ((.8, .4), (.8, .5), (.8, .6))})
