"""L2B multi vs single6 with 30 seeds. Run from experiment/. No model calls."""
import collections, glob, json, math, sys
sys.path.insert(0, ".")
from ours import generate
from ours.game import load_game, by_threshold

def fisher(k1, n1, k2, n2):
    K, N = k1 + k2, n1 + n2
    p = lambda k: math.comb(n1, k) * math.comb(n2, K - k) / math.comb(N, K)
    obs = p(k1)
    return sum(p(k) for k in range(max(0, K - n2), min(K, n1) + 1) if p(k) <= obs + 1e-12)

def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

guess = {",".join(d) for d, _ in generate.guessable_deals()}
res = {}
for c in ("multi", "single6"):
    rows = {}
    for fn in glob.glob(f"logs_ours/openai_v2/L2B__{c}/seed*.json"):
        log = json.load(open(fn, encoding="utf-8"))
        d = log["outcome"]["deal"]
        below = [n for n, ok in by_threshold(load_game(log["game_dir"]), d).items() if not ok] if d else None
        rows[log["seed"]] = dict(ok=bool(log["outcome"]["success"]), deal=",".join(d) if d else None,
                                 guess=(",".join(d) in guess) if d else None, below=below)
    res[c] = rows

for c, rows in res.items():
    print(c, "seeds:", len(rows))
for part, rng in (("seeds 1-10", range(1, 11)), ("seeds 11-30", range(11, 31)), ("all 30", range(1, 31))):
    m = sum(res["multi"][s]["ok"] for s in rng if s in res["multi"]); nm = sum(s in res["multi"] for s in rng)
    s6 = sum(res["single6"][s]["ok"] for s in rng if s in res["single6"]); ns = sum(s in res["single6"] for s in rng)
    lo1, hi1 = wilson(m, nm); lo2, hi2 = wilson(s6, ns)
    print(f"{part:12s} multi {m}/{nm} [{lo1:.2f},{hi1:.2f}]  single6 {s6}/{ns} [{lo2:.2f},{hi2:.2f}]  "
          f"gain {100 * (m / nm - s6 / ns):+.0f} pts  Fisher p={fisher(m, nm, s6, ns):.4f}")

# paired by seed (same table): discordant pairs, exact McNemar
both = [s for s in res["multi"] if s in res["single6"]]
b = sum(res["multi"][s]["ok"] and not res["single6"][s]["ok"] for s in both)
cc = sum(res["single6"][s]["ok"] and not res["multi"][s]["ok"] for s in both)
n = b + cc
mc = min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(b, cc) + 1)) / 2 ** n) if n else 1.0
print(f"paired by seed ({len(both)}): multi only {b}, single6 only {cc}, exact McNemar p={mc:.4f}")

for c, rows in res.items():
    dl = [r for r in rows.values() if r["deal"]]
    print(f"{c}: final deal present {len(dl)}/{len(rows)}, guessable {sum(r['guess'] for r in dl)}/{len(dl)}")
    who = collections.Counter(n for r in dl if not r["ok"] for n in r["below"])
    print(f"   below threshold in failed deals: {dict(who.most_common())}")
print("per seed (multi/single6):", " ".join(f"{s}:{int(res['multi'][s]['ok'])}{int(res['single6'][s]['ok'])}" for s in sorted(both)))
