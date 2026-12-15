"""Sample the L2B score tables for several seeds in parallel processes (each takes minutes; no model calls).

    python -m ours.make_l2b 1-10
"""
import sys, time
from multiprocessing import Pool

def one(seed):
    from ours import generate
    t0 = time.time()
    out = generate.write_game("L2B", seed, "games_ours")
    return seed, out, time.time() - t0

if __name__ == "__main__":
    a, _, b = sys.argv[1].partition("-")
    todo = list(range(int(a), int(b or a) + 1))
    with Pool(len(todo)) as pool:
        for seed, out, dt in pool.imap_unordered(one, todo):
            print(f"seed {seed:2d}: {out}  ({dt:.0f}s)", flush=True)
