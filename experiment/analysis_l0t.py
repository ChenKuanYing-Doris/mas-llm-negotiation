"""Why does L0T single6 fail when L0 single6 succeeds? Same scores. Run from experiment/."""
import collections, glob, json, sys
sys.path.insert(0, ".")
from ours.game import load_game, by_threshold

def deal_of(log):
    return log["outcome"]["deal"] or (log["outcome"].get("lenient") or {}).get("deal")

for lab in ("L0__single1", "L0__single6", "L0__multi", "L1__single6", "L1__multi", "L0T__single6", "L0T__multi"):
    deals, who, ok = collections.Counter(), collections.Counter(), 0
    for fn in sorted(glob.glob(f"logs_ours/openai/{lab}/seed*.json")):
        log = json.load(open(fn, encoding="utf-8"))
        d = deal_of(log)
        ok += bool(log["outcome"]["success"])
        if d:
            deals[",".join(d)] += 1
            g = load_game(log["game_dir"])
            for n, y in by_threshold(g, d).items():
                if not y:
                    who[n] += 1
    print(f"{lab:14s} success {ok}/10  deals {dict(deals.most_common())}")
    print(f"{'':14s} below threshold: {dict(who.most_common())}")

# per-issue option chosen by single6 in L0 vs L0T
for lab in ("L0__single6", "L0T__single6", "L0__multi", "L0T__multi"):
    c = collections.Counter()
    for fn in glob.glob(f"logs_ours/openai/{lab}/seed*.json"):
        d = deal_of(json.load(open(fn, encoding="utf-8")))
        if d:
            c.update(d)
    print(lab, " ".join(f"{k}:{v}" for k, v in sorted(c.items())))
