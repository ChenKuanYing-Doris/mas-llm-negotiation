"""Free, rule-based check of the game design (NOT an LLM result).

Question: how often does a p1 who talks to nobody find a passing deal?
Guesser: p1 knows its own table and only the PUBLIC stance directions; it assumes every other
party splits 100 points equally over its stance issues and needs 50. It picks the deal with the
most predicted acceptances (veto first), then the highest own score.
"""
import json
from .game import BASE, load_game, all_deals, score, by_threshold, passes, feasible_counts, LETTERS
from .generate import sample_l2, rescale

def guess_deal(game, orig, assumed_threshold=50):
    p1 = next(p for p in game["parties"] if p["role"] == "p1")
    models = []
    for p in orig["parties"]:
        if p["role"] == "p1":
            continue
        issues = [L for L in LETTERS if max(p["scores"][L]) > 0]
        sc = {L: rescale(p["scores"][L], 100 / len(issues)) if L in issues else [0] * len(p["scores"][L]) for L in LETTERS}
        models.append(dict(p, scores=sc))
    def key(d):
        if score(p1, d) < p1["threshold"]:
            return (-1, 0, 0, 0)
        ok = [m for m in models if score(m, d) >= assumed_threshold]
        veto = any(m["role"] == "p2" for m in ok)
        return (veto, min(len(ok), 4), len(ok), score(p1, d))
    return max(all_deals(game), key=key)

def report(n=200):
    orig = load_game(BASE)
    f5, f6 = feasible_counts(orig)
    out = dict(original=dict(feasible5=f5, feasible6=f6, initial_deal_passes=passes(orig, by_threshold(orig, orig["initial_deal"]))))
    for t in (40, 50, 60):
        out["original"][f"guess_passes_t{t}"] = bool(passes(orig, by_threshold(orig, guess_deal(orig, orig, t))))
    games = [sample_l2(s) for s in range(1, n + 1)]
    l2 = dict(n=n, feasible5_mean=sum(g["meta"]["feasible5"] for g in games) / n,
              feasible5_min=min(g["meta"]["feasible5"] for g in games), feasible5_max=max(g["meta"]["feasible5"] for g in games),
              initial_deal_passes=sum(passes(g, by_threshold(g, g["initial_deal"])) for g in games) / n)
    for t in (40, 50, 60):
        l2[f"guess_pass_rate_t{t}"] = sum(passes(g, by_threshold(g, guess_deal(g, orig, t))) for g in games) / n
    out["L2"] = l2
    return out
