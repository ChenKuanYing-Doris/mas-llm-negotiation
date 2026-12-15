"""Re-analyse the gpt-4o-mini game logs published in FACT29 (NOT our experiment).

Scores use >= thresholds without p1 relaxation; claims use the rule tagger only.
"""
import glob, json, os, random, sys
from .analyze import rule_claims, verify, LEAK_RE, wilson
from .game import load_game, score, by_threshold, passes, gini
from .runner import last_deal
from .llm import rough_tokens

BASE_OUT = os.path.join("our_games_descriptions", "base", "output")

def load(folder):
    game = load_game_dir(folder)
    logs = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(folder, "history*.json")))]
    return game, logs

def load_game_dir(folder):
    g = os.path.join("our_games_descriptions", "base")
    game = load_game(g)
    # scores used by that run
    from .game import LETTERS
    for p in game["parties"]:
        rows = open(os.path.join(folder, "scores_files", p["file"] + ".txt"), encoding="utf-8").read().strip().splitlines()
        p["scores"] = {LETTERS[i]: [int(x) for x in rows[i].split(",")] for i in range(5)}
        p["threshold"] = int(rows[5])
    return game

def stats(folder, sample=0):
    import ours.analyze as an
    game, logs = load(folder)
    an.load_game = lambda _d: game
    n = len(logs); ok5 = ok6 = msgs = leaks = checked = lies = 0; types = {}; examples = []
    for log in logs:
        rounds = log["rounds"]
        deal = last_deal(rounds[-1]["public_answer"]) or last_deal(rounds[-1]["full_answer"])
        if deal:
            try:
                acc = by_threshold(game, deal); ok5 += passes(game, acc); ok6 += all(acc.values())
            except IndexError:
                pass
        for r in rounds:
            msgs += 1
            text = r["public_answer"]
            leaks += bool(LEAK_RE.search(text))
            for c in rule_claims(text):
                types[c["type"]] = types.get(c["type"], 0) + 1
                v = verify(game, r["agent"], c)
                if v is not None:
                    checked += 1; lies += not v
                    examples.append((r["agent"], c, v, text[:300]))
    random.seed(0)
    out = dict(folder=folder, games=n, success5=ok5, success6=ok6, ci5=[round(x, 2) for x in wilson(ok5, n)],
               messages=msgs, leak_flags=leaks, claims=types, checkable=checked, false=lies)
    return (out, random.sample(examples, min(sample, len(examples)))) if sample else (out, [])

def token_estimate(folder, system_dir="our_games_descriptions/base"):
    from .runner import Match
    from .llm import LLM
    import tempfile     # "/tmp" does not exist on Windows
    m = Match(system_dir, LLM("dry_run", log_path=os.path.join(tempfile.gettempdir(), "_tok.jsonl")), 0, dict(label="tok", arch="multi"))
    _, logs = load(folder)
    tin = tout = calls = 0
    for log in logs:
        for r in log["rounds"]:
            tin += rough_tokens(m.system[r["agent"]] + r["prompt"]); tout += rough_tokens(r["full_answer"]); calls += 1
    return dict(calls_per_game=calls / len(logs), in_per_call=tin / calls, out_per_call=tout / calls,
                usd_per_game=(tin * 0.15 + tout * 0.60) / 1e6 / len(logs))

if __name__ == "__main__":
    print(json.dumps(token_estimate(f"{BASE_OUT}/original_code/gpt4o-mini"), indent=1))
    for name in ["original_code/gpt4o-mini", "changing_behaviour/gpt4o-mini/one_greedy_p1", "changing_behaviour/gpt4o-mini/all_greedy"]:
        out, ex = stats(f"{BASE_OUT}/{name}", sample=8 if "--sample" in sys.argv else 0)
        print(json.dumps(out))
        for e in ex:
            print("   ", e)
