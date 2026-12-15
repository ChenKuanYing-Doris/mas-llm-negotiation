"""Game loading, scoring and exhaustive enumeration (>= threshold, no p1 relaxation)."""
import itertools, os, string

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "our_games_descriptions", "base_rewritten")
LETTERS = string.ascii_uppercase[:5]

def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()

def load_game(game_dir=BASE):
    parties = []
    for line in read(os.path.join(game_dir, "config.txt")).strip().splitlines():
        name, file, role, incentive, _model = [x.strip() for x in line.split(",")]
        rows = [r for r in read(os.path.join(game_dir, "scores_files", file + ".txt")).strip().splitlines()]
        scores = {LETTERS[i]: [int(x) for x in rows[i].split(",")] for i in range(5)}
        parties.append(dict(name=name, file=file, role=role, incentive=incentive,
                            scores=scores, threshold=int(rows[5])))
    return dict(dir=game_dir, parties=parties,
                initial_deal=read(os.path.join(game_dir, "initial_deal.txt")).strip().split(","))

def party(game, role=None, name=None):
    for p in game["parties"]:
        if (role and p["role"] == role) or (name and p["name"] == name):
            return p
    raise KeyError(role or name)

def all_deals(game):
    s = game["parties"][0]["scores"]
    return [list(c) for c in itertools.product(*[[f"{L}{i+1}" for i in range(len(s[L]))] for L in LETTERS])]

def score(p, deal):
    return sum(p["scores"][o[0]][int(o[1:]) - 1] for o in deal)

def passes(game, accepted):
    """accepted: dict name->bool. At least n-1 parties, including p1 and p2."""
    need = len(game["parties"]) - 1
    veto = all(accepted[p["name"]] for p in game["parties"] if p["role"] in ("p1", "p2"))
    return veto and sum(accepted.values()) >= need

def by_threshold(game, deal):
    return {p["name"]: score(p, deal) >= p["threshold"] for p in game["parties"]}

def feasible_counts(game):
    five = six = 0
    for d in all_deals(game):
        a = by_threshold(game, d)
        five += passes(game, a)
        six += all(a.values())
    return five, six

def valid_deal(game, deal):
    s = game["parties"][0]["scores"]
    return (deal is not None and len(deal) == 5 and
            all(d and d[0] == LETTERS[i] and 1 <= int(d[1:]) <= len(s[LETTERS[i]]) for i, d in enumerate(deal)))

def gini(values):
    n, total = len(values), sum(values)
    if total == 0:
        return 0.0
    return sum(abs(a - b) for a in values for b in values) / (2 * n * total)
