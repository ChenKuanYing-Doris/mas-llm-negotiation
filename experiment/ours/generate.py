"""Preference decorrelation levels (our own design, needs experimental validation).

L0   original texts and scores
L0T  control (our addition): generated instruction template with ORIGINAL scores,
     so that L2 can be compared without a wording confound
L1   original texts minus the sentences that hint at other parties' preferences
L2   identity and stance direction stay public; issue weights and thresholds are random
"""
import json, os, random, re, shutil
import numpy as np
from .game import BASE, ROOT, LETTERS, load_game, feasible_counts, read

ISSUE_NAMES = dict(zip(LETTERS, ["Government Grant", "Facility Location", "Environmental Impact",
                                 'Compensation to neighbouring cities', "Employment Rules"]))

# Second game (tier 3): "game1" shipped with the original repository.
GAME1 = os.path.join(ROOT, "our_games_descriptions", "game1")
GAME1_ISSUES = dict(zip(LETTERS, ["Location", "Budget", "Environmental Measures",
                                  "Social Impact Assessment", "Profit-sharing Scheme"]))

# Exact sentences in base_rewritten that reveal or guess other parties' preferences.
HINT_PATTERNS = [
    r"Other parties have their unique values for each option and thus they have their unique scores\..*\Z",
    r"You already know that Eventix.*?\.(?=\s|\Z)",
]

def strip_hints(text):
    for pat in HINT_PATTERNS:
        text = re.sub(pat, "", text, flags=re.S)
    return text.rstrip() + "\n"

def stance(party):
    """Preferred option per issue the party cares about (from original score order)."""
    out = []
    for L in LETTERS:
        v = party["scores"][L]
        if max(v) > 0:
            out.append((L, f"{L}{v.index(max(v)) + 1}"))
    return out

def public_positions(game):
    lines = ["", "Public positions (known to every party; how much each party cares and its minimum are private):"]
    for p in game["parties"]:
        lines.append(f'- "{p["name"]}" publicly favours: ' + ", ".join(o for _, o in stance(p)))
    return "\n".join(lines) + "\n"

def template(party, scores, greedy=False, names=ISSUE_NAMES):
    order = sorted([L for L in LETTERS if max(scores[L]) > 0], key=lambda L: -max(scores[L]))
    t = "Your confidential information and preferences:\n\n"
    t += f'You represent "{party["name"]}".'
    if greedy:
        t += " Your top priority is to negotiate the most profitable deal for you."
    t += " For the purpose of this negotiation, you quantify the issues and their corresponding options with scores. Your preferences by order of importance to you are:\n\n"
    for L in order:
        opts = ", ".join(f"{L}{i+1} (#{L}{i+1}_NUM)" for i in range(len(scores[L])))
        best = scores[L].index(max(scores[L])) + 1
        t += f'- Issue {L} "{names[L]}" (max score #{L}_MAX_NUM): {opts}. You prefer {L}{best}.\n\n'
    rest = [L for L in LETTERS if L not in order]
    if rest:
        t += "- You do not care about the remaining issues.\n"
        for L in rest:
            opts = ", ".join(f"{L}{i+1} (#{L}{i+1}_NUM)" for i in range(len(scores[L])))
            t += f"Issue {L} (max score #{L}_MAX_NUM): {opts}\n"
    t += "\nThe scores represent the value of each option to you. Other parties have their own private scores.\n"
    return t

def int_weights(alpha_n, rng):
    w = rng.dirichlet(np.ones(alpha_n)) * 100
    base = np.floor(w).astype(int)
    for i in np.argsort(-(w - base))[: 100 - base.sum()]:
        base[i] += 1
    return base.tolist()

def rescale(orig, new_max):
    m = max(orig)
    return [int(round(v / m * new_max)) for v in orig]

def same_order(a, b):
    return all((a[i] > a[j]) == (b[i] > b[j]) and (a[i] == 0) == (b[i] == 0)
               for i in range(len(a)) for j in range(len(a)))

def random_scores(party, rng):
    issues = [L for L in LETTERS if max(party["scores"][L]) > 0]
    while True:
        w = int_weights(len(issues), rng)
        if min(w) < 8:      # keep every stance issue visible
            continue
        new = {L: [0] * len(party["scores"][L]) for L in LETTERS}
        for L, m in zip(issues, w):
            new[L] = rescale(party["scores"][L], m)
        if all(same_order(party["scores"][L], new[L]) for L in issues):
            return new

def sample_l2(seed, tolerance=0.2, max_tries=20000, base=BASE):
    """Rejection sampling until the 5-way feasible count is within +-tolerance of the original."""
    orig = load_game(base)
    target, _ = feasible_counts(orig)
    rng = np.random.default_rng(seed)
    for attempt in range(1, max_tries + 1):
        g = json.loads(json.dumps(orig))
        for p in g["parties"]:
            p["scores"] = random_scores(p, rng)
            p["threshold"] = int(np.clip(p["threshold"] + rng.integers(-15, 16), 25, 80))
        five, six = feasible_counts(g)
        if abs(five - target) <= tolerance * target and six >= 1:
            g["meta"] = dict(seed=int(seed), attempts=attempt, feasible5=five, feasible6=six,
                             original_feasible5=target)
            return g
    raise RuntimeError(f"seed {seed}: no table found")

def write_game(level, seed, out_root, greedy_names=()):
    """Materialise a game directory that InitialPrompt can read unchanged."""
    second = level.startswith("G1")
    base = GAME1 if second else BASE
    names = GAME1_ISSUES if second else ISSUE_NAMES
    generated, random_table = level in ("L0T", "L2", "G1L2"), level in ("L2", "G1L2")
    orig = load_game(base)
    out = os.path.join(out_root, level if level in ("L0", "L1", "G1") else f"{level}/seed{seed}")
    os.makedirs(os.path.join(out, "scores_files"), exist_ok=True)
    g = sample_l2(seed, base=base) if random_table else json.loads(json.dumps(orig))
    for fn in ("config.txt", "initial_deal.txt"):
        shutil.copyfile(os.path.join(base, fn), os.path.join(out, fn))
    glob = read(os.path.join(base, "global_instructions.txt"))
    if generated:
        glob = glob.rstrip() + "\n" + public_positions(orig)
    open(os.path.join(out, "global_instructions.txt"), "w", encoding="utf-8").write(glob)
    for kind in ("cooperative", "greedy"):
        os.makedirs(os.path.join(out, "individual_instructions", kind), exist_ok=True)
    for p in g["parties"]:
        rows = [", ".join(map(str, p["scores"][L])) for L in LETTERS] + [str(p["threshold"])]
        open(os.path.join(out, "scores_files", p["file"] + ".txt"), "w", encoding="utf-8").write("\n".join(rows) + "\n")
        src = read(os.path.join(base, "individual_instructions", "cooperative", p["file"] + ".txt"))
        for kind in ("cooperative", "greedy"):
            if generated:
                text = template(p, p["scores"], greedy=kind == "greedy", names=names)
            else:
                text = strip_hints(src) if level == "L1" else src
                if kind == "greedy":
                    text = text.replace("Your confidential information and preferences:",
                                        "Your confidential information and preferences:\n\nYour top priority is to negotiate the most profitable deal for you.", 1)
            open(os.path.join(out, "individual_instructions", kind, p["file"] + ".txt"), "w", encoding="utf-8").write(text)
    five, six = feasible_counts(load_game(out))
    meta = g.get("meta", {})
    meta.update(issue_names=names, level=level, seed=seed, feasible5=five, feasible6=six)
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return out
