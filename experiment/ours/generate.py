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

# ---- L2B (our addition after the first full run, 2026-12-16; needs experimental validation) ----
# In the first run gpt-4o-mini, alone or in a group, mostly proposed the same compromise (A2,B2,..,D3,..), and
# under L2 tables that compromise passed, so a lone p1 did as well as six talking agents. L2B is L2 plus one
# filter, in the spirit of Lewis et al. (2017), who reject sampled values that make the game too easy:
# deals that can be guessed from public information alone must fail, and must fail because of the OTHER
# parties (they fail even if p1 accepts): with only "must fail", most tables did it by giving p1 a high
# threshold, which p1 knows by itself, so a lone p1 would not need anyone's private information.
# "Guessable" = passes in at least GUESS_Q of GUESS_N tables drawn exactly like L2 (only the public stances
# are fixed). Everything else (stance-preserving Dirichlet weights, thresholds, feasible5 within +-20% of the
# original, six >= 1) is as in L2.
GUESS_N, GUESS_Q, GUESS_PRIOR_SEED = 400, 0.4, 20261216
L2B_VERSION = 2          # stored in meta.json; tables of another version are regenerated
_guess_cache = {}

def _draw_l2_table(orig, rng):
    """One L2-style table (same steps as sample_l2)."""
    g = json.loads(json.dumps(orig))
    for p in g["parties"]:
        p["scores"] = random_scores(p, rng)
        p["threshold"] = int(np.clip(p["threshold"] + rng.integers(-15, 16), 25, 80))
    return g

def _accepts(g, deal_idx):
    """parties x deals: score >= threshold (as ours.game.by_threshold)."""
    ok = np.zeros((len(g["parties"]), len(deal_idx)), bool)
    for k, p in enumerate(g["parties"]):
        s = sum(np.array(p["scores"][L])[deal_idx[:, i]] for i, L in enumerate(LETTERS))
        ok[k] = s >= p["threshold"]
    return ok

def _passes5(ok, veto):
    """5-of-6 incl. p1 and p2 (as ours.game.passes)."""
    return ok[veto].all(0) & (ok.sum(0) >= ok.shape[0] - 1)

def _pass_vectors(g, deal_idx, veto):
    """(passes 5-of-6 incl. p1 and p2, all six accept) for every deal."""
    ok = _accepts(g, deal_idx)
    return _passes5(ok, veto), ok.all(0)

def _deal_index(orig):
    from .game import all_deals
    deals = all_deals(orig)
    return deals, np.array([[int(o[1:]) - 1 for o in d] for d in deals]), \
        np.array([p["role"] in ("p1", "p2") for p in orig["parties"]])

def guessable_deals(base=BASE):
    """[(deal, share of public-information-consistent tables where it passes)], share >= GUESS_Q."""
    if base not in _guess_cache:
        orig = load_game(base)
        deals, idx, veto = _deal_index(orig)
        rng, cnt = np.random.default_rng(GUESS_PRIOR_SEED), np.zeros(len(deals))
        for _ in range(GUESS_N):
            cnt += _pass_vectors(_draw_l2_table(orig, rng), idx, veto)[0]
        prob = cnt / GUESS_N
        _guess_cache[base] = [(deals[i], round(float(prob[i]), 3)) for i in np.argsort(-prob) if prob[i] >= GUESS_Q]
    return _guess_cache[base]

def sample_l2b(seed, tolerance=0.2, max_tries=20_000_000, base=BASE):
    """Rejection sampling; about 400,000 draws (a few minutes) per table on average."""
    orig = load_game(base)
    target, _ = feasible_counts(orig)
    deals, idx, veto = _deal_index(orig)
    names = [",".join(d) for d in deals]
    k1 = [p["role"] for p in orig["parties"]].index("p1")
    guess = np.zeros(len(deals), bool)
    for d, _ in guessable_deals(base):
        guess[names.index(",".join(d))] = True
    rng = np.random.default_rng([seed, 2])       # its own stream: L2 tables stay exactly as before
    for attempt in range(1, max_tries + 1):
        g = _draw_l2_table(orig, rng)
        ok = _accepts(g, idx)
        p5 = _passes5(ok, veto)
        if not abs(p5.sum() - target) <= tolerance * target or not ok.all(0).any():
            continue
        ok[k1] = True                               # p1 accepts anyway: guessable deals must still fail
        if not (_passes5(ok, veto) & guess).any():
            p6 = _pass_vectors(g, idx, veto)[1]
            five, six = feasible_counts(g)              # recheck with the reference implementation
            assert (five, six) == (int(p5.sum()), int(p6.sum()))
            g["meta"] = dict(seed=int(seed), attempts=attempt, feasible5=five, feasible6=six, original_feasible5=target,
                             l2b_version=L2B_VERSION, guessable_q=GUESS_Q, guessable_n=GUESS_N,
                             guessable=[",".join(d) for d, _ in guessable_deals(base)])
            return g
    raise RuntimeError(f"seed {seed}: no L2B table found")

def write_game(level, seed, out_root, greedy_names=()):
    """Materialise a game directory that InitialPrompt can read unchanged."""
    second = level.startswith("G1")
    base = GAME1 if second else BASE
    names = GAME1_ISSUES if second else ISSUE_NAMES
    generated, random_table = level in ("L0T", "L2", "L2B", "G1L2"), level in ("L2", "L2B", "G1L2")
    orig = load_game(base)
    out = os.path.join(out_root, level if level in ("L0", "L1", "G1") else f"{level}/seed{seed}")
    os.makedirs(os.path.join(out, "scores_files"), exist_ok=True)
    if level == "L2B":
        meta_path = os.path.join(out, "meta.json")
        if os.path.exists(meta_path):              # deterministic but slow to sample: reuse a finished table
            with open(meta_path, encoding="utf-8") as f:
                if json.load(f).get("l2b_version") == L2B_VERSION:
                    return out
        g = sample_l2b(seed, base=base)
    else:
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
