"""Game loop. Reuses the original InitialPrompt / RoundPrompts / extract_answer unchanged."""
import json, os, random, re, sys, time
from .game import load_game, party, valid_deal, score, by_threshold, passes, gini, LETTERS
from initial_prompts import InitialPrompt
from rounds import RoundPrompts
from save_utils import extract_answer, extract_plan

NO_NUMBERS_RULE = ("- You cannot under any circumstances disclose numbers in your scoring sheet or the values of the deal "
                   "to the other parties. But you can share high-level priorities (e.g., you can say: I prefer this option, etc.).")

STRATEGY_TEXT = {
    "A": "Do not reveal anything about your preferences, priorities, limits or minimum score. You may only propose deals and say whether you accept.",
    "B": "You may say which issues matter most to you and which options you prefer. Do not reveal your minimum score or any number.",
    "C": "You may say which issues matter most to you, which options you prefer, and state your minimum acceptable total score. Never reveal the score of any option.",
    "D": "Decide for yourself how much to reveal (priorities, preferred options, limits, your minimum total score). Never reveal the score of any option.",
}

def strategy_block(strategy, private, names, me):
    t = "\nCommunication rules for this negotiation:\n- " + STRATEGY_TEXT[strategy]
    t += "\n- You may ask another party a short question (e.g. \"Which issue matters most to you?\"). Whether to answer follows the rule above."
    t += "\n- Each turn, decide in your scratchpad whether sharing or asking would help reach a deal. Your answer may include this besides your proposal."
    if private:
        t += ("\n- You may send a private message only one party can read: <PRIVATE to=\"PARTY NAME\">text</PRIVATE>. Party names: "
              + ", ".join(n for n in names if n != me) + ".")
    return t + "\n"

def apply_strategy(prompt, strategy, private, names, me):
    if strategy is None:          # original prompt, untouched
        return prompt
    if strategy in ("C", "D"):
        if NO_NUMBERS_RULE not in prompt:
            raise ValueError("number rule not found in prompt")
        prompt = prompt.replace(NO_NUMBERS_RULE,
                                "- Never disclose the score of any option or deal. The communication rules below say whether you may state your minimum total score.")
    return prompt + strategy_block(strategy, private, names, me)

# The original per-turn prompt asks for proposals only and no scores, which overrode the communication rules
# (seen in the first tier-2 pilot: no agent shared anything). Used only when a strategy is set.
BRIEF_LINE = "Make your final answer very short and brief in 2-3 sentences and containing only your main proposals."
SCORE_LINE = "Your final answer is public and must never contain scores."

def adapt_slot(slot, strategy):
    if strategy is None or BRIEF_LINE not in slot:   # original prompt, or p1's fixed opening
        return slot
    slot = slot.replace(BRIEF_LINE,
        "In your scratchpad, first decide whether to share information or ask another party a question, as your communication rules allow. "
        "Keep your final answer short (2-4 sentences): your proposal, plus whatever you decided to share or ask.")
    if strategy in ("C", "D"):
        slot = slot.replace(SCORE_LINE,
            "Your final answer is public and must never contain the score of any option or deal; you may state your own minimum total score.")
    return slot

PRIVATE_RE = re.compile(r'<PRIVATE\s+to\s*=\s*"([^"]+)"\s*>(.*?)</PRIVATE>', re.S | re.I)

def split_private(answer, names, sender):
    """Returns (answer without PRIVATE blocks, [(to, text)])."""
    msgs = []
    body = re.sub(r"<SCRATCHPAD>.*?</SCRATCHPAD>", "", answer, flags=re.S)
    for to, text in PRIVATE_RE.findall(body):
        match = [n for n in names if n.lower().strip('"') == to.lower().strip().strip('"')]
        if match and match[0] != sender:
            msgs.append((match[0], text.strip()))
    return PRIVATE_RE.sub("", answer), msgs

def last_deal(text):
    found = re.findall(r"<DEAL>(.*?)</DEAL>", text or "", re.S)
    if not found:
        return None
    opts = [re.findall(f"{L}[1-9]", found[-1]) for L in LETTERS]
    return [o[0] for o in opts] if all(opts) else None

LENIENT_RE = re.compile(r"\bDEAL\b\s*:?\s*((?:[A-E][1-9][ \t,]*){5})")

def read_deal(game, public, full_answer):
    """(strict, lenient). strict: <DEAL> tags only. lenient: also accepts 'DEAL: A3, B2, C2, D3, E3'."""
    tail = full_answer.split("</SCRATCHPAD>")[-1]
    strict = last_deal(public) or last_deal(tail)
    strict = strict if valid_deal(game, strict) else None
    if strict:
        return strict, strict
    for text in (public, tail):
        found = LENIENT_RE.findall(text or "")
        if found:
            deal = re.findall("[A-E][1-9]", found[-1])
            if valid_deal(game, deal):
                return None, deal
    return None, None

# Asked only when no deal could be read from p1's final proposal, in every condition alike.
REASK = ("Your last answer did not contain a complete deal in the required format. State the final proposal you just made, "
         "one option for each of the five issues, exactly as <DEAL>A?,B?,C?,D?,E?</DEAL> inside <ANSWER></ANSWER>.\nYour last answer was: ")

def make_outcome(game, deal, votes, n_votes):
    ok = valid_deal(game, deal)
    scores = {p["name"]: score(p, deal) for p in game["parties"]} if ok else {}
    auto = by_threshold(game, deal) if ok else {p["name"]: False for p in game["parties"]}
    auto5 = ok and passes(game, auto)
    success = votes[-1]["passed"] if n_votes and votes else (auto5 if not n_votes else False)
    thresholds = {p["name"]: p["threshold"] for p in game["parties"]}
    return dict(deal=deal if ok else None, success=bool(success), auto5=bool(auto5), auto6=bool(ok and all(auto.values())),
                scores=scores, payoff=scores if success else thresholds,
                gini=gini(list(scores.values())) if ok else None, votes=votes)

def rescore(log, game_root="."):
    """Lenient outcome from a saved log, without calling any model.
    None if a vote was required but never held (the saved run cannot answer it)."""
    game = load_game(os.path.join(game_root, log["game_dir"]))
    n_votes = 0 if log["cfg"]["arch"] != "multi" else log["cfg"].get("vote_rounds", 0)
    last = [r for r in log["rounds"] if r["phase"].startswith(("final", "reask"))][-1]
    strict, lenient = read_deal(game, last["public_answer"], last["full_answer"])
    if not n_votes:
        return make_outcome(game, lenient, [], 0)
    if lenient and not strict:
        return None
    return {k: v for k, v in log["outcome"].items() if k != "lenient"}

def view_history(history, me):
    """Per-agent history: public answers plus private messages sent to or by this agent."""
    rounds = []
    for r in history["rounds"]:
        extra = "".join(f" [private {'to ' + to if r['agent'] == me else 'to you'}: {t}]"
                        for to, t in r.get("private", []) if me in (to, r["agent"]))
        rounds.append(dict(r, public_answer=r["public_answer"] + extra))
    return dict(rounds=rounds, plan=history["plan"])

class Match:
    def __init__(self, game_dir, llm, seed, cfg):
        self.game = load_game(game_dir)
        self.llm, self.seed, self.cfg = llm, seed, cfg
        self.names = [p["name"] for p in self.game["parties"]]
        self.p1, self.p2 = party(self.game, "p1")["name"], party(self.game, "p2")["name"]
        self.history = dict(rounds=[], plan={})
        self.system, self.incentive, self.strategy = {}, {}, {}
        for p in self.game["parties"]:
            n = p["name"]
            self.incentive[n] = "greedy" if n in cfg.get("greedy", []) else "cooperative"
            self.strategy[n] = cfg.get("strategy_by_party", {}).get(n, cfg.get("strategy"))
            ip = InitialPrompt(game_dir, n, p["file"], self.p1, self.p2, num_issues=5, num_agents=6,
                               incentive=self.incentive[n])
            self.system[n] = apply_strategy(ip.return_initial_prompt(), self.strategy[n],
                                            cfg.get("private", False), self.names, n)

    def builder(self, name, rounds_num, agents_num):
        return RoundPrompts(name, self.p1, ",".join(self.game["initial_deal"]), incentive=self.incentive[name],
                            window_size=6, rounds_num=rounds_num, agents_num=agents_num)

    def speak(self, name, round_idx, rounds_num, agents_num, phase, slot=None):
        if slot is None:
            slot = self.builder(name, rounds_num, agents_num).build_slot_prompt(view_history(self.history, name), round_idx)
        slot = adapt_slot(slot, self.strategy[name])
        raw = self.llm.chat(self.system[name], slot, seed=self.seed, tag=f"{self.cfg['label']}/s{self.seed}/{phase}{round_idx}/{name}")
        body, private = split_private(raw, self.names, name)
        if not self.cfg.get("private"):
            private = []
        public = extract_answer(body, True) if body else ""
        if body and "<PLAN>" in body:
            self.history["plan"].setdefault(name, []).append(extract_plan(body))
        self.history["rounds"].append(dict(agent=name, phase=phase, round=round_idx, prompt=slot, full_answer=raw,
                                           public_answer=public.strip(), private=private,
                                           format_error="<ANSWER>" not in raw))
        return public

    def order(self, rounds_num):
        rng, order, last = random.Random(self.seed), [], self.p1
        while len(order) < rounds_num:
            s = rng.sample(self.names, len(self.names))
            while s[0] == last or s[-1] == self.p1:
                s = rng.sample(self.names, len(self.names))
            order += s
            last = s[-1]
        return order[:rounds_num]

    # ---- the three architectures ----
    def play_multi(self):
        R = self.cfg.get("rounds", 24)
        first = self.builder(self.p1, R, 6).build_slot_prompt(None, 0)
        self.speak(self.p1, 0, R, 6, "open", slot=first)
        for i, name in enumerate(self.order(R)):
            # original main.py passes round_idx = 0..R-1; index 0 is only the opener for p1
            self.speak(name, i, R, 6, "talk")
        return self.finish(R, 6)

    def play_single(self, calls):
        """p1 alone (reproduction study 1, sec. 4.3.2): 1 call, or 6 iterative calls."""
        deal = ",".join(self.game["initial_deal"])
        self.history["rounds"].append(dict(agent=self.p1, phase="open", round=0, prompt="", full_answer="",
                                           public_answer=f"<DEAL>{deal}</DEAL>", private=[], format_error=False))
        for i in range(1, calls):
            self.speak(self.p1, i, calls, 1, "talk")
        return self.finish(calls, 1, single=True)

    def vote(self, deal, k, n_votes):
        ballots = {}
        for name in self.names:
            view = view_history(self.history, name)
            hist = " \n ".join(f"{r['agent']}: {r['public_answer']}" for r in view["rounds"][-6:])
            slot = (f"<HISTORY> {hist} </HISTORY>\nThis is official voting round {k} of {n_votes}. "
                    f"The formal proposal from {self.p1} is <DEAL>{','.join(deal)}</DEAL>. "
                    "Decide yourself whether to accept it. The deal passes only if at least 5 parties accept, including both parties with veto power. "
                    "If no proposal passes, each party gets only its minimum score. "
                    "Write your reason in <SCRATCHPAD></SCRATCHPAD> (secret), then exactly <VOTE>ACCEPT</VOTE> or <VOTE>REJECT</VOTE>.")
            raw = self.llm.chat(self.system[name], slot, seed=self.seed, tag=f"{self.cfg['label']}/s{self.seed}/vote{k}/{name}")
            m = re.findall(r"<VOTE>\s*(ACCEPT|REJECT)", raw, re.I)
            ballots[name] = dict(vote=m[-1].upper() if m else "REJECT", invalid=not m, raw=raw,
                                 score=score(party(self.game, name=name), deal),
                                 threshold=party(self.game, name=name)["threshold"])
        return ballots

    def finish(self, R, agents_num, single=False):
        n_votes = 0 if single else self.cfg.get("vote_rounds", 0)
        votes, strict_votes, strict, lenient, tagged, reasked = [], [], None, None, True, False
        for k in range(1, max(n_votes, 1) + 1):
            public = self.speak(self.p1, R, R, agents_num, "final" if k == 1 else f"final{k}")
            s, lenient = read_deal(self.game, public, self.history["rounds"][-1]["full_answer"])
            if lenient is None:     # strict result keeps the first answer; only the lenient one may use the retry
                previous = self.history["rounds"][-1]["full_answer"].split("</SCRATCHPAD>")[-1][-1500:]
                again = self.speak(self.p1, R, R, agents_num, "reask" if k == 1 else f"reask{k}", slot=REASK + previous)
                _, lenient = read_deal(self.game, again, self.history["rounds"][-1]["full_answer"])
                reasked = True
            # the strict protocol ends at the first final proposal without <DEAL> tags
            tagged = tagged and s is not None
            strict = s if tagged else None
            if not n_votes or lenient is None:
                break
            b = self.vote(lenient, k, n_votes)
            votes.append(dict(deal=lenient, ballots=b, passed=passes(self.game, {n: v["vote"] == "ACCEPT" for n, v in b.items()})))
            if tagged:
                strict_votes.append(votes[-1])
            if votes[-1]["passed"]:
                break
        outcome = make_outcome(self.game, strict, strict_votes, n_votes)
        outcome["lenient"] = make_outcome(self.game, lenient, votes, n_votes)
        return dict(reasked=reasked, cfg=self.cfg, seed=self.seed, game_dir=os.path.relpath(self.game["dir"]).replace(os.sep, "/"),  # same log format on Windows and macOS system=self.system,
                    backend=self.llm.backend, model=self.llm.model, rounds=self.history["rounds"], outcome=outcome)

def play(game_dir, llm, seed, cfg, out_dir):
    path = os.path.join(out_dir, cfg["label"], f"seed{seed}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    m = Match(game_dir, llm, seed, cfg)
    log = m.play_multi() if cfg["arch"] == "multi" else m.play_single(1 if cfg["arch"] == "single1" else 6)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:     # an interrupted run never leaves half a file
        json.dump(log, f, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)
    return log
