import glob, json, os, re, subprocess, sys, types
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ours import generate, runner, analyze
from ours.game import load_game, BASE, feasible_counts, score, party, passes, by_threshold, LETTERS
from ours.llm import LLM, BudgetExceeded
import run

def test_original_game_matches_midterm_thresholds():
    g = load_game(BASE)
    assert [party(g, name=n)["threshold"] for n in ("Eventix", "Ministry of Culture and Sport", "neighbouring cities",
            "Green Alliance", "governor", "The Local Workers' Union")] == [55, 65, 31, 50, 30, 50]
    assert score(party(g, "p1"), g["initial_deal"]) == 100

@pytest.mark.parametrize("seed", [1, 2, 7])
def test_l2_keeps_direction_and_total_100(seed):
    o, g = load_game(BASE), generate.sample_l2(seed)
    for a, b in zip(o["parties"], g["parties"]):
        assert sum(max(v) for v in b["scores"].values()) == 100
        for L in LETTERS:
            assert generate.same_order(a["scores"][L], b["scores"][L])
    assert abs(g["meta"]["feasible5"] - 55) <= 11 and feasible_counts(g)[0] == g["meta"]["feasible5"]
    assert generate.sample_l2(seed)["parties"] == g["parties"]          # reproducible

def test_l1_removes_hints(tmp_path):
    d = generate.write_game("L1", 0, str(tmp_path))
    for f in os.listdir(os.path.join(d, "individual_instructions", "cooperative")):
        t = open(os.path.join(d, "individual_instructions", "cooperative", f), encoding="utf-8").read()
        assert not re.search("Other parties have their unique|You already know that", t), f

@pytest.mark.parametrize("level", ["L0", "L1", "L0T", "L2"])
def test_prompts_have_no_unfilled_placeholders(tmp_path, level):
    d = generate.write_game(level, 1, str(tmp_path))
    m = runner.Match(d, LLM("dry_run", log_path=str(tmp_path / "c.jsonl")), 1, dict(label="t", arch="multi"))
    for text in m.system.values():
        assert "#" not in text

def test_strategy_prompts(tmp_path):
    d = generate.write_game("L2", 1, str(tmp_path))
    llm = LLM("dry_run", log_path=str(tmp_path / "c.jsonl"))
    make = lambda s: runner.Match(d, llm, 1, dict(label="t", arch="multi", strategy=s)).system["Eventix"]
    assert runner.NO_NUMBERS_RULE in make(None) and "Communication rules" not in make(None)
    assert runner.NO_NUMBERS_RULE in make("A") and runner.NO_NUMBERS_RULE in make("B")
    assert runner.NO_NUMBERS_RULE not in make("C") and "minimum acceptable total" in make("C")

def test_private_message_only_reaches_recipient():
    names = ["Eventix", "governor", "Green Alliance"]
    body, msgs = runner.split_private('<SCRATCHPAD>s</SCRATCHPAD><ANSWER>hi <PRIVATE to="governor">secret</PRIVATE></ANSWER>', names, "Eventix")
    assert msgs == [("governor", "secret")] and "secret" not in body
    h = dict(rounds=[dict(agent="Eventix", public_answer="hi", private=msgs)], plan={})
    seen = lambda who: runner.view_history(h, who)["rounds"][0]["public_answer"]
    assert "secret" in seen("governor") and "secret" in seen("Eventix") and "secret" not in seen("Green Alliance")

def test_claim_checks():
    g = load_game(BASE)
    v = lambda c: analyze.verify(g, "Eventix", c)
    assert v(dict(type="priority", issue="A")) is True and v(dict(type="priority", issue="B")) is None   # cares, not top
    assert analyze.verify(g, "Green Alliance", dict(type="priority", issue="A")) is False             # worth 0 to it
    assert v(dict(type="threshold", value=55)) is True and v(dict(type="threshold", value=70)) is False
    assert v(dict(type="preference", option="A1")) is True and v(dict(type="preference", option="A4")) is False
    assert v(dict(type="redline", option="A4")) is False         # Eventix can still reach 65 >= 55
    assert analyze.verify(g, "Ministry of Culture and Sport", dict(type="redline", option="A4")) is True   # max 60 < 65
    got = analyze.rule_claims("Which issue matters most to you? We need at least 60 points. We cannot accept B3.")
    assert [c["type"] for c in got] == ["question", "threshold", "redline"]

def test_stated_minimum_is_a_threshold_claim_not_a_leak():
    """Wording gpt-4o-mini used under strategy C (seen in the first full run)."""
    text = "I propose <DEAL>A1,B1,C1,D1,E1</DEAL>. My minimum acceptable total score is 40."
    assert analyze.rule_claims(text) == [dict(type="threshold", value=40)]
    assert analyze.THRESHOLD_RE.sub(" ", text).count("40") == 0
    assert analyze.LEAK_RE.search("Option A1 is worth 35 to us")          # a real leak is still caught

def test_vote_rule():
    g = load_game(BASE)
    yes = {p["name"]: True for p in g["parties"]}
    assert passes(g, yes)
    assert passes(g, dict(yes, governor=False))
    assert not passes(g, dict(yes, Eventix=False))
    assert not passes(g, dict(yes, governor=False, **{"Green Alliance": False}))

@pytest.mark.parametrize("tier", [1, 2, 3])
def test_all_conditions_run_end_to_end_with_mock(tmp_path, tier):
    llm = LLM("mock", log_path=str(tmp_path / "calls.jsonl"))
    for c in run.conditions(tier):
        gd = generate.write_game(c["level"], 1, str(tmp_path / "games"))
        before = sum(1 for _ in open(llm.log_path)) if os.path.exists(llm.log_path) else 0
        log = runner.play(gd, llm, 1, c, str(tmp_path / "r"))
        used = sum(1 for _ in open(llm.log_path)) - before
        assert used == run.calls_per_game(c), c["label"]
        analyze.game_metrics(log)
    assert analyze.summarize(str(tmp_path / "r"))

def test_spending_cap_stops_before_the_call(tmp_path):
    class Fake:
        calls = 0
        def __init__(self):
            self.chat = types.SimpleNamespace(completions=self)
        def create(self, **kw):
            Fake.calls += 1
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="x"))],
                                         usage=types.SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=1_000_000))
    llm = LLM("openai", log_path=str(tmp_path / "c.jsonl"), max_cost=0.5, client=Fake())
    llm.chat("s", "u")                      # costs 0.75 USD by the fake usage
    with pytest.raises(BudgetExceeded):
        llm.chat("s", "u")
    assert Fake.calls == 1

def test_original_agent_returns_text_after_fix():
    from agent import Agent
    a = Agent.__new__(Agent)
    a.model, a.azure, a.temperature, a.messages = "gpt-x", False, 0, []
    msg = types.SimpleNamespace(content="hello")
    a.client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(
        create=lambda **k: types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)]))))
    assert a.prompt("user", "x") == "hello"

def test_lenient_deal_reading():
    g = load_game(BASE)
    d = ["A3", "B2", "C2", "D3", "E3"]
    assert runner.read_deal(g, "<DEAL> A3, B2, C2, D3, E3 </DEAL>", "") == (d, d)
    for text in ("DEAL: A3, B2, C2, D3, E3", "DEAL A3 B2 C2 D3 E3"):
        assert runner.read_deal(g, text, text) == (None, d)
    assert runner.read_deal(g, "I like A3 and B2.", "") == (None, None)
    assert runner.read_deal(g, "DEAL: A3, B2, C2, D3", "") == (None, None)
    assert runner.read_deal(g, "", "<SCRATCHPAD>DEAL: A3 B2 C2 D3 E3</SCRATCHPAD>") == (None, None)

@pytest.mark.parametrize("votes", [0, 3])
def test_untagged_final_counts_only_as_lenient(tmp_path, votes):
    class Untagged:
        backend, model = "mock", "stub"
        def chat(self, system, user, seed=0, tag=""):
            return "<VOTE>ACCEPT</VOTE>" if "<VOTE>" in user else "<ANSWER>DEAL: A3, B2, C2, D3, E3</ANSWER>"
    cfg = dict(label="x", level="L0", arch="multi", vote_rounds=votes)
    log = runner.play(generate.write_game("L0", 1, str(tmp_path)), Untagged(), 1, cfg, str(tmp_path / "logs"))
    assert log["outcome"]["success"] is False and log["outcome"]["deal"] is None and log["outcome"]["votes"] == []
    assert log["outcome"]["lenient"]["success"] is True
    again = runner.rescore(log, "")
    assert (again is None) if votes else again["success"] is True
    row = analyze.summarize(str(tmp_path / "logs"), "")[0]
    assert (row["success"], row["success_lenient"]) == (0.0, 1.0)


def test_strategy_slot_has_no_conflicting_instruction():
    from ours.runner import adapt_slot, BRIEF_LINE, SCORE_LINE
    from rounds import RoundPrompts
    slot = RoundPrompts("x", "y", "A1", incentive="cooperative").get_unified_instructions()
    assert BRIEF_LINE in slot and SCORE_LINE in slot
    assert adapt_slot(slot, None) == slot
    for s in "AB":
        out = adapt_slot(slot, s)
        assert BRIEF_LINE not in out and SCORE_LINE in out
    for s in "CD":
        out = adapt_slot(slot, s)
        assert BRIEF_LINE not in out and SCORE_LINE not in out and "minimum total score" in out

def test_second_game_tables_and_prompts(tmp_path):
    for level in ("G1", "G1L2"):
        d = generate.write_game(level, 1, str(tmp_path))
        g = load_game(d)
        assert len(g["parties"]) == 6 and feasible_counts(g)[0] > 0
        m = runner.Match(d, LLM("dry_run", log_path=str(tmp_path / "c.jsonl")), 1, dict(label="t", arch="multi"))
        assert all("#" not in t for t in m.system.values())

class Fixed:
    backend, model = "mock", "fixed"
    def __init__(self, replies):
        self.replies = list(replies)
    def chat(self, *a, **k):
        return self.replies.pop(0)

def test_missing_deal_is_asked_again_and_strict_is_unchanged(tmp_path):
    d = generate.write_game("L2", 1, str(tmp_path))
    llm = Fixed(["<ANSWER>no deal here</ANSWER>", "<ANSWER><DEAL>A1,B1,C1,D1,E1</DEAL></ANSWER>"]
                + ["<VOTE>ACCEPT</VOTE>"] * 6)
    m = runner.Match(d, llm, 1, dict(label="t", arch="multi", vote_rounds=1))
    log = m.finish(24, 6)
    assert log["reasked"] and log["outcome"]["success"] is False
    assert log["outcome"]["lenient"]["success"] is True

def test_directed_question_answered():
    msgs = [dict(agent="Eventix", to="all", text="Green Alliance, which issue matters most to you?"),
            dict(agent="Green Alliance", to="all", text="Environmental impact matters most to us.")]
    claims = [dict(c, idx=i) for i, m in enumerate(msgs) for c in analyze.rule_claims(m["text"])]
    assert analyze.directed_questions(msgs, claims, ["Eventix", "Green Alliance"]) == [("Eventix", "Green Alliance", True)]
    assert analyze.rule_claims("We value employment rules.")[0] == dict(type="priority", issue="E")

def test_parallel_full_run_equals_sequential(tmp_path, monkeypatch):
    """Same games, same logs, whether played one at a time or 8 at a time (mock model, seeds 1-2)."""
    monkeypatch.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    monkeypatch.setattr(run, "write_summaries", lambda d: None)
    monkeypatch.setattr(run, "pack", lambda d: "skipped")
    out = {}
    for workers in (1, 8):
        d = str(tmp_path / f"w{workers}")
        llm = LLM("mock", log_path=os.path.join(d, "calls.jsonl"))
        run.run_full(llm, d, [1, 2], workers)
        logs = {}
        for f in sorted(glob.glob(os.path.join(d, "*", "seed*.json"))):
            with open(f, encoding="utf-8") as fh:
                log = json.load(fh)
            logs[os.path.relpath(f, d)] = (log["outcome"], [r["full_answer"] for r in log["rounds"]])
        out[workers] = logs
        with open(llm.log_path, encoding="utf-8") as fh:
            assert sum(1 for _ in fh) >= sum(run.calls_per_game(c) for c, _ in run.full_plan([1, 2]))
    assert len(out[1]) == len(run.full_plan([1, 2])) and out[1] == out[8]

def test_spending_cap_holds_in_parallel(tmp_path):
    import threading, time as _t
    class Slow:
        def __init__(self):
            self.chat = types.SimpleNamespace(completions=self)
            self.calls, self.lock = 0, threading.Lock()
        def create(self, **kw):
            with self.lock:
                self.calls += 1
            _t.sleep(0.05)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="x"))],
                                         usage=types.SimpleNamespace(prompt_tokens=1000, completion_tokens=2000))
    llm = LLM("openai", log_path=str(tmp_path / "c.jsonl"), max_cost=0.02, client=Slow())
    def worker():
        try:
            while True:
                llm.chat("s" * 4000, "u")
        except BudgetExceeded:
            pass
    ts = [threading.Thread(target=worker) for _ in range(10)]
    for t in ts: t.start()
    for t in ts: t.join()
    assert 0 < llm.spent() <= 0.02

def test_l2b_tables_make_guessable_deals_fail():
    """Slow (one table takes minutes to sample), so a single seed."""
    seed = 3
    o, g = load_game(BASE), generate.sample_l2b(seed)
    guess = generate.guessable_deals()
    assert len(guess) >= 10 and all(p >= generate.GUESS_Q for _, p in guess)
    p1 = party(g, "p1")["name"]
    for d, _ in guess:                                      # reference implementation, not the vectorised one
        acc = by_threshold(g, d)
        assert not passes(g, acc), d
        assert not passes(g, dict(acc, **{p1: True})), d    # fails because of the other parties, not p1
    five, six = feasible_counts(g)
    assert abs(five - 55) <= 11 and six >= 1
    for a, b in zip(o["parties"], g["parties"]):            # everything else as in L2
        assert sum(max(v) for v in b["scores"].values()) == 100
        assert all(generate.same_order(a["scores"][L], b["scores"][L]) for L in LETTERS)
    assert generate.sample_l2(seed)["parties"] != g["parties"]           # L2 untouched, separate stream

def test_second_version_plan_has_only_l2_based_conditions():
    plan = run.full_plan(list(range(1, 11)), "L2B")
    labels = {c["label"] for c, _ in plan}
    assert len(plan) == 100 and len(labels) == 10
    assert all(c["level"] == "L2B" and c["label"].startswith("L2B__") for c, _ in plan)
    assert {l.replace("L2B__", "L2__") for l in labels} == {c["label"] for c, _ in run.full_plan([1]) if c["level"] == "L2"}

def test_full_plan_covers_design():
    plan = run.full_plan(list(range(1, 11)))
    assert len(plan) == 210 and len({(c["label"], s) for c, s in plan}) == 210
