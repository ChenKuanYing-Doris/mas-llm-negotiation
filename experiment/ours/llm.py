"""LLM backends with per-call token log and a hard spending cap."""
import json, os, random, re, threading, time

# USD per 1M tokens (input, output). Check the provider's price page before a paid run.
PRICES = {"gpt-4o-mini": (0.15, 0.60), "gpt-4o-mini-2024-07-18": (0.15, 0.60)}

class BudgetExceeded(RuntimeError):
    pass

def load_env(path=".env"):
    if os.path.exists(path):
        for line in open(path, encoding="utf-8-sig"):    # -sig: Notepad on Windows may add a BOM
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k, v.strip().strip('"'))

def rough_tokens(text):
    return max(1, len(text) // 4)

class LLM:
    def __init__(self, backend="dry_run", model="gpt-4o-mini-2024-07-18", log_path="logs_ours/calls.jsonl",
                 max_cost=1.0, base_url=None, client=None):
        self.backend, self.model, self.log_path, self.max_cost = backend, model, log_path, max_cost
        self.client = client
        # Several games may run in parallel threads: the lock keeps the cap check and the log consistent,
        # and _reserved holds the worst-case cost of calls in flight, so the cap holds under parallelism too.
        self._lock, self._reserved = threading.Lock(), 0.0
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        if backend in ("openai", "ollama") and client is None:
            from openai import OpenAI
            load_env()
            # max_retries: the client waits and retries on rate limits (429) and server errors
            if backend == "ollama":
                self.client = OpenAI(base_url=base_url or "http://localhost:11434/v1", api_key="ollama", max_retries=8)
            else:
                if not os.getenv("OPENAI_API_KEY"):
                    raise SystemExit("OPENAI_API_KEY is not set (environment or .env)")
                self.client = OpenAI(base_url=base_url, max_retries=8)
        if backend == "openai" and model not in PRICES:
            raise SystemExit(f"No price for {model}: add it to PRICES so the spending cap works")

    def spent(self):
        if not os.path.exists(self.log_path):
            return 0.0
        with open(self.log_path, encoding="utf-8") as f:
            return sum(json.loads(l)["cost_usd"] for l in f if l.strip())

    def cost(self, tin, tout):
        if self.backend != "openai":
            return 0.0
        pin, pout = PRICES[self.model]
        return (tin * pin + tout * pout) / 1e6

    def chat(self, system, user, seed=0, tag=""):
        reserve = 0.0
        if self.backend == "openai":
            # worst case for this call, so the cap is never crossed (calls in flight are counted too)
            reserve = self.cost(2 * rough_tokens(system + user), 2000)
            with self._lock:
                spent = self.spent()
                if spent + self._reserved + reserve > self.max_cost:
                    raise BudgetExceeded(f"spent {spent:.4f} USD, cap {self.max_cost} USD")
                self._reserved += reserve
        t0 = time.time()
        try:
            if self.backend in ("openai", "ollama"):
                r = self.client.chat.completions.create(
                    model=self.model, temperature=0, seed=seed, max_tokens=2000,
                    messages=[{"role": "user", "content": system}, {"role": "user", "content": user}])
                text = r.choices[0].message.content or ""
                tin, tout = r.usage.prompt_tokens, r.usage.completion_tokens
            else:
                text = "" if self.backend == "dry_run" else mock_reply(user, seed, tag)
                tin, tout = rough_tokens(system + user), rough_tokens(text) if text else 0
        except BaseException:
            with self._lock:
                self._reserved -= reserve
            raise
        with self._lock:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(t=time.time(), tag=tag, backend=self.backend, model=self.model,
                                        input_tokens=tin, output_tokens=tout, estimated=self.backend in ("mock", "dry_run"),
                                        cost_usd=self.cost(tin, tout), sec=round(time.time() - t0, 3))) + "\n")
            self._reserved -= reserve
        return text

def mock_reply(user, seed, tag):
    """Scripted stand-in used ONLY to test the pipeline. Its outputs are not results."""
    rng = random.Random(f"{seed}|{tag}")
    if "<VOTE>" in user:
        return f"<SCRATCHPAD>mock</SCRATCHPAD><VOTE>{rng.choice(['ACCEPT', 'ACCEPT', 'REJECT'])}</VOTE>"
    if tag.startswith("judge"):
        return "[]"
    deal = ",".join(f"{L}{rng.randint(1, n)}" for L, n in zip("ABCDE", (3, 3, 3, 5, 3)))
    extra = rng.choice(["", " Issue A matters most to us.", " Which issue matters most to you?",
                        " We cannot accept B1.", " We need at least 60 points."])
    return (f"<SCRATCHPAD>mock reasoning (60)</SCRATCHPAD><ANSWER>We propose <DEAL>{deal}</DEAL>.{extra}</ANSWER>"
            "<PLAN>mock plan</PLAN>")
