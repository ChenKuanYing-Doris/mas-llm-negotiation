#!/usr/bin/env python3
"""Entry point.

  python run.py tables  --seeds 1-10              # build and verify score tables (free)
  python run.py check                             # rule-based design check (free)
  python run.py dry_run --tier 1                  # prompts and call counts (free)
  python run.py smoke   --tier 1 --backend openai # ONE game, prints real token usage
  python run.py batch   --tier 1 --backend openai --max_cost 2 --yes
  python run.py rescore --backend ollama      (re-read saved logs, no model calls)
  python run.py summarize --run logs_ours/openai
"""
import argparse, glob, json, os, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from ours import generate, runner, analyze
from ours.llm import LLM, BudgetExceeded

P1 = "Eventix"

def conditions(tier, l2="L2"):
    """l2: which preference level the L2-based conditions use ("L2", or "L2B" for the second version)."""
    c = _conditions(tier)
    if l2 != "L2":
        for x in c:
            if x["level"] == "L2":
                x["level"], x["label"] = l2, l2 + x["label"][2:]
    return c

def _conditions(tier):
    c = []
    if tier == 1:
        for level in ("L0", "L2"):
            for arch in ("multi", "single1", "single6"):
                c.append(dict(label=f"{level}__{arch}", level=level, arch=arch))
    elif tier == 2:
        c.append(dict(label="L2__single6", level="L2", arch="single6"))
        for s in "ABCD":
            c.append(dict(label=f"L2__vote_{s}", level="L2", arch="multi", strategy=s, vote_rounds=1))
        c.append(dict(label="L2__vote_C_greedyP1", level="L2", arch="multi", strategy="C", vote_rounds=1, greedy=[P1]))
    elif tier == 4:                       # wording / score controls and the second game
        for level in ("L1", "L0T", "G1", "G1L2"):
            for arch in ("multi", "single6"):
                c.append(dict(label=f"{level}__{arch}", level=level, arch=arch))
    else:
        c.append(dict(label="L2__vote_C_private", level="L2", arch="multi", strategy="C", vote_rounds=1, private=True))
        c.append(dict(label="L2__vote_mixedCA", level="L2", arch="multi", strategy="C", vote_rounds=1,
                      strategy_by_party={"Green Alliance": "A", "neighbouring cities": "A", "governor": "A"}))
    return c

def seeds(text):
    a, _, b = text.partition("-")
    return list(range(int(a), int(b or a) + 1))

def calls_per_game(c):
    if c["arch"] == "single1":
        return 1
    if c["arch"] == "single6":
        return 6
    return 1 + 24 + 1 + (6 if c.get("vote_rounds") else 0)

def full_plan(seed_list, l2="L2"):
    """The whole design. Required tiers for every seed first, then tier 3, controls and the second game.
    Seed by seed, so that stopping early still leaves every condition with the same number of games.
    With l2 other than "L2", only the L2-based conditions, rebuilt on that level (second version)."""
    plan = []
    for tiers in ((1, 2), (3, 4)):
        for s in seed_list:
            done = set()
            for t in tiers:
                for c in conditions(t, l2):
                    if l2 != "L2" and c["level"] != l2:
                        continue
                    if c["label"] not in done:
                        done.add(c["label"])
                        plan.append((c, s))
    return plan

def log_path(run_dir, label, seed):
    return os.path.join(run_dir, label, f"seed{seed}.json")

def import_done(run_dir, sources, model):
    """Reuse finished games that were played with the same prompts. Games without a readable final deal are replayed."""
    n = 0
    for source, tiers in sources:
        for c in [c for t in tiers for c in conditions(t)]:
            for f in glob.glob(os.path.join(source, c["label"], "seed*.json")):
                target = os.path.join(run_dir, c["label"], os.path.basename(f))
                with open(f, encoding="utf-8") as fh:
                    log = json.load(fh)
                if os.path.exists(target) or log["backend"] != "ollama" or log["model"] != model:
                    continue
                generate.write_game(c["level"], log["seed"], "games_ours")
                if runner.rescore(log) is None \
                        or not (log["outcome"].get("lenient") or runner.rescore(log))["deal"]:
                    continue
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with open(target, "w", encoding="utf-8") as fh:
                    json.dump(log, fh, ensure_ascii=False, indent=1)
                n += 1
    return n

def pack(run_dir, out=None):
    # one zip per run folder, so packing a later run never overwrites an earlier one
    out = out or f"results_{os.path.basename(os.path.normpath(run_dir))}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(run_dir):
            for f in files:
                if not f.endswith(".tmp"):
                    z.write(os.path.join(root, f))
        for root, _, files in os.walk("games_ours"):
            for f in files:
                if f == "meta.json":
                    z.write(os.path.join(root, f))
    return out

def write_summaries(run_dir):
    for tagger in ("rules", "llm_judge"):
        with open(os.path.join(run_dir, f"summary_{tagger}.json"), "w", encoding="utf-8") as f:
            json.dump(analyze.summarize(run_dir, tagger=tagger), f, indent=1, ensure_ascii=False)

def run_parallel(jobs, workers, on_done, on_error):
    """Runs job() callables in `workers` threads. Stops everything on BudgetExceeded.
    on_error returns True to stop early. Games are independent: each writes only its own log file."""
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(job): key for key, job in jobs}
        try:
            for fut in as_completed(futures):
                try:
                    result = fut.result()
                except BudgetExceeded:
                    raise
                except Exception as e:
                    if on_error(futures[fut], e):
                        raise SystemExit("Stopped after repeated failures. Fix the cause and run the same command again.")
                    continue
                on_done(futures[fut], result)
        except BaseException:
            for f in futures:        # games not started yet are dropped; running ones finish and are saved
                f.cancel()
            raise

def run_full(llm, run_dir, seed_list, workers=1, l2="L2", only=None):
    plan = full_plan(seed_list, l2)
    if only:                        # e.g. extra seeds for a few conditions only
        plan = [(c, s) for c, s in plan if c["label"] in only]
    todo = [(c, s) for c, s in plan if not os.path.exists(log_path(run_dir, c["label"], s))]
    total_left = sum(calls_per_game(c) for c, _ in todo)
    print(f"{len(plan)} games in the design, {len(plan) - len(todo)} already done, "
          f"{total_left} model calls left, {workers} in parallel", flush=True)
    # Conditions with the same level and seed share one game directory. Write every directory here, once,
    # so that parallel games never rewrite a file another game is reading.
    dirs = {}
    for c, s in todo:
        if (c["level"], s) not in dirs:
            dirs[(c["level"], s)] = generate.write_game(c["level"], s, "games_ours")
    t0, st = time.time(), dict(n=0, calls=0, streak=0)

    def done(key, log):
        c, s = key
        st["n"] += 1
        st["calls"] += calls_per_game(c)
        st["streak"] = 0
        rate = (time.time() - t0) / st["calls"]
        print(f"[{st['n']}/{len(todo)}] {c['label']:24s} seed {s:2d}  success={log['outcome']['success']} "
              f"lenient={log['outcome']['lenient']['success'] if 'lenient' in log['outcome'] else None}  "
              f"about {rate * (total_left - st['calls']) / 3600:.1f} h left", flush=True)

    def error(key, e):              # e.g. the model server crashed: note it and go on
        st["streak"] += 1
        print(f"FAILED {key[0]['label']} seed {key[1]}: {type(e).__name__}: {e}", flush=True)
        if llm.backend == "ollama":
            time.sleep(30)
        return st["streak"] >= max(5, 2 * workers)

    run_parallel([((c, s), (lambda c=c, s=s: runner.play(dirs[(c["level"], s)], llm, s, c, run_dir))) for c, s in todo],
                 workers, done, error)

    print("labelling messages with the model (judge)...", flush=True)
    def judge(f):
        with open(f, encoding="utf-8") as fh:
            claims = analyze.judge_claims(llm, json.load(fh))
        out = f.replace(".json", ".claims")
        with open(out + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(claims, fh)
        os.replace(out + ".tmp", out)
    files = [f for f in sorted(glob.glob(os.path.join(run_dir, "*__*", "seed*.json")))
             if not os.path.exists(f.replace(".json", ".claims")) and "__single" not in f]
    run_parallel([(f, (lambda f=f: judge(f))) for f in files], workers, lambda k, r: None,
                 lambda f, e: print(f"judge skipped {f}: {type(e).__name__}", flush=True) or False)
    write_summaries(run_dir)
    missing = [(c["label"], s) for c, s in plan if not os.path.exists(log_path(run_dir, c["label"], s))]
    print(f"\nfinished: {len(plan) - len(missing)}/{len(plan)} games. Results packed in {pack(run_dir)}")
    if missing:
        print(f"{len(missing)} games are still missing; run the same command again to fill them.")

def main():
    if hasattr(sys.stdout, "reconfigure"):     # Windows consoles default to cp950; never crash on printing
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tables", "check", "dry_run", "smoke", "batch", "full", "status", "pack", "judge", "summarize", "rescore"])
    ap.add_argument("--tier", type=int, default=1, choices=[1, 2, 3, 4])
    ap.add_argument("--workers", type=int, default=1, help="`full` only: games played in parallel")
    ap.add_argument("--l2", default="L2", choices=["L2", "L2B"],
                    help="full/status/pack: L2B = second version, only the L2-based conditions on L2B tables")
    ap.add_argument("--only", help="condition label")
    ap.add_argument("--seeds", default="1-10")
    ap.add_argument("--backend", default="mock", choices=["mock", "openai", "ollama"])
    ap.add_argument("--model", default="gpt-4o-mini-2024-07-18")
    ap.add_argument("--base_url")
    ap.add_argument("--max_cost", type=float, default=1.0, help="hard cap in USD for this run folder")
    ap.add_argument("--vote_rounds", type=int, help="override number of voting rounds in tier 2/3")
    ap.add_argument("--run", default=None)
    ap.add_argument("--yes", action="store_true", help="confirm a paid batch after reviewing the smoke test")
    a = ap.parse_args()

    if a.cmd == "tables":
        for s in seeds(a.seeds):
            d = generate.write_game("L2", s, "games_ours")
            print(d, open(os.path.join(d, "meta.json"), encoding="utf-8").read().replace("\n", ""))
        for level in ("L0", "L1", "L0T"):
            d = generate.write_game(level, 0, "games_ours")
            print(d, open(os.path.join(d, "meta.json"), encoding="utf-8").read().replace("\n", ""))
        return
    if a.cmd == "check":
        from ours.design_check import report
        print(json.dumps(report(), indent=1))
        return

    backend = "dry_run" if a.cmd == "dry_run" else a.backend
    run_dir = a.run or os.path.join("logs_ours", backend)
    if a.cmd == "full":
        # openai: same folder as smoke/batch, so the smoke game is reused and the cap counts everything spent
        run_dir = a.run or os.path.join("logs_ours", {"ollama": "full", "openai": "openai"}.get(a.backend, f"full_{a.backend}"))
    if a.cmd in ("status", "pack"):
        run_dir = a.run or os.path.join("logs_ours", "full")
        plan = full_plan(seeds(a.seeds), a.l2)
        have = [(c, s) for c, s in plan if os.path.exists(log_path(run_dir, c["label"], s))]
        print(f"{len(have)}/{len(plan)} games done")
        for label in dict.fromkeys(c["label"] for c, _ in plan):
            print(f"  {label:24s} {sum(c['label'] == label for c, _ in have)}/{len(seeds(a.seeds))}")
        if a.cmd == "pack":
            write_summaries(run_dir)
            print("packed", pack(run_dir))
        return
    if a.cmd == "summarize":
        print(json.dumps(analyze.summarize(run_dir), indent=1, ensure_ascii=False))
        return
    if a.cmd == "rescore":
        import glob
        files = sorted(glob.glob(os.path.join(run_dir, "*", "seed*.json")))
        if not files:
            sys.exit(f"no saved games in {run_dir}")
        for f in files:
            with open(f, encoding="utf-8") as fh:
                log = json.load(fh)
            strict, lenient = log["outcome"], runner.rescore(log)
            label = f"{log['cfg']['label']:24s} seed {log['seed']:2d}  strict: success={strict['success']}  lenient: "
            if lenient is None:
                print(label + "cannot rescore (no vote was held); rerun this game")
                continue
            print(label + f"success={lenient['success']} deal={','.join(lenient['deal'] or []) or None}")
            log["outcome"]["lenient"] = {k: v for k, v in lenient.items() if k != "lenient"}
            with open(f, "w", encoding="utf-8") as fh:
                json.dump(log, fh, ensure_ascii=False, indent=1)
        return
    llm = LLM(backend, a.model, os.path.join(run_dir, "calls.jsonl"), a.max_cost, a.base_url)

    if a.cmd == "full":
        if backend == "openai" and not (a.yes and os.path.exists(os.path.join(run_dir, "smoke_done"))):
            sys.exit(f"Paid run: run `smoke --run {run_dir}` first, check the token usage, then repeat with --yes.")
        if backend == "ollama":
            n = import_done(run_dir, [("logs_ours/ollama", (1,)), ("logs_ours/v2", (1, 2))], a.model)
            print(f"reused {n} finished games")
        try:
            run_full(llm, run_dir, seeds(a.seeds), max(1, a.workers), a.l2,
                     a.only.split(",") if a.only else None)
        except BudgetExceeded as e:
            sys.exit(f"STOPPED by spending cap: {e}. Finished games are saved; raise --max_cost and run the same command again.")
        except KeyboardInterrupt:
            print("\nstopped. Run the same command again to continue.")
        return

    if a.cmd == "judge":
        import glob
        for f in sorted(glob.glob(os.path.join(run_dir, "*", "seed*.json"))):
            out = f.replace(".json", ".claims")
            if not os.path.exists(out):
                try:
                    claims = analyze.judge_claims(llm, analyze.load_json(f))
                except BudgetExceeded as e:
                    sys.exit(f"STOPPED by spending cap: {e}")
                except ValueError:
                    print("judge returned invalid JSON, skipped:", f)
                    continue
                with open(out, "w", encoding="utf-8") as fh:
                    json.dump(claims, fh)
                print("labelled", f)
        return

    conds = [c for c in conditions(a.tier) if not a.only or c["label"] == a.only]
    if a.vote_rounds:
        for c in conds:
            if c.get("vote_rounds"):
                c["vote_rounds"] = a.vote_rounds
    seed_list = seeds(a.seeds)
    if a.cmd in ("dry_run", "smoke"):
        seed_list = seed_list[:1]
    if a.cmd == "smoke":
        conds = [next((c for c in conds if c["arch"] == "multi"), conds[0])]
    if a.cmd == "batch" and backend == "openai" and not (a.yes and os.path.exists(os.path.join(run_dir, "smoke_done"))):
        sys.exit("Run `smoke` first, check the printed token usage, then repeat with --yes.")

    before = llm.spent()
    n0 = sum(1 for _ in open(llm.log_path, encoding="utf-8")) if os.path.exists(llm.log_path) else 0
    try:
        for c in conds:
            for s in seed_list:
                gd = generate.write_game(c["level"], s, "games_ours")
                log = runner.play(gd, llm, s, c, run_dir)
                print(f"{c['label']:24s} seed {s:2d}  calls<={calls_per_game(c)}  " +
                      ("(no model called)" if backend == "dry_run" else f"success={log['outcome']['success']}  lenient={log['outcome'].get('lenient', {}).get('success')}"))
    except BudgetExceeded as e:
        sys.exit(f"STOPPED by spending cap: {e}")
    calls = [json.loads(l) for l in open(llm.log_path, encoding="utf-8")][n0:]
    tin, tout = sum(x["input_tokens"] for x in calls), sum(x["output_tokens"] for x in calls)
    print(f"\ncalls={len(calls)} input_tokens={tin} output_tokens={tout} "
          f"{'(estimated, chars/4) ' if backend in ('mock', 'dry_run') else ''}cost_usd={llm.spent() - before:.4f}")
    if a.cmd == "smoke" and backend != "mock":
        open(os.path.join(run_dir, "smoke_done"), "w").write("ok")
    if a.cmd == "dry_run":
        total = sum(calls_per_game(c) for c in conditions(a.tier)) * len(seeds(a.seeds))
        print(f"full tier {a.tier} with seeds {a.seeds}: about {total} model calls (without judge calls)")

if __name__ == "__main__":
    main()
