import sys, time, runpy
sys.argv = ["v8_batched.py", "none"]
ns = runpy.run_path("/tmp/claude-0/s/053510900313/scratchpad/audit/method_verify/v8_batched.py")
eur, seeds, gc, meta, held, batched_score, flat_score = ns["eur"], ns["seeds"], ns["gc"], ns["meta"], ns["held"], ns["batched_score"], ns["flat_score"]
for label, problems, reps in (("8 meta", meta, 9), ("40 held-out", held, 4)):
    for name in ("sgd", "rmsprop", "adam", "adabelief"):
        tr = tb = tf = float("inf")
        for _ in range(reps):
            t = time.perf_counter(); eur.score_rule(seeds[name], gc, problems, 30); tr = min(tr, time.perf_counter() - t)
            t = time.perf_counter(); batched_score(seeds[name], problems, 30); tb = min(tb, time.perf_counter() - t)
            t = time.perf_counter(); flat_score(seeds[name], problems, 30); tf = min(tf, time.perf_counter() - t)
        print("   %-11s %-9s score_rule %6.0f ms | cross-problem batched %6.0f ms (%.2fx) | within-problem flat %6.0f ms (%.2fx)" % (label, name, tr * 1e3, tb * 1e3, tr / tb, tf * 1e3, tr / tf), flush=True)
