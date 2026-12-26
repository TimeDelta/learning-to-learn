import sqlite3, sys
con = sqlite3.connect(sys.argv[1])
cur = con.cursor()
rows = cur.execute("select key, count(*), min(step), max(step) from metrics group by key order by key").fetchall()
print("distinct metric keys:", len(rows))
for key, n, lo, hi in rows:
    print(f"   {key:55s} points={n:3d} steps {lo}..{hi}")
print("params:", [r[0] for r in cur.execute("select key from params order by key").fetchall()])
wanted = ["population_best_fitness", "population_mean_fitness", "species_count", "population_size", "mean_genetic_distance"]
have = {r[0] for r in rows}
print("metrics written only by MLflowLoggingReporter.post_evaluate that are present:", [w for w in wanted if w in have])
