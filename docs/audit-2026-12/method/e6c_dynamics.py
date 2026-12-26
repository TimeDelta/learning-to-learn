"""E6c: species count, seed-family composition and stagnation events per generation (from e5_control.py logs)."""
import math
import pickle
import sys
from collections import Counter

from common import *

tag = sys.argv[1]
data = pickle.load(open(os.path.join(SCRATCH, f"control_{tag}.pkl"), "rb"))
for g, entry in enumerate(data["generation_log"]):
    fam = data["families"][g]
    species = entry["species"]
    fit = {k: f for s in species.values() for k, f in zip(s["keys"], s["fitness"])}
    ranked = sorted(fit, key=fit.get, reverse=True)
    counts = Counter(fam.values())
    spec = {sid: (len(s["keys"]), round(max(s["fitness"]), 3), s["last_improved"]) for sid, s in species.items()}
    n_valid = sum(1 for f in fit.values() if f > eur.INVALID_FITNESS)
    if g < 6 or g % 3 == 0 or g == len(data["generation_log"]) - 1:
        print(f"gen {entry['generation']:2d}: valid {n_valid:2d} species {len(species)} {{sid: (size, max fitness, last_improved)}}={spec}")
        print(f"         families {dict(counts.most_common())}; best genome family: {fam[ranked[0]]}")
print("stagnation removals (generation, species id, size, species max-fitness history tail):")
for d in data["stagnant"]:
    print("  ", d["generation"], d["species"], d["size"], [round(x, 3) for x in d["fitness_history"][-6:]])
h = data["history"]
print("best selection value by generation:", [round(x["best_selection_value"], 4) for x in h])
