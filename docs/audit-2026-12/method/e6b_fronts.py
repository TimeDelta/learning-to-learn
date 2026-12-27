"""E6b: front sizes and the parent pool per generation, from the generation log of e5_control.py.
neat.DefaultReproduction takes the top ceil(0.3 * 60) = 18 genomes of the single species as parents."""
import math
import pickle
import sys
from collections import Counter

from common import *

tag = sys.argv[1]
data = pickle.load(open(os.path.join(SCRATCH, f"control_{tag}.pkl"), "rb"))
for entry in data["generation_log"]:
    fits = sorted((f for s in entry["species"].values() for f in s["fitness"]), reverse=True)
    valid = [f for f in fits if f > eur.INVALID_FITNESS]
    fronts = Counter(int(math.ceil(-f)) if f <= 0 else 0 for f in valid)
    cutoff = max(2, int(math.ceil(0.3 * len(fits))))
    parents = fits[:cutoff]
    parent_fronts = Counter((int(math.ceil(-f)) if f <= 0 else 0) if f > eur.INVALID_FITNESS else "invalid" for f in parents)
    print(f"generation {entry['generation']}: species {len(entry['species'])}, valid {len(valid)}, front sizes {dict(sorted(fronts.items()))},"
          f" parent pool ({cutoff}) by front {dict(parent_fronts)}")
