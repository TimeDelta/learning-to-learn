"""E6: what does neat.DefaultReproduction do with the fitness that assign_pareto_fitness writes?
Reads the generation log of e5_control.py and recomputes, per generation, the species adjusted fitness and
spawn amounts exactly as neat/reproduction.py does, (a) with INVALID_FITNESS = -1e6 as in the repository and
(b) with invalid genomes placed one front below the worst valid front."""
import pickle
import sys

from common import *
from neat.math_util import mean
from neat.reproduction import DefaultReproduction

tag = sys.argv[1]
data = pickle.load(open(os.path.join(SCRATCH, f"control_{tag}.pkl"), "rb"))
pop_size = 60
min_species_size = 2  # max(min_species_size=2, elitism=2)


def adjusted(species_fitness):
    all_f = [f for fs in species_fitness.values() for f in fs]
    lo, hi = min(all_f), max(all_f)
    rng = max(1.0, hi - lo)
    return {sid: (mean(fs) - lo) / rng for sid, fs in species_fitness.items()}


def spearman(a, b):
    from scipy.stats import spearmanr
    if len(a) < 3:
        return float("nan")
    return float(spearmanr(a, b).statistic)


for entry in data["generation_log"]:
    species = entry["species"]
    repo_fit = {sid: s["fitness"] for sid, s in species.items()}
    all_valid = [f for fs in repo_fit.values() for f in fs if f > eur.INVALID_FITNESS]
    worst_valid = min(all_valid)
    bounded_invalid = float(int(worst_valid) - 2)  # one front below the worst valid front
    alt_fit = {sid: [f if f > eur.INVALID_FITNESS else bounded_invalid for f in fs] for sid, fs in repo_fit.items()}
    adj_repo, adj_alt = adjusted(repo_fit), adjusted(alt_fit)
    sids = sorted(species)
    sizes = [len(repo_fit[s]) for s in sids]
    spawn_repo = DefaultReproduction.compute_spawn([adj_repo[s] for s in sids], sizes, pop_size, min_species_size)
    spawn_alt = DefaultReproduction.compute_spawn([adj_alt[s] for s in sids], sizes, pop_size, min_species_size)
    invalid_frac = [sum(1 for f in repo_fit[s] if f <= eur.INVALID_FITNESS) / len(repo_fit[s]) for s in sids]
    mean_valid_rank = [mean([f for f in repo_fit[s] if f > eur.INVALID_FITNESS]) if any(f > eur.INVALID_FITNESS for f in repo_fit[s]) else float("nan") for s in sids]
    best = [max(repo_fit[s]) for s in sids]
    n_invalid = sum(1 for fs in repo_fit.values() for f in fs if f <= eur.INVALID_FITNESS)
    print(f"generation {entry['generation']}: {len(sids)} species, {n_invalid} invalid of {sum(sizes)}; fitness range used by neat = "
          f"{max(1.0, max(max(fs) for fs in repo_fit.values()) - min(min(fs) for fs in repo_fit.values())):.3g}")
    print("   sid size invalid%  best_fit  mean_valid_fit  adj(repo)  1-invalid%  spawn(repo) | adj(bounded) spawn(bounded)")
    for i, s in enumerate(sids):
        print(f"   {s:3d} {sizes[i]:4d} {invalid_frac[i]*100:6.0f}  {best[i]:+8.3f}  {mean_valid_rank[i]:+13.3f}  {adj_repo[s]:9.6f}  {1-invalid_frac[i]:9.6f}  {spawn_repo[i]:6d}"
              f"      | {adj_alt[s]:9.3f} {spawn_alt[i]:6d}")
    max_dev = max(abs(adj_repo[s] - (1 - invalid_frac[i])) for i, s in enumerate(sids))
    print(f"   max |adjusted fitness - (1 - invalid fraction)| over species: {max_dev:.2e};"
          f" Spearman(adjusted fitness, species best fitness) = {spearman([adj_repo[s] for s in sids], best):+.2f};"
          f" with bounded invalid fitness = {spearman([adj_alt[s] for s in sids], best):+.2f}")
print("species removed as stagnant:", [(d["generation"], d["species"], d["size"]) for d in data["stagnant"]])
