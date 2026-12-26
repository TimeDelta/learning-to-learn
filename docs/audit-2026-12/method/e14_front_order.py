"""E14: property check of assign_pareto_fitness on random objective vectors (200 populations of 60)."""
import copy

from common import *
from pareto import nondominated_sort
from update_rule_graph import build_seed_genomes, rule_complexity

config = make_config()
seeds = list(build_seed_genomes(config.genome_config).values())
rng = np.random.default_rng(0)
violations = within_violations = 0
for trial in range(200):
    genomes, scores = [], {}
    for key in range(60):
        g = copy.deepcopy(seeds[int(rng.integers(0, 10))])
        g.key = key
        final = float(rng.normal(-0.2, 0.2))
        area = float(np.round(rng.normal(-0.2, 0.1), 2))  # rounded, so that ties occur
        genomes.append(g)
        scores[key] = eur.RuleScore(final < 0, final, area, [], [])
    eur.assign_pareto_fitness(genomes, scores, "training_area")
    valid = {g.key: {eur.FinalValidationLoss: scores[g.key].final_validation_log_ratio,
                     eur.TrainingLossArea: scores[g.key].training_area_log_ratio,
                     eur.RuleComplexity: float(rule_complexity(g))} for g in genomes if scores[g.key].valid}
    fitness = {g.key: g.fitness for g in genomes}
    assert all(fitness[g.key] == eur.INVALID_FITNESS for g in genomes if not scores[g.key].valid)
    fronts = nondominated_sort(valid)
    for a, b in zip(fronts, fronts[1:]):
        violations += min(fitness[k] for k in a) <= max(fitness[k] for k in b)
    for front in fronts:
        ordered = sorted(front, key=lambda k: -fitness[k])
        areas = [scores[k].training_area_log_ratio for k in ordered]
        within_violations += any(x > y for x, y in zip(areas, areas[1:]))
print("populations 200; front-order violations:", violations, "; within-front order by training area violated:", within_violations)
