"""Rebuild the scored data set of scripts/evaluate_latent_guidance.py at the README settings (--rules 300, seed 0),
following main() statement by statement up to the train/test split, WITHOUT training the VAE. Cached as a pickle.
Then: ridge reference and what the Spearman over all held-out rules measures (finding 8)."""
import pickle

from vcommon import *  # noqa: F401,F403
from vcommon import bridge, elg
from scipy.stats import spearmanr

CACHE = os.path.join(HERE, "dataset_rules300_seed0.pkl")
if os.path.exists(CACHE):
    with open(CACHE, "rb") as handle:
        data = pickle.load(handle)
    print("loaded cache")
else:
    start = time.perf_counter()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    config = neat_cfg()
    problems = elg.make_problems(8, random_seed=0)
    tuned_seeds, _ = elg.tune_seed_learning_rates(config.genome_config, problems, 30)
    tuning_seconds = time.perf_counter() - start
    start = time.perf_counter()
    rules, scores = elg.build_scored_rules(config, tuned_seeds, problems, 30, 300, 4)
    scoring_seconds = time.perf_counter() - start
    order = list(range(len(rules)))
    random.shuffle(order)
    python_state_after_split = random.getstate()
    data = dict(rules=rules, scores=scores, order=order, tuned_seeds=tuned_seeds, tuning_seconds=tuning_seconds,
                scoring_seconds=scoring_seconds, python_state_after_split=python_state_after_split)
    with open(CACHE, "wb") as handle:
        pickle.dump(data, handle)
    print(f"built: tuning {tuning_seconds:.0f} s, scoring {scoring_seconds:.0f} s")

rules, scores, order = data["rules"], data["scores"], data["order"]
test_size = max(1, len(order) // 5)
test_indices, train_indices = order[:test_size], order[test_size:]
train_rules = [rules[i] for i in train_indices]
test_rules = [rules[i] for i in test_indices]
train_scores = [scores[i] for i in train_indices]
test_scores = [scores[i] for i in test_indices]
cap = elg.score_rule.__globals__["LOG_RATIO_CAP"]
print(f"rules {len(rules)} valid {sum(s.valid for s in scores)} | train {len(train_rules)} test {len(test_rules)} | LOG_RATIO_CAP {cap:.4f}")

actual_train = [s.training_area_log_ratio for s in train_scores]
actual_test = [s.training_area_log_ratio for s in test_scores]
ridge_all = elg.ridge_reference(train_rules, actual_train, test_rules, actual_test)
print(f"ridge reference exactly as the script computes it: Spearman on test = {ridge_all:.4f}  (README: 0.34)")


def ridge_predictions(train_rules, train_targets, test_rules):
    train_matrix = np.array([elg.hand_counted_features(g) for g in train_rules])
    test_matrix = np.array([elg.hand_counted_features(g) for g in test_rules])
    mean, scale = train_matrix.mean(axis=0), train_matrix.std(axis=0) + 1e-9
    train_matrix, test_matrix = (train_matrix - mean) / scale, (test_matrix - mean) / scale
    train_matrix = np.hstack([train_matrix, np.ones((len(train_matrix), 1))])
    test_matrix = np.hstack([test_matrix, np.ones((len(test_matrix), 1))])
    coefficients = np.linalg.solve(train_matrix.T @ train_matrix + 1.0 * np.eye(train_matrix.shape[1]), train_matrix.T @ np.array(train_targets))
    return test_matrix @ coefficients


predicted = ridge_predictions(train_rules, actual_train, test_rules)
actual = np.array(actual_test)
valid = np.array([s.valid for s in test_scores])
at_cap = np.isclose(actual, cap)
print(f"test rules: valid {int(valid.sum())}, invalid {int((~valid).sum())}, area exactly at the cap {int(at_cap.sum())}, area >= 0 {int((actual >= 0).sum())}")
print(f"  area log ratio of valid test rules: min {actual[valid].min():.3f} median {np.median(actual[valid]):.3f} max {actual[valid].max():.3f}")
if (~valid).any():
    print(f"  area log ratio of invalid test rules: min {actual[~valid].min():.3f} median {np.median(actual[~valid]):.3f} max {actual[~valid].max():.3f}")
print(f"  all train rules: valid {sum(s.valid for s in train_scores)}/{len(train_scores)}, at cap {int(np.isclose(actual_train, cap).sum())}")
print(f"ridge Spearman: all test {spearmanr(predicted, actual).statistic:.3f} (n={len(actual)});"
      f" valid-only {spearmanr(predicted[valid], actual[valid]).statistic:.3f} (n={int(valid.sum())});"
      f" invalid-only {spearmanr(predicted[~valid], actual[~valid]).statistic if (~valid).sum() > 2 else float('nan'):.3f} (n={int((~valid).sum())})")
# what a predictor that only knows valid-versus-invalid would score
print(f"Spearman of the 0/1 indicator 'rule is invalid' with the actual area, all test rules: {spearmanr((~valid).astype(float), actual).statistic:.3f}")
print(f"Spearman of the 0/1 indicator 'area at the cap' with the actual area, all test rules: {spearmanr(at_cap.astype(float), actual).statistic:.3f}")


def auc(score, positive):
    positives, negatives = score[positive], score[~positive]
    if len(positives) == 0 or len(negatives) == 0:
        return float("nan")
    wins = sum(float(p > n) + 0.5 * float(p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


print(f"ridge AUC for invalid-versus-valid on test: {auc(predicted, ~valid):.3f}")
# the head's regression target: canonical_log_distance(exp(area)) with best = 0
transformed = np.sign(np.exp(actual)) * np.log1p(np.abs(np.exp(actual)))
print(f"head target sign*log1p(exp(area)): valid rules in [{transformed[valid].min():.3f}, {transformed[valid].max():.3f}];"
      f" at-cap rules {transformed[at_cap].min() if at_cap.any() else float('nan'):.3f};"
      f" share of the target's variance (test) that is between valid and invalid groups:"
      f" {1 - (transformed[valid].var() * valid.sum() + transformed[~valid].var() * (~valid).sum()) / (transformed.var() * len(transformed)):.3f}")
ranks = np.argsort(np.argsort(actual)).astype(float)
print(f"share of the RANK variance of the actual area that is between valid and invalid groups:"
      f" {1 - (ranks[valid].var() * valid.sum() + ranks[~valid].var() * (~valid).sum()) / (ranks.var() * len(ranks)):.3f}")

# uncertainty: bootstrap of the ridge Spearman on the 60 test rules and the Fisher interval the auditor quotes
rng = np.random.default_rng(0)
boot = []
for _ in range(4000):
    pick = rng.integers(0, len(actual), len(actual))
    if len(set(actual[pick])) > 1:
        boot.append(spearmanr(predicted[pick], actual[pick]).statistic)
print(f"bootstrap 95% interval of the ridge Spearman (resampling the 60 test rules): [{np.percentile(boot, 2.5):.3f}, {np.percentile(boot, 97.5):.3f}]")
z = math.atanh(0.31)
half = 1.96 * 1.03 / math.sqrt(len(actual) - 3)
print(f"Fisher interval for rho=0.31, n={len(actual)}: [{math.tanh(z - half):.3f}, {math.tanh(z + half):.3f}]")
# ridge over repeated random 80/20 splits of the same 300 rules
split_rng = random.Random(1)
values, values_valid = [], []
all_area = [s.training_area_log_ratio for s in scores]
for _ in range(20):
    perm = list(range(len(rules)))
    split_rng.shuffle(perm)
    te, tr = perm[:test_size], perm[test_size:]
    p = ridge_predictions([rules[i] for i in tr], [all_area[i] for i in tr], [rules[i] for i in te])
    a = np.array([all_area[i] for i in te])
    v = np.array([scores[i].valid for i in te])
    values.append(spearmanr(p, a).statistic)
    values_valid.append(spearmanr(p[v], a[v]).statistic)
print(f"ridge Spearman over 20 random 80/20 splits: all rules mean {np.mean(values):.3f} sd {np.std(values):.3f} min {min(values):.3f} max {max(values):.3f};"
      f" valid-only mean {np.mean(values_valid):.3f} sd {np.std(values_valid):.3f}")

# leakage: held-out rules that share their structure (constants ignored) or their whole 1-decimal form with a training rule
train_structures = {elg._structure_only(g) for g in train_rules}
train_forms_1 = {bridge.canonical_form(g, weight_decimals=1) for g in train_rules}
same_structure = sum(elg._structure_only(g) in train_structures for g in test_rules)
same_form_1 = sum(bridge.canonical_form(g, weight_decimals=1) in train_forms_1 for g in test_rules)
print(f"held-out rules whose structure (constants ignored) also occurs among training rules: {same_structure}/{len(test_rules)};"
      f" equal to a training rule at 1 decimal of log10: {same_form_1}/{len(test_rules)}")
print(f"distinct structures among all {len(rules)} rules: {len({elg._structure_only(g) for g in rules})}")
