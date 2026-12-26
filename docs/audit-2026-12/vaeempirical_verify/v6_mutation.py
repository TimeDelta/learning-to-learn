"""Finding 7: what the mutation arm of the proposal comparison consists of, and how novelty is counted.

Part 1: one-mutation children of the ten default seeds (own RNG seed).
Part 2 (needs the cache written by v7_dataset.py): one-mutation children of the script's actual parents, the 20 valid
training rules with the lowest training-loss area at the README settings (--rules 300, seed 0).
"""
import pickle
import sys

from vcommon import *  # noqa: F401,F403
from vcommon import bridge, elg

structure_signature = elg.structure_signature
which = sys.argv[1] if len(sys.argv) > 1 else "1"


def classify(parent, child):
    if bridge.canonical_form(child) == bridge.canonical_form(parent):
        return "identical"
    if elg._structure_only(child) == elg._structure_only(parent):
        return "constant changed"
    return "structure changed"


if which == "1":
    cfg, seeds, names, genomes, graphs, fitness = seed_data()
    random.seed(11)
    np.random.seed(11)
    torch.manual_seed(11)
    children, classes = [], Counter()
    key_based, key_free = set(), set()
    key_based_differs = 0
    for name, parent in seeds.items():
        for _ in range(40):
            child = copy.deepcopy(parent)
            child.key = 900_000 + len(children)
            child.mutate(cfg.genome_config)
            kind = classify(parent, child)
            classes[kind] += 1
            if kind == "structure changed":
                key_free.add(elg._structure_only(child))
            if structure_signature(child) != structure_signature(parent):
                key_based_differs += 1
                key_based.add(structure_signature(child))
            children.append((name, kind, child))
    total = len(children)
    print(f"part 1: {total} one-mutation children of the ten default seeds: " + ", ".join(f"{k} {v} ({100 * v / total:.0f}%)" for k, v in classes.items()))
    print(f"  children whose key-based structure_signature differs from the parent's: {key_based_differs}; distinct key-based signatures {len(key_based)};"
          f" distinct key-independent structures among structure-changed children {len(key_free)}")
    momentum = seeds["momentum"]
    graph = bridge.genome_to_graph_data(momentum)
    back, report = bridge.graph_to_genome(graph.node_types, graph.edge_index, graph.node_attributes, cfg.genome_config, genome_key=1, first_hidden_key=1_000_000)
    print(f"  momentum seed through the bridge with first_hidden_key=1_000_000: repairs {dict(report.repairs)}; canonical form equal {bridge.canonical_form(back) == bridge.canonical_form(momentum)};"
          f" structure_signature equal {structure_signature(back) == structure_signature(momentum)}; hidden keys {sorted(k for k in back.nodes if k > 3)} vs {sorted(k for k in momentum.nodes if k > 3)}")
    problems = elg.make_problems(8, random_seed=0)
    sampler = random.Random(5)
    sample = sampler.sample(children, 80)
    start = time.perf_counter()
    valid_by, count_by = Counter(), Counter()
    for name, kind, child in sample:
        score = elg.score_rule(child, cfg.genome_config, problems, 30)
        count_by[kind] += 1
        valid_by[kind] += int(score.valid)
    print(f"  validity of 80 sampled children ({time.perf_counter() - start:.0f} s): " + "; ".join(f"{k}: {valid_by[k]}/{count_by[k]}" for k in count_by)
          + f" | all: {sum(valid_by.values())}/80")
else:
    with open(os.path.join(HERE, "dataset_rules300_seed0.pkl"), "rb") as handle:
        data = pickle.load(handle)
    rules, scores, order = data["rules"], data["scores"], data["order"]
    cfg = neat_cfg()
    build_seed_genomes(cfg.genome_config)  # points the node indexer past the seed keys, as tune_seed_learning_rates does
    highest_key = max(max(g.nodes) for g in rules)
    import itertools
    cfg.genome_config.node_indexer = itertools.count(highest_key + 1)
    test_size = max(1, len(order) // 5)
    train_indices = order[test_size:]
    train_rules = [rules[i] for i in train_indices]
    train_scores = [scores[i] for i in train_indices]
    valid_train = [i for i, s in enumerate(train_scores) if s.valid]
    valid_train.sort(key=lambda i: train_scores[i].training_area_log_ratio)
    parent_indices = valid_train[:20]
    reference_area = train_scores[parent_indices[0]].training_area_log_ratio
    known_signatures = {structure_signature(g) for g in rules}
    known_structures = {elg._structure_only(g) for g in rules}
    problems = elg.make_problems(8, random_seed=0)
    print(f"part 2: parents = 20 best valid training rules (areas {train_scores[parent_indices[0]].training_area_log_ratio:.3f} .. {train_scores[parent_indices[-1]].training_area_log_ratio:.3f}); 5 children each")
    for rng_seed in (21, 22):
        random.seed(rng_seed)
        children = []
        for parent_index in parent_indices:
            for _ in range(5):
                child = copy.deepcopy(train_rules[parent_index])
                child.key = 900_000 + len(children)
                child.mutate(cfg.genome_config)
                children.append((parent_index, child))
        classes = Counter(classify(train_rules[p], c) for p, c in children)
        line = f"  rng {rng_seed}: classes {dict(classes)}"
        if rng_seed == 21:
            start = time.perf_counter()
            valid_by, count_by = Counter(), Counter()
            new_key_based, new_key_free, better = set(), set(), 0
            better_and_different = 0
            for parent_index, child in children:
                kind = classify(train_rules[parent_index], child)
                score = elg.score_rule(child, cfg.genome_config, problems, 30)
                count_by[kind] += 1
                valid_by[kind] += int(score.valid)
                if not score.valid:
                    continue
                if structure_signature(child) not in known_signatures:
                    new_key_based.add(structure_signature(child))
                if elg._structure_only(child) not in known_structures:
                    new_key_free.add(elg._structure_only(child))
                better += int(score.training_area_log_ratio < reference_area)
            line += (f" | valid {sum(valid_by.values())}/100 by class: " + "; ".join(f"{k}: {valid_by[k]}/{count_by[k]}" for k in count_by)
                     + f" | 'new valid structures' key-based (script) {len(new_key_based)}, key-independent {len(new_key_free)} | better than best training rule {better}"
                     + f" ({time.perf_counter() - start:.0f} s)")
        print(line)
