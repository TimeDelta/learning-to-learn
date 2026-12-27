# More distinct training graphs for the graph VAE (written 27 December 2026, before any run)

This plan fixes the arms, runs, endpoints, tests and decisions of a study of the graph VAE of
`scripts/evaluate_latent_guidance.py` before its first run.
The runs use the commit that adds this plan (the run commit).
The checks of the section "Checks before the first run" are made at the run commit and entered in the table of that
section, in a commit that changes only this file, before the first study run.

## Question

In the 32 runs of the two encoder comparisons (commits `98ed5a2` and `6d00399`; README, section "Graph VAE on
update-rule graphs"), each of the 89 times that a held-out rule had every structure decision right under teacher
forcing, the rule had the graph of a tuned seed or of a training rule.
Held-out rules with any other graph were right in 0 of 288 rule-runs at `98ed5a2` and in 0 of 320 at `6d00399` (a
rule-run is one rule in one run).
Here and below the graph of a rule is the node types and edges that `genome_to_graph_data` gives the VAE, without
attributes.

On a rule set that no earlier comparison used (`--random-seed 3`), with 24 held-out rules whose graphs occur nowhere
in training: do 192 unscored training rules with new graphs lower the number of structure decisions that the decoder
gets wrong on the held-out rules under teacher forcing, against 192 unscored copies of the scored training rules at
the same number of optimizer steps and against training on the scored rules alone?

## What differs from the encoder comparisons

- The rule set. `--random-seed 3` sets the problems, the tuned seeds, the 120 rules and the split.
  The 120 rules have 64 distinct graphs.
  50 rules have a graph and a structure form (`update_rule_vae_bridge.structure_form`) that no other of the 120 rules
  has, and none of them is a tuned seed.
  The other 70 rules form 14 groups that share a graph: 5 pairs of mutants and 9 groups of 3 to 13 rules that hold the
  10 tuned seeds.
- The split. `--split-by-graph` shuffles the rules whose graph and structure form occur once among the rules (the
  default split shuffles all rules) and holds out the first `len(rules) // 5` of them (24 of the 50).
  It stops with an error if fewer are eligible, and the summary records the kind of split and the held-out keys.
  The 70 rules of the 14 groups always train, so the 96 training rules hold 40 distinct graphs and no held-out rule
  shares its graph or its structure form with a training rule.
  The random splits of the encoder comparisons held out 3 (`98ed5a2`) and 4 (`6d00399`) rules whose graph a training
  rule has, so the held-out results of this study are not comparable with theirs.
- The arms: three ways of training on the same scored rules (section "Arms") instead of two encoders.
- The primary measure counts wrong decisions, not whole rules: in the encoder comparisons the held-out rules whose
  graph was neither a training rule's nor a tuned seed's had every structure decision right in none of 608 rule-runs.
- The code. The code of the run commit (commits `4651a03` to `1d6d202` on top of `8a89b1d`) adds `--split-by-graph`,
  `--unscored-training-rules`, `--unscored-copies-per-training-rule` and `--stop-before-training`, a fitness loss
  masked per graph, new summary fields and `scripts/compare_arms.py`.
  With the new options off a run gives the same per-rule outcomes as before (check (i)); its summary gains new fields.

## What was seen before the runs

The outputs of earlier work on this machine hold no run of `scripts/evaluate_latent_guidance.py` that trained a VAE
with `--random-seed 3` or `4` at the default problem options (`--steps 30`, `--meta-train-tasks 8`).
The runs of the script with these seeds that trained a VAE used `--steps 4` and `--meta-train-tasks 1` (tests and
short checks).
At `--random-seed 3` with the default problem options, two runs of the script that a wrapper stopped before the VAE was
built (at commits `49a2a97` and `8a89b1d`, with the same outputs) made and scored the 120 rules; 72 of them are valid.
The numbers of the section above come from their graphs and structure forms.
A script outside the repository made unscored mutants by a recipe close to that of the section "Arms" (another node
counter and other keys), with the random module seeded with 1003 and with 2003: 192 admissible mutants took 471 and
447 attempts.
24 and 22 of the 50 eligible rules have one of these mutants at token edit distance 1 (section "Descriptive
measurements"), against 13 that have one of the 70 rules that always train at distance 1.
After the first draft of this plan, six runs of the script with `--stop-before-training` made the study's split and
built no VAE: one at commit `1259495` and five with the tree of `425621a` (one of them from a copy of that tree, whose
summary records no commit).
Five had the options of `more_graphs`, and they made the study's mutants; one had those of `copies`.
Their records of the rules are equal, apart from the fields of the unscored items in the run of `copies`.
They hold out the rules 10003, 10011, 10014, 10019, 10026, 10028, 10032, 10034, 10040, 10042, 10047, 10049, 10057,
10063, 10067, 10069, 10073, 10077, 10084, 10088, 10092, 10100, 10112 and 10119.
The study's seed of the mutants (`EXTRA_RULE_SEED_BASE` + 3) kept 192 mutants in 474 attempts.
Of the 24 held-out rules, 8 have a scored training graph and 7 a mutant at token edit distance 1, and 9 have one of
the two.
No outcome of a VAE trained on this rule set was seen during the planning.

## Arms

Options common to all runs:

```
--rules 120 --batch-size 8 --learning-rate 3e-3 --kl-weight 0 --encoder-hidden-dimension 32
--last-learning-rate-fraction 0.1 --message-passing asynchronous --random-seed 3 --split-by-graph
```

the other options at their defaults (among them `--steps 30`, `--meta-train-tasks 8`, `--max-mutations 4` and
`--latent-dimension 16`).

- `baseline`: `--epochs 100`. The VAE trains on the 96 scored training rules: 12 optimizer steps per epoch and 1,200
  in all.
- `copies`: `--epochs 100 --unscored-copies-per-training-rule 2`. The 96 scored training rules and 2 unscored copies
  of each, 288 items: 36 steps per epoch and 3,600 in all.
  A copy is an exact duplicate of its rule with the fitness term masked.
  The trainer's `add_data` drops a graph that it already holds, so the copies enter its dataset another way.
- `more_graphs`: `--epochs 100 --unscored-training-rules 192`. The 96 scored training rules and 192 unscored mutants,
  288 items and 3,600 steps.
  The mutants are made after the split as `build_rules` makes rules (a copy of a tuned seed drawn at random and 1 to
  `--max-mutations` calls of `mutate`) on a deep copy of `config.genome_config`.
  For them the random module is seeded with `EXTRA_RULE_SEED_BASE` + `--random-seed`
  (`EXTRA_RULE_SEED_BASE` = 4,000,000, so 4,000,003 here); its earlier state is restored afterwards.
  The key of a mutant is 700,000 plus the number of attempts before the one that made it, a range that no rule key
  reaches; the run stops with an error if a scored rule has a key from 700,000 to 703,839.
  A mutant is kept only if its graph differs from those of the 120 rules and of the mutants kept before it and its
  structure form from those of the 120 rules.
  The run stops with an error after 20 × 192 = 3,840 attempts.

The fitness loss is masked per graph: an unscored item adds nothing to the fitness loss, to its denominator or to the
sums per metric.
A batch of scored graphs only gives exactly the loss of the code before the mask.
The fitness loss of a batch is the mean over its scored graphs, and 0 for a batch without one.
In `copies` and `more_graphs` a batch of 8 holds 2.7 scored graphs on average (none in 3.7% of the batches), so a
scored graph has on average 0.36 of the fitness loss of its batch, against 1/8 in `baseline`: per epoch the fitness
errors of the scored rules weigh about 2.9 times as much in the loss as in `baseline`.
`copies` shares this with `more_graphs`, so H1, H3 and the other contrasts of `more_graphs` with `copies` differ only
in the unscored items, while H2 and the contrasts with `baseline` also carry this difference.
The summaries of training (teacher forcing and reconstruction) stay on the 96 scored training rules, so their fields
mean the same in every arm.

No arm trains the baseline for more epochs: `copies` has the optimizer steps of `more_graphs` and presents each scored
graph 300 times, as often as 300 epochs of the baseline would.
`baseline` and `more_graphs` present each scored graph 100 times, and every arm uses the fitness of each scored rule
100 times, with the weights of the paragraph above.
`more_graphs` and `copies` have the same steps, epochs, learning rate by epoch and share of masked items; they differ
in whether the 192 unscored items are new graphs or copies.
In `more_graphs` the training items go from 96 to 288 and the distinct training graphs from 40 to 232 (5.8 times as
many); in `copies` the items go to 288 and the distinct graphs stay at 40.

## Runs

24 runs of `scripts/evaluate_latent_guidance.py` from the top directory of a detached worktree at the run commit: the
three arms with `--training-seed` 0 to 7.
The output directory of a run is named `<arm>_seed<training seed>`, for example `more_graphs_seed0`.
`OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` for every run; the script sets one torch thread.
Three runs at a time: `copies_seed<k>` and `more_graphs_seed<k>` together in two slots for k = 0 to 7, and
`baseline_seed0` to `baseline_seed7` one after another in the third.
The first run starts after the table of checks has been filled in and committed.

The three runs with the same training seed share the rule set, the split, the problems and the initial weights:
`seed_every_generator(training_seed)` runs before `build_vae`, which takes no size from the data.
The mutants are drawn with their own seed and the earlier state of the random module is restored afterwards, so they
are the same in every `more_graphs` run and leave the later draws of the run as they are.
The batch order differs between `baseline` (96 items) and the other two arms (288 items).
In every arm the learning rate falls geometrically over the 100 epochs from 3e-3 to 3e-4, that is over 1,200 steps in
`baseline` and over 3,600 in the other two.

Time. 28 of the 32 committed runs (all but the last two of each comparison) spent 79 to 142 s each outside training
(from their start times; they ran two at a time).
Their seconds of training were 78 to 92 microseconds times the epochs times the sum of the squared node counts of the
training graphs.
With the study's split and mutants (section "What was seen before the runs") the 96 training rules have a mean
squared node count of 843 and the 192 mutants one of 1,159; the first draft of this plan used 890 (the mean over the
possible splits) and 1,010 and 1,084 (the means of the mutants of the two generator seeds above).
At these rates `baseline` takes 714 to 885 s per run, `copies` 1,984 to 2,369 s and `more_graphs` 2,460 to 2,924 s.
The 24 runs then take 11.5 to 13.7 h of run time and 5.5 to 6.5 h of wall time.
A probe script that saved checkpoints retrained a committed run on this machine while other work was running; its
training took 28% longer than that of the committed run (904 s against 706 s).
With the seconds of training 28% longer and the seconds outside training unchanged, the 24 runs take 14.5 to 17.3 h of
run time and 7.0 to 8.2 h of wall time.
These figures replace an estimate made before the split was known, of about 13 to 14 h of run time and 6 to 8 h of
wall time.

## Checks before the first run

Each check is made at the run commit, and its outcome is entered in the table below before the first study run.
If a check fails, the study stops before its first run and the plan is amended in a new commit.

- (i) The default path. With the new options off, one run with the options recorded in
  `results/graph_vae/encoder_replication_6d00399/asynchronous_seed0/summary.json`
  (`--rules 120 --epochs 100 --batch-size 8 --learning-rate 3e-3 --kl-weight 0 --encoder-hidden-dimension 32
  --last-learning-rate-fraction 0.1 --random-seed 2 --training-seed 0 --message-passing asynchronous`) and the
  environment of its record (`OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`).
  It passes if, for both splits (`train` and `test`), `teacher_forced_decisions.<split>.rule_keys`,
  `teacher_forced_decisions.<split>.every_structure_decision_right_by_rule`, `reconstruction.<split>.rule_keys` and
  `reconstruction.<split>.same_structure_by_rule` equal those of the committed summary.
  The recorded losses `final_loss_terms[1]` (`attribute_recon`) and `final_loss_parts.attribute_value_comparison_term`
  are not compared: they can differ between processes in their last bits unless `PYTHONHASHSEED` is fixed (docstring
  of `OnlineTrainer._compute_reconstruction_losses`); training does not depend on them.
- (ii) Generation. A run at `--random-seed 3` with the options of `more_graphs` that makes the rules, the split and the
  unscored mutants and trains no VAE: the options common to all runs (section "Arms") and `--epochs 100
  --unscored-training-rules 192 --training-seed 0 --stop-before-training`, with `OMP_NUM_THREADS=1` and
  `MKL_NUM_THREADS=1`.
  It passes if, in its `summary.json`, `rules.rules_eligible_for_the_split_by_graph` is at least 24,
  `rules.unscored_training_rules` is 192 and `rules.unscored_training_rule_attempts` is at most 3,840; the number of
  attempts is recorded.
- (iii) Training items. For `copies` and for `more_graphs`, one run with the options of the arm, `--training-seed 0`
  and `--epochs 1`, made by the study runner at the run commit.
  It passes if the trainer holds 288 items, the fitness is masked on exactly the 192 unscored items and the epoch
  makes 36 optimizer steps, counted as the trainer makes them (3,600 in 100 epochs): in `partial_summary.json`, once
  it holds `optimizer_steps`, `training_items.scored` is 96, `training_items.unscored` 192,
  `training_items.graphs_of_the_last_epoch` 288, `training_items.graphs_in_the_fitness_loss_of_the_last_epoch` 96 and
  `optimizer_steps` 36.
  The run writes these entries right after training; a script reads only them, and the run is then stopped.
  No other output of these two runs is opened or committed.

| check | date | commit | outcome |
|---|---|---|---|
| (i) the default path |  |  |  |
| (ii) generation |  |  |  |
| (iii) training items, `copies` |  |  |  |
| (iii) training items, `more_graphs` |  |  |  |

## Endpoints and tests

A pair is the two runs of two arms with the same training seed; a contrast has up to 8 pairs (section "Failed runs").
The difference of a pair is the run of the first-named arm minus the run of the second.
Each contrast is tested with the exact two-sided Wilcoxon signed-rank test with Pratt's treatment of zeros
(`update_rule_statistics.exact_signed_rank_test`) and estimated with the Hodges-Lehmann estimate and its interval
(`hodges_lehmann_estimate`, requested confidence 0.95).
With 8 pairs its achieved confidence is 0.9609375, the probability that it covers the centre when the differences are
independent draws from a continuous distribution that is symmetric about that centre; for differences of counts from
a symmetric distribution it covers the centre at least as often.
The exact sign test (`exact_sign_test`) is reported beside each contrast as a descriptive check.
A test rejects in favour of an arm when its two-sided p-value is at most 0.05 and its one-sided p-value in the
direction of that arm is the smaller of the two.

Measures, all from the summaries:

- held-out structure decisions wrong: `teacher_forced_decisions.test.structure_decisions_wrong`, the stop, node-type
  and edge decisions wrong under teacher forcing at the latent means of the 24 held-out rules, summed over the rules,
  that is (`node_tokens` - `stop_correct`) + (`node_type_tokens` - `node_type_correct`) + (`edge_tokens` -
  `edge_correct`) of the decoder's teacher-forced counts; lower is better;
- held-out rules with every structure decision right:
  `teacher_forced_decisions.test.rules_with_every_structure_decision_right` (of 24); higher is better;
- held-out rules decoded with their graph: `reconstruction.test.same_graph` (of 24), the rules whose decode from
  their latent means, read back as a genome, has exactly their node types and edges (`vae_graph`); higher is better;
- training rules with every structure decision right:
  `teacher_forced_decisions.train.rules_with_every_structure_decision_right` (of the 96 scored training rules); higher
  is better.

Fixed sequence at level 0.05: each test is made only if every earlier one rejected in favour of `more_graphs`, which
keeps the probability of one or more false rejections among the three at most at 0.05.

- H1 (primary): held-out structure decisions wrong, `more_graphs` minus `copies`.
- H2: held-out structure decisions wrong, `more_graphs` minus `baseline`.
- H3: held-out rules with every structure decision right, `more_graphs` minus `copies`.

Four further contrasts, with Holm's adjustment over the four at level 0.05 (`holm_adjusted_p_values`):

- held-out structure decisions wrong, `copies` minus `baseline`;
- held-out rules decoded with their graph, `more_graphs` minus `copies`;
- training rules with every structure decision right, `more_graphs` minus `copies`;
- training rules with every structure decision right, `copies` minus `baseline`.

Floors and power.
With 8 pairs the smallest two-sided p-value is 2/256 = 0.0078125; with 1, 2, 3 or 4 zero differences it is 0.015625,
0.03125, 0.0625 or 0.125.
A test can reject only if at least 6 of the 8 pairs favour one arm.
Holm's first threshold for four contrasts is 0.0125, so the four reject nothing unless one of them has all 8 pairs on
one side and no zero difference.
With 7 pairs the smallest two-sided p-value is 0.015625.
A contrast with 7 pairs cannot be rejected at Holm's first step (0.0125), but it can be at a later step (0.05/3, 0.025
or 0.05) once another contrast has been rejected; if all four have 7 pairs, none can be rejected.
With 6 pairs it is 0.03125, reached only when all 6 favour one arm and none is a zero difference.
With 5 pairs or fewer no test can reject, and the README reports the estimates and their intervals (decision 3).
The tests detect only large effects.
For the count of held-out rules with every structure decision right (H3), with counts per run drawn from Poisson
distributions: if `copies` has no such rule, 80% power needs a mean of about 1.6 such rules per run in `more_graphs`
(power 0.39 at a mean of 1).
If `copies` has 0.18 such rules per run, about 2.1.
In the encoder comparisons 5 of the 656 held-out rule-runs on graphs that no training rule had were right in every
structure decision, and 24 × 5/656 = 0.18.
For H1 and H2, with normal pair differences, 80% power needs a fall of about 8, 12 and 18 decisions per pair for
standard deviations of the pair differences of 6.7, 9.6 and 14.6.
6.7 and 14.6 are the standard deviations of the encoder differences of the held-out structure decisions wrong at
`98ed5a2` and `6d00399`, where a run got 141 to 175 and 82 to 122 held-out decisions wrong; 9.6 is the standard
deviation over the runs of the asynchronous encoder at `98ed5a2`.
Pairs of arms can vary more.
These figures are a guide only.

## Checks of the explanation

Fixed now; neither decides anything about H1 to H3.

- The account of the encoder comparisons, that held-out rules are right only when they have the graph of a training
  rule or of a tuned seed, predicts a median of 0 held-out rules with every structure decision right under teacher
  forcing in `baseline` and in `copies`, since no held-out rule has the graph of a training rule or of a tuned seed.
  A median over the runs of an arm of 1 or more, in either arm, contradicts it, and the README must say so.
- Repetition against seed status, in `baseline`.
  The 10 training rules whose graph exactly one other of the 120 rules has, none of them a tuned seed (5 pairs; in the
  rule set that `8a89b1d` makes at `--random-seed 3` the keys 10009 and 10106, 10010 and 10027, 10035 and 10117, 10046
  and 10104, 10054 and 10056), against the 26 training rules whose graph no other of the 120 rules has.
  In each run, the share of the 10 rules with every structure decision right under teacher forcing minus the share of
  the 26; the exact sign test over the runs of `baseline`, reported with its p-value.
  If repetition in training drives recall, the rules of the pairs are right more often than the others; if seed status
  does, about as often.

## Descriptive measurements

Without a test:

- per-rule outcomes: for each held-out rule and each scored training rule, the number of runs of each arm in which it
  has every structure decision right under teacher forcing, and for each held-out rule the number in which it is
  decoded with its graph; rules are not replicates of an arm; the counts are in the JSON output of
  `scripts/compare_arms.py` (`--output`), and its tables give the rules right in one run or more and in every run;
- the held-out rules decoded as the graph of a training item, scored or unscored
  (`reconstruction.test.decoded_as_a_training_graph`);
- the node-type accuracy under teacher forcing on the held-out rules
  (`teacher_forced_decisions.test.node_type_accuracy`);
- for each held-out rule, the token edit distance to the nearest scored training graph and to the nearest unscored
  graph of `more_graphs`.
  For it a graph is a sequence of tokens, one per node in the order of `genome_to_graph_data`: the node type and the
  sorted list of the nodes with an edge into it.
  The distance is the Levenshtein distance between two such sequences;
- H1's per-rule outcomes: for each held-out rule, the structure decisions wrong of `more_graphs` minus those of
  `copies` (`teacher_forced_decisions.test.structure_decisions_wrong_by_rule`) summed over H1's training seeds, and
  the rule-runs of the two arms right under teacher forcing, split by whether an unscored graph of `more_graphs` sits
  at distance 1 from the rule, so that a gain confined to held-out rules with a near unscored graph can be told from
  a general one;
- the seconds of training the VAE (`seconds.training_the_vae`).

## Failed runs

A run that stops without a Python traceback (a signal, lack of memory or the loss of the machine) is run once more
with the same command.
A run that ends with a traceback, or a second attempt that stops again, is reported, and its training seed is left out
of every contrast with its arm; no run is made with another training seed.

## Decisions

1. If H1 and H2 reject in favour of `more_graphs`, the README says that on this rule set 192 unscored mutants with new
   graphs lowered the structure decisions wrong on held-out rules whose graphs are absent from training, against
   `copies` at equal steps and against `baseline`, and it reports the outcome of H3.
   It adds that the fitness loss weighs about 2.9 times as much per epoch in `more_graphs` as in `baseline` (section
   "Arms").
2. If H1 rejects in favour of `more_graphs` and H2 does not reject in favour of `more_graphs`, the README reports both
   and credits nothing to the new graphs.
3. If H1 does not reject, the README claims no effect and reports the estimate and its interval.
4. If H1 rejects in favour of `copies`, the README reports it, and unscored training rules are not adopted.
5. The results of the four contrasts under Holm's adjustment are reported and do not change the conclusion.

Only if H1 rejects in favour of `more_graphs` is the study repeated under this plan with `--random-seed 4`.
No default of `scripts/evaluate_latent_guidance.py` changes before that replication; the new options stay off by
default.

## Report

- The result is reported whatever its direction, in the README section "Graph VAE on update-rule graphs", as a study
  of its own; it is not pooled with the encoder comparisons.
- The summaries are committed under `results/graph_vae/more_graphs_<commit>/` in the layout of
  `results/graph_vae/encoder_replication_6d00399/`, with `arguments.output_dir` replaced by the name of the run
  directory and a manifest of the SHA-256 of each original and committed file.
- `scripts/compare_arms.py` at the run commit computes the tests, the estimates, the checks of the explanation and the
  descriptive tables from the directory of the 24 runs and prints the tables of the README.
  Before any test it checks that the held-out keys are the same in every run, that the unscored keys are the same in
  the runs of an arm and that no held-out graph is among the training graphs, scored or unscored (from
  `rules.test_rule_keys`, `rules.test_rule_graph_sha256`, `rules.train_rule_graph_sha256`,
  `rules.unscored_training_rule_keys` and `rules.unscored_training_rule_graph_sha256`).
  With `--check` it compares its tables with those of a committed record.
  Its unit tests run it on synthetic summaries.
