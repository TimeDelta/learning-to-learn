# Pre-registration of the confirmatory runs of the update-rule search

## 1. Status and date

Written on 26 December 2026, before the benchmark gate, the pilot and the confirmatory runs. This document is a plan,
not a result: it fixes the questions, the runs and the analysis before any of these runs is made (a pre-registration in
the sense of Nosek et al. 2018). It describes the code at the parent of the commit that adds this document (commit
`e2c8abf98b87ff9f8b8577d365d813fe17308e4d`). Names of functions, constants, options, files, keys and tests refer to
that code.

Section 8.1 lists the entries that this document plans: the places marked "to be filled in" in sections 3, 4 and 8.1.
Any other change of this document after its commit is a deviation and is listed in section 8.2.

## 2. Question and claims

A run of `evolve_update_rules.py` draws four sets of problems from its task seed, tunes the learning rate of the ten
seed rules, runs a random search over the hyperparameters of every seed rule and two NEAT evolutions on the
meta-training problems, selects one rule per method on the selection problems and only then scores the selected rules
on the held-out problems (module docstring of `evolve_update_rules.py` and `run`). One run gives one rule of the
structure search, so a claim about the method needs runs with several task seeds. The claims of this document are the
claims over task seeds that `scripts/summarize_update_rule_runs.py` computes from such runs.

The questions, one for each claim: in most task seeds, does the rule of the structure search (`evolved`, search mode
`structure_and_constants`) end with a lower final validation loss on held-out problems of the training families than
the best tuned seed? And than the rule of the constants-only search? Each claim answers one question and holds or
fails on its own Holm-adjusted p-value (`_primary_claims_over_task_seeds`). The code gives these words a narrower
sense: a task seed counts as lower when the Hodges-Lehmann estimate of its run's differences is below zero, and "in
most task seeds" means that the one-sided sign test over task seeds rejects in every training family, with every task
seed that is not lower counted against the claim (below).

**Primary measure.** The final validation log ratio at `--steps` (30) steps on the held-out problems of the training
families: the logarithm of the validation loss after the last step over the validation loss before the first step
(`final_validation_log_ratio`, the score field of `--selection-objective final_validation`). A rule diverges on a
problem when a loss or a parameter stops being finite or when the final validation loss is at least
exp(`LOG_RATIO_CAP`) = 1000 times the initial one; it then gets `LOG_RATIO_CAP` = log 1000 there. A ratio below
exp(`LOG_RATIO_FLOOR`) = 1e-12 is reported as `LOG_RATIO_FLOOR` (module docstring of `update_rule_evaluation.py`).
The difference on a problem is candidate minus comparator; below zero the candidate ends lower.

**Claims and comparators** (`primary_analysis_specification`, written to `protocol.json` before any rule is scored):

| claim | candidate | comparator | how the comparator is chosen |
|---|---|---|---|
| `lower_than_the_best_tuned_seed` | `evolved` | the best tuned seed | `resolve_best_tuned_seed`: among the ten grid-tuned seed rules and the ten results of their random searches (`tuned_seed_rule_names`), the selected rule with the lowest selection value on the selection problems among those valid there, or among all when none is; a tie goes to the rule named first. It is written to `selection.json` before any held-out problem is scored. |
| `lower_than_constants_only` | `evolved` | `constants_only` | the rule that selection chose for the evolution that starts from the tuned seed rules with every structural mutation switched off (`STRUCTURAL_MUTATION_SETTINGS`): each genome keeps the graph of one seed rule and only connection weights and node biases change |

The random search has no claim of its own: its ten results are half of the rules from which the best tuned seed is
chosen. No claim over task seeds compares the candidate with every tuned seed rule. Each run tests that claim
(`every_tuned_seed` in `compare_on_held_out`) as a secondary result, and the summary script does not combine it over
runs. The best tuned seed can be a different rule in each run; the report names the rule of each run.

**One run** (`primary_analysis_result`). In each training family the test is the exact Wilcoxon signed-rank test
(Wilcoxon 1945) with Pratt's treatment of zero differences (Pratt 1959), mid-ranks for ties and the exact conditional
null distribution, one-sided in the direction "candidate lower" (`update_rule_statistics.exact_signed_rank_test`).
Its null hypothesis is that the differences of the family are independent and symmetric about zero. Its estimate is
the Hodges-Lehmann estimate, the median of the Walsh averages of the differences (Hodges and Lehmann 1963;
`hodges_lehmann_estimate`). A claim is an intersection-union claim over the training families: its p-value is the
largest per-family p-value and its null hypothesis is the union of the per-family ones (Berger 1982;
`intersection_union_p_value`). The p-values of the two claims are adjusted by Holm's method (Holm 1979;
`holm_adjusted_p_values`); a claim that cannot be made counts with p-value 1. A claim holds in the run when its
adjusted p-value is at most `PRIMARY_LEVEL` = 0.05 and some candidate of the structure search was valid on the
selection problems. The report gives these results of single runs (section 6). They enter the claims over task seeds
only through their Hodges-Lehmann estimates.

**Over task seeds** (`COMBINING_RUNS`, which every run writes to `protocol.json` and which the summary script applies):

1. The number of a run for a claim and a training family is the Hodges-Lehmann estimate of the run's primary
   comparison (`primary_number_of_run`). A run has no number, and is without a rule, when it has no primary analysis
   (no `evolved` rule, for example because the search produced no valid one), when the claim is not available
   (`_primary_claim_result`: the comparator does not exist in the run, the candidate was not scored or a training
   family has no test of the candidate against the comparator) or when no candidate of the structure search was valid
   on the selection problems (a failed selection).
2. The unit is the task seed. Its value is the mean of the numbers of its runs; a task seed with a run without a
   number is without a rule (`values_by_task_seed`). With one run per task seed, its value is the number of its run.
   A task seed that `--expected-task-seeds` lists and no run has is without a rule too (`task_seeds_without_a_run`).
3. For each claim and training family (`statistics_over_task_seeds`) the report gives the median over the task seeds
   that have a value, with the distribution-free interval between two order statistics (Thompson 1936;
   `median_with_order_statistic_interval`) at a requested confidence of 0.95. There is no interval below 6 such task
   seeds; with 20 it runs from the 6th smallest to the 6th largest value, at an achieved confidence of 0.9586. The
   report also gives the numbers of task seeds below zero (lower), above zero (higher), at zero (equal) and without a
   rule, out of all task seeds. The test is the one-sided exact sign test that the candidate is lower (Dixon and Mood
   1946), in which every task seed that is not lower counts as higher: an equal task seed and a task seed without a
   rule count against the claim. It is the exact binomial test over all task seeds that the value of a task seed is
   below zero with a probability above one half. `update_rule_statistics.exact_sign_test` leaves zero differences out,
   so the script passes an equal task seed to it as a positive difference.
4. The p-value of a claim is the largest of its per-family sign-test p-values (intersection-union). The p-values of
   the two claims are adjusted by Holm's method. A claim holds when its adjusted p-value is at most 0.05
   (`_primary_claims_over_task_seeds`).

The null hypothesis of the sign test in one family is that the value of a task seed is below zero with a probability
of at most one half, independently of the other task seeds. The null hypothesis of a claim is the union of these over
the training families. When a claim holds, the sign test rejects its null hypothesis in every training family. A claim
does not say by how much the candidate is lower: the median and its interval describe that. The number of a run below
zero says that the Hodges-Lehmann estimate of its differences (an estimate of their pseudo-median) is below zero, not
that the candidate is lower on most of its problems.

Ties: within a run, the absolute differences are ranked with the zero differences included, equal absolute differences
share the mean of their ranks and the ranks of the zero differences are then dropped (Pratt's treatment;
`exact_signed_rank_test`). Over task seeds, a task seed whose value is exactly zero is equal and counts against the
claim. Versions of the sign test differ in how they treat such ties (Coakley and Heise 1996); this one gives every tie
to the side against the claim.

**Equal task seeds.** A task seed is equal in a family when its value is exactly zero. This happens when the
candidate's held-out records in that family equal the comparator's: every difference is zero and the Hodges-Lehmann
estimate is 0 (`test_comparison_of_identical_rules_of_few_problems_and_of_no_problems`). A search can return the
comparator's rule itself: the first generation of each evolution holds every tuned seed rule once without a change
(module docstring of `evolve_update_rules.py`), and an evolution can hand such a rule to selection. In the run with one
training family of section 3 the constants-only search returned the tuned `nesterov` rule, which was also the best
tuned seed. Its two claims therefore had one and the same estimate (-3.850 in `least_squares`), and its secondary row
`constants_only_against_the_best_tuned_seed` was equal (value 0). The estimate can also be zero when most differences
are zero, as when both rules diverge or both reach `LOG_RATIO_FLOOR` on the same problems. An equal task seed counts
against the claim, as a task seed without a rule does; it is not an exclusion. The by-family and the secondary tables
of the report give the number of equal task seeds (`format_counts`).

**Number of task seeds and the threshold of a claim.** With N task seeds the one-sided sign test cannot go below 2^-N
and the Holm-adjusted p-value of a claim not below 2^(1-N). At level 0.05 a claim can therefore hold only with 6 task
seeds or more (`smallest_task_seed_count_for_a_claim(0.05, 2)`); with 5 the smallest adjusted p-value is
2 × 2^-5 = 0.0625.

The confirmatory runs have 20 task seeds (section 5). With 20 task seeds a claim holds exactly when at least 15 of the
20 are below zero in every training family. The sign test then gives at most 21700/1048576 = 0.0207 in each family,
so the Holm-adjusted p-value is at most 2 × 0.0207 = 0.0414 whatever the other claim gives. With 14 of 20 the sign
test gives 60460/1048576 = 0.0577 and the claim cannot hold
(`test_with_20_task_seeds_a_claim_holds_exactly_when_15_or_more_are_lower_in_every_family`). With 20 task seeds the
smallest possible p-values are 2^-20 = 9.5e-7 for the sign test and 2^-19 = 1.9e-6 after Holm's adjustment.

For other numbers of task seeds, as a reference only (the number is fixed at 20), a claim needs these counts below zero
in every training family. Every task seed that is not below zero (higher, equal or without a rule) counts against the
claim; the counts were computed with `statistics_over_task_seeds` and `holm_adjusted_p_values`. When the other claim's
p-value is at most 0.025, a claim holds when its own p-value is at most 0.05.

| task seeds | fewest below zero for the claim to hold whatever the other claim gives | sign-test p-value at that count | fewest below zero for the claim to hold when the other claim's p-value is at most 0.025 | sign-test p-value at that count |
|---|---|---|---|---|
| 6 | 6 | 0.0156 | 6 | 0.0156 |
| 7 | 7 | 0.0078 | 7 | 0.0078 |
| 8 | 8 | 0.0039 | 7 | 0.0352 |
| 9 | 8 | 0.0195 | 8 | 0.0195 |
| 10 | 9 | 0.0107 | 9 | 0.0107 |
| 11 | 10 | 0.0059 | 9 | 0.0327 |
| 12 | 10 | 0.0193 | 10 | 0.0193 |
| 13 | 11 | 0.0112 | 10 | 0.0461 |
| 14 | 12 | 0.0065 | 11 | 0.0287 |
| 15 | 12 | 0.0176 | 12 | 0.0176 |
| 16 | 13 | 0.0106 | 12 | 0.0384 |
| 17 | 13 | 0.0245 | 13 | 0.0245 |
| 18 | 14 | 0.0154 | 13 | 0.0481 |
| 19 | 15 | 0.0096 | 14 | 0.0318 |
| 20 | 15 | 0.0207 | 15 | 0.0207 |
| 21 | 16 | 0.0133 | 15 | 0.0392 |
| 22 | 17 | 0.0085 | 16 | 0.0262 |
| 23 | 17 | 0.0173 | 16 | 0.0466 |
| 24 | 18 | 0.0113 | 17 | 0.0320 |
| 25 | 18 | 0.0216 | 18 | 0.0216 |
| 26 | 19 | 0.0145 | 18 | 0.0378 |
| 27 | 20 | 0.0096 | 19 | 0.0261 |
| 28 | 20 | 0.0178 | 19 | 0.0436 |
| 29 | 21 | 0.0121 | 20 | 0.0307 |
| 30 | 21 | 0.0214 | 20 | 0.0494 |

**Power.** Suppose that in one training family each task seed is below zero with probability p, independently of the
other task seeds. The number of the 20 task seeds below zero is then binomial, and the probability that at least 15 are
below zero (the sum of C(20, j) p^j (1 - p)^(20 - j) over j from 15 to 20) is:

| p | P: probability that at least 15 of 20 task seeds are below zero in one family | P squared | max(0, 2P - 1) |
|---|---|---|---|
| 0.6 | 0.1256 | 0.0158 | 0 |
| 0.7 | 0.4164 | 0.1734 | 0 |
| 0.8 | 0.8042 | 0.6468 | 0.6084 |
| 0.9 | 0.9887 | 0.9776 | 0.9775 |

A claim needs this in every training family. Suppose that both training families have the same p. The probability
that a claim holds would be P squared only if the two families were independent. They are not: each run evolves one
rule and scores it on the held-out problems of both families. Whatever the dependence, the probability lies between
max(0, 2P - 1) and P, since the probability that two events both happen is at least the sum of their probabilities
minus 1 and at most the smaller of the two. With one training family (section 3) it is P.

So with 20 task seeds a claim is likely to hold, whatever the dependence, only when a task seed is below zero with a
probability of about 0.8 or more in every training family: at 0.8 it holds with a probability of at least 0.61. At
0.7 it holds with a probability of at most 0.42 and fails with a probability of at least 0.58. A failed claim
therefore does little to tell a probability near one half from one of 0.7: a claim fails with a probability of at
least 0.979 (1 - 0.0207) at one half and of at least 0.58 at 0.7.

## 3. Families

The rule, fixed now, before the gate runs:

- The gate is `scripts/check_problem_families.py` at the commit that adds this document, run on task seeds 60 and 61
  with 40 held-out problems per family. Its outcome is that of its first finished run that is not excluded (below).
  Its output is committed as `results/benchmark/check_problem_families.json`.
- Training families: those of the defaults of `evolve_update_rules.py` (`DEFAULT_TRAINING_FAMILIES`:
  `teacher_student_streaming` and `least_squares`) that the gate lists as eligible training families. If fewer than two
  are eligible, `noisy_regression_streaming` is added if it is an eligible training family. If that leaves one
  training family, the runs have that family alone, which can be `noisy_regression_streaming`. If it leaves none, no
  confirmatory run starts and this document is revised (section 8.2).
- Held-out families: those of the defaults (`DEFAULT_HELD_OUT_FAMILIES`: `mixture_classification_streaming` and
  `noisy_regression_full_batch`) that the gate lists as eligible held-out families. If none is,
  `noisy_regression_streaming` is added if it is an eligible held-out family and not a training family. If still none,
  the runs have no held-out family and the analyses of held-out families are not made.

Outcome of the rule, filled in at the commit of the runs (section 8.1) from `eligible_training_families` and
`eligible_held_out_families` of the gate output, which records commit `f568759e4a51d9d6a05cce39da1b35942325dd5e`
(`code.git_commit`): both list `noisy_regression_streaming`, `teacher_student_streaming`, `least_squares` and
`mixture_classification_streaming`. The training families of the runs are `teacher_student_streaming` and
`least_squares`, and the held-out family of the runs is `mixture_classification_streaming`.

A small run with one training family completed every stage, and the summary script combined it. Before this document
a small run with `--training-families least_squares --task-seed 7 --search-seed 7` and otherwise the arguments of
`SMALL_UPDATE_RULE_RUN_ARGUMENTS` in `tests/conftest.py` was made at the parent of the commit that adds this document,
in a detached worktree with no changed tracked file and no untracked file. It wrote all five files of
`RUN_FILE_NAMES`. The summary script at that commit combined it with and without `--expected-task-seeds 7` and from
its extract. `test_a_run_with_one_training_family_is_combined_and_its_family_is_named_in_the_singular` checks the
combination of such a run.

`--held-out-families` accepts an empty list. A run without a held-out family draws no retuning problems and makes no
comparison with retuned update scales. The secondary tables of the held-out families then have no rows.

**What the gate decides** (module docstring of `scripts/check_problem_families.py`). For each task seed the gate draws
the meta-training and the held-out problems that a run with that task seed and all five families as training families
would draw. For each family it tunes the learning rates of the ten seed rules on the meta-training problems of that
family alone, with the grid and the selection objective `final_validation` of a run (`tune_seeds`). It then scores the
reference set (every seed rule and learning-rate factor that the tuning scored and that is valid there) and the ten
tuned seed rules on the held-out problems at 30 and at 150 steps. Criterion 1 (ranking): Spearman's rank correlation
between the meta-training and the held-out family means of the final validation log ratio at 30 steps, over the
competitive half of the reference set, is at least `LOWEST_RANK_CORRELATION` = 0.6. The competitive half is "the
ceil(n / 2) rules with the lowest meta-training family means of the n rules of the reference set; equal means keep the
order of the reference set" (`COMPETITIVE_HALF_DEFINITION`, `competitive_half_indices`). Criterion 2 (separation): at
least `SMALLEST_SEPARATED_PAIR_COUNT` = 10 of the 45 pairs of tuned seed rules differ in their held-out final validation
log ratios at 30 steps at an uncorrected two-sided p-value of the signed-rank test below `SEPARATION_LEVEL` = 0.05.
Criterion 3 (rise of the validation loss): in at most a share `LARGEST_RISE_SHARE` = 0.30 of the (tuned seed rule,
held-out problem) pairs is the final validation loss at 150 steps more than a fraction `LARGEST_RISE_FRACTION` = 0.01
above the one at 30 steps (`is_rise`); a pair in which the rule diverged at either horizon counts as a rise. A family is
an eligible training family when it passes criteria 1, 2 and 3 at every task seed and an eligible held-out family when
it passes criteria 2 and 3 at every task seed. The output lists them under `eligible_training_families` and
`eligible_held_out_families`, in the order of `--families`, by default that of `PROBLEM_FAMILIES` (`eligible_families`).

**How the gate runs.** This document is committed and pushed first. The gate then runs at the commit that adds this
document, from the root of a checkout that serves only the gate: a detached git worktree made for it at that commit,
with no changed tracked file and no untracked file (`git status --porcelain` and
`git ls-files --others --exclude-standard` list nothing). The command keeps the time limit of section 7: `timeout`
sends `SIGTERM` to the gate and its worker processes, which are in its process group, 6 hours after the start and
`SIGKILL` when they have not ended 60 seconds later.

```
timeout --signal=TERM --kill-after=60s 6h \
    python scripts/check_problem_families.py --task-seeds 60 61 --held-out-problems 40 --workers <w> \
    --output <directory outside the repository>/check_problem_families.json \
    > <directory outside the repository>/check_problem_families_<k>.log 2>&1
echo $? > <directory outside the repository>/check_problem_families_<k>.exit_status
```

Here k = 1 for the first attempt and one more for each rerun; the last line writes the exit status of `timeout`
beside the log. Every other option keeps its default (`--families`: all five; `--meta-training-problems 8`,
`--steps 30` and `--long-horizon-steps 150`). `--workers` sets only the number of processes that score rules. The gate
has no `--scoring-path` option: it builds its `RuleEvaluator` with the default scoring path of
`update_rule_evaluation.py`, `batched` (`DEFAULT_SCORING_PATH`), the scoring path of the runs. The output records the
commit at which the gate ran under `code.git_commit` and `code_at_end.git_commit`.

A gate run has finished when its output file exists, is standard JSON and holds every key of `OUTPUT_KEYS`; the script
writes that file once, after the last family of the last task seed (`check_problem_families`). It prints the verdicts
of the criteria only after it has written that file. The driver of section 5 runs only `evolve_update_rules.py`, so a
gate run that stops is judged by hand and counted with the limits of section 7 (`LARGEST_STOPS_OF_KIND_A` and
`LARGEST_STOPS_OF_KIND_B`). The gate writes no `protocol.json` and no driver checks its files, so the kind of a stop
of a gate run is decided by its log and by the exit status that the last line of the commands above wrote. The stop
is of kind (a) when the log ends with a Python traceback as section 7 defines it (`log_ends_with_a_traceback`) whose
exception is not one of `EXCEPTIONS_OF_STOPS_OF_KIND_B`, unless the exit status is 124 (`timeout` ended the gate with
`SIGTERM`) or 137 (`SIGKILL` ended the gate). Every other stop of a gate run is of kind (b), among them a refusal of
the argument parser, which prints no traceback. No line of the log of the gate marks its first scored rule, so a
traceback before that rule is a stop of kind (a) as well, unlike a stop of a run before it wrote `protocol.json`
(section 7). After a stop whose log holds the line of the exception `update_rule_evaluation.CodeChangedDuringRun`
anywhere (`names_a_code_change`), the cause is removed before the rerun and listed in section 8.2, as after such a
stop of a run. Before a rerun, a file that the stopped run left at the output path is renamed by appending
`.stopped_<n>` (n = 1, 2, ...), because the script refuses an existing output file.

The output of a finished gate run is copied, from the root of the checkout of the gate, with

```
python -I scripts/copy_run_files.py gate <directory outside the repository>/check_problem_families.json \
    <results checkout>/results/benchmark/check_problem_families.json \
    --git-commit <commit that adds this document> \
    --expected-environment '<the expected environment of section 4>' \
    --expected-arguments '{"task_seeds": [60, 61], "families": ["noisy_regression_full_batch",
        "noisy_regression_streaming", "teacher_student_streaming", "least_squares",
        "mixture_classification_streaming"], "meta_training_problems": 8, "held_out_problems": 40,
        "steps": 30, "long_horizon_steps": 150}' \
    --run-checkout <checkout of the gate> --results-checkout <results checkout>
```

The expected arguments are those of the command above but `output` and `workers`
(`GATE_ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL`), as the output records them (`"arguments": vars(args)` in
`check_problem_families`), with the five families of `PROBLEM_FAMILIES` in its order. The copy replaces the value of
`arguments.output`, the path given to `--output`, by the file name `check_problem_families.json` (`GATE_COPY_NAME`) in
the bytes, so that every other byte stays as the gate wrote it, and replaces nothing else. It makes the check of section
6 on the copy, with the checkout of the gate as the run checkout. It writes nothing when a check fails. It refuses the
copy (exit status 2) when the copy exists or its file name is not `check_problem_families.json`, when the original
cannot be read, is not a standard JSON file, lacks a key of `GATE_OUTPUT_KEYS` (the keys of `OUTPUT_KEYS`) or holds no
string `arguments.output`, when its bytes hold that value other than once or the parsed copy differs from the parsed
original in more than `arguments.output`, when the expected environment gives no version of a library of `LIBRARY_NAMES`
or no value of a build entry or the expected arguments name `output` or `workers`, when the checkout of the gate is not
a directory or does not hold the commit and when the check of section 6 lists a string of the copy, keys included, or a
string of the copy holds a `NAMED_ABSOLUTE_PATH`. Since the checkout of the gate holds no untracked file, the output
records none, and the check finds no name of one. The copy excludes the output (exit status 3) by the exclusion rule of
section 7, with the commit that adds this document in place of the commit of the runs, the code and the environment of
the output in place of those of `protocol.json`, its `code_changed_during_run` and `code_differences` in place of those
of `summary.json` and its arguments compared without `output` and `workers`; an output that is excluded and refused at
once ends as excluded. It prints the SHA-256 and the size of the original and of the copy.

The output file of an excluded gate run is renamed by appending `.excluded_<n>`, and the exclusion counts as a stop of
kind (b) of the gate; its cause is removed before the rerun and listed in section 8.2. When the copy refuses the
output of a finished gate run that it does not exclude, the cause of the refusal is removed and the copy made again;
a string that still holds a path after the replacement is replaced by hand in a copy made as the tool makes it, which
is listed in section 8.2 (section 6). The outcome of the family rule is that of the first finished gate run that is
not excluded, whatever it shows. If the gate has no such run after the reruns that section 7 allows, no confirmatory
run starts and this document is revised (section 8.2).

The commit of the runs adds the copy as `results/benchmark/check_problem_families.json` and adds to
`results/benchmark/README.md` the SHA-256 and the size of the original and of the committed file that the copy
printed.

**Why task seeds 60 and 61.** Before this document, a search of the run outputs and of the command logs of this work
found the earlier runs that section 5 lists. Among them are a smaller run of the gate at task seeds 40 and
41 (3 meta-training and 7 held-out problems per family, 10 steps) beside the cost estimate at task seed 40 (below) and
smaller runs of the search at task seeds 20 to 25, 31 and 41. The smaller run of the gate used another earlier version
of the script, untracked at commit `2066118`, and a long horizon of 25 steps. It listed only `teacher_student_streaming`
and `least_squares` as eligible training and held-out families: with 7 held-out problems per family, the other three
families failed criterion 2 at one or both task seeds, and every family passed criteria 1 and 3 at both. Its results
were seen in the review that made it, before the family rule of this document was written. They may have shaped the
family rule, in particular its rules for when no default held-out family is eligible. `make_problems` draws the
problems of a family one after another from one seed, so a draw of more problems begins with the problems of a draw
of fewer. Those runs therefore scored rules on the first problems of a full-size run at the same task seed. Commit
`4d09615` moved the default task seeds of the gate (`DEFAULT_TASK_SEEDS`) from 41 and 42 to 60 and 61, which no
earlier run of the gate or of the search used (section 5).

**The cost estimate.** Before this document the gate was run once as a cost estimate, at commit `2066118` with an
untracked earlier version of `scripts/check_problem_families.py`, on task seed 40 with 8 held-out problems per family.
It took 252 seconds. Its results were seen. At that version criterion 1 used the whole reference set, and all five
families passed all three criteria. Its output is committed as
`results/benchmark/cost_estimate_task_seed_40_held_out_8.json`; `results/benchmark/README.md` says what was changed.
Recomputed from that output with `ranking_criterion` of the code described here, the Spearman correlation of criterion
1 is, with the number of rules of each set:

| family | over the competitive half | over the whole reference set | over the tuned seed rules |
|---|---|---|---|
| `noisy_regression_full_batch` | 0.986 (27 rules) | 0.998 (54 rules) | 0.855 (10 rules) |
| `noisy_regression_streaming` | 0.601 (38 rules) | 0.947 (76 rules) | 0.515 (10 rules) |
| `teacher_student_streaming` | 0.985 (39 rules) | 0.998 (78 rules) | 0.988 (10 rules) |
| `least_squares` | 0.985 (46 rules) | 0.997 (92 rules) | 0.939 (10 rules) |
| `mixture_classification_streaming` | 0.873 (44 rules) | 0.983 (87 rules) | 0.309 (10 rules) |

The choice of the competitive half (commit `cb19b58`) was made after these values were seen. Its reason, as that
commit gives it: over the whole reference set the correlation was 0.947 to 0.998 in every family, because the rules
with high losses on both sets dominate it, so it says little about whether the problems rank the rules that compete
for selection. The values above may still have shaped the choice. Over the competitive half all five families pass
criterion 1 at task seed 40, `noisy_regression_streaming` by 0.001 (0.6011); over the tuned seed rules two of them,
`noisy_regression_streaming` and `mixture_classification_streaming`, would fail it. The threshold 0.6 and criteria 2
and 3 were not changed. The gate therefore runs on task seeds whose problems the cost estimate did not draw,
and none of the gate, the pilot and the confirmatory runs uses task seed 40.

## 4. Configuration

The table gives every option of `evolve_update_rules.py` at the parent of the commit that adds this document
(`build_argument_parser`; the 22 options other than `-h`/`--help` that `python evolve_update_rules.py --help` prints).
`protocol.json` records every argument after the defaults are resolved, with `--output-dir` and `--config-file` only as
their base names (`output_directory_name` and `config_file_name`; `protocol_arguments`), so the record of each run can
be checked against this table.

| option | value for the runs | default |
|---|---|---|
| `--config-file` | not given: `neat-config-update-rules` | `neat-config-update-rules` of the repository (`DEFAULT_CONFIG_FILE`) |
| `--population-size` | 60 | not set: `pop_size` of the NEAT config, which is 60 |
| `--generations` | not given: 40 | 40 |
| `--rules-per-search` | 2400 | not set: population size times `--generations`, 60 × 40 = 2400 |
| `--steps` | 30 | 30 |
| `--long-horizon-steps` | 150 | 150 |
| `--training-families` (alias `--task-families`) | the training families of section 3, in the order of section 5 | `teacher_student_streaming least_squares` |
| `--held-out-families` | the held-out families of section 3, in the order of section 5; the option with an empty list when there is none | `mixture_classification_streaming noisy_regression_full_batch` |
| `--meta-training-problems` (alias `--meta-train-tasks`) | 8 | 8 |
| `--selection-problems` (alias `--selection-tasks`) | 16 | 16 |
| `--held-out-problems` (alias `--held-out-tasks`) | 40 | 40 |
| `--retuning-problems` (alias `--retuning-tasks`) | 8 | 8 |
| `--random-seed` | not given: 0 | 0 |
| `--task-seed` | the task seed of the run (section 5) | `--random-seed` |
| `--search-seed` | equal to `--task-seed` | `--random-seed` |
| `--selection-objective` | `final_validation` | `final_validation` |
| `--search-modes` | `structure_and_constants constants_only` | `structure_and_constants constants_only` |
| `--selection-candidates` | 10 | 10 |
| `--workers` | at least 1; its value is entered in section 8.1 and may differ between runs only as said below | 1 |
| `--scoring-path` | `batched` | `batched` |
| `--output-dir` | not given for a confirmatory run: `artifacts/update_rules/task_seed_<t>_search_seed_<t>` under the root of the run checkout (section 7), from which every run is started; for a pilot run `artifacts/update_rules_pilot/task_seed_<t>_search_seed_<t>` (section 5) | `artifacts/update_rules/task_seed_<t>_search_seed_<s>` under the working directory |
| `--overwrite-output-dir` | not given, except for a rerun of section 7 | not given |

`--scoring-path` is not in `ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL` of the summary script, so it defines the
protocol: the script refuses runs that differ in it unless `--allow-differing-arguments` is given. Its help text says
that the two scoring paths gave bit-identical scores with torch 2.15.0 on a CPU with AVX512, but that PyTorch does not
promise that its scalar and vector kernels round alike.

Problem counts per set (`draw_problem_sets`; family `f` of a set is drawn from the seed of the set plus
`FAMILY_SEED_OFFSETS[f]`):

| problem set | families | problems per family | seed of the set |
|---|---|---|---|
| meta-training | training families | 8 | 1000 + task seed |
| selection | training families | 16 | 500000 + task seed |
| held-out | training families and held-out families | 40 | 2000000 + task seed |
| retuning | held-out families | 8 | 3000000 + task seed |

The problem seeds of different task seeds, problem sets and families never coincide. The bases of the four sets are
1000, 500000, 2000000 and 3000000 (`SEED_BASE_BY_PROBLEM_SET`) and a task seed lies between 0 and 498999
(`LARGEST_TASK_SEED`), so the seeds of one family lie between 1000 and 3498999 in four ranges that do not overlap. The
offsets of the families are multiples of 10000019 (`FAMILY_SEED_OFFSETS`), more than that span.
`test_the_seed_ranges_of_all_problem_sets_and_families_are_disjoint` checks the ranges. For this document the 20000
problem seeds of task seeds 0 to 999 (4 sets, 5 families) were computed from these constants: no two coincide.

NEAT config: `neat-config-update-rules`. At the parent of the commit that adds this document its SHA-256 is
`f101b8e46304bb31d75ce25db7145ae8f8453f2661173531150fc3f3fae78f07`, `pop_size` is 60 and `compatibility_threshold` is
inf, so every genome is in one species. `protocol.json` records the SHA-256 and the text of the config that a run used
(`code.config_file_sha256` and `code.config_text`). `--config-file` is recorded only by its base name
(`config_file_name`), which does not define the protocol, so the copy of section 6 compares `code.config_file_sha256`
with the SHA-256 of `neat-config-update-rules` at the commit of the runs (`CONFIG_FILE`, read with `git cat-file`) and
excludes a run with another config (section 7).

**Commit of the runs.** All pilot and confirmatory runs use one commit, the commit of the runs: the commit that adds
`results/benchmark/check_problem_families.json` and fills in the outcome of the family rule (sections 3 and 8.1). It
changes no file that a run, the gate, the driver, the copy or the summary script reads:
`git diff --stat <parent of the commit that adds this document> <commit of the runs>` lists only files under `docs/`
and `results/`. So the runs use the code described here, unless a fix of section 5 changes it (section 8.2). The
commit of the runs is `35d7cab7a61b20a7ee2e1fd5c49f2d0677cf15e2` (section 8.1).

Before the first pilot run, these checks are made at the commit of the runs, in the run checkout (section 7), and
their results are entered in section 8.1:

- the `git diff --stat` above lists only files under `docs/` and `results/`;
- `python evolve_update_rules.py --help` prints the 22 options of the table above;
- the whole-run check of `--workers` below is made again, and `python -I scripts/copy_run_files.py run` accepts each
  of its runs (exit status 0), with the commit of the runs, the expected environment below, the expected arguments of
  the command of the check and the run checkout and the results checkout as `--run-checkout` and
  `--results-checkout`; each run is copied to a destination of its own outside both checkouts, since the runs have
  the same task seed and search seed.

If one of the first two checks fails, or the copy refuses or excludes a run of the third, no pilot run starts until
the cause is removed; the change is listed in section 8.2. If the runs of the whole-run check differ in more than it
allows, every pilot and confirmatory run uses the same `--workers` (below). The expected arguments of the third check,
as `protocol.json` records the arguments of its command:

```
{"population_size": 12, "rules_per_search": 24, "steps": 5, "long_horizon_steps": 8,
 "training_families": ["teacher_student_streaming", "least_squares"],
 "held_out_families": ["mixture_classification_streaming", "noisy_regression_full_batch"],
 "meta_training_problems": 1, "selection_problems": 1, "held_out_problems": 2, "retuning_problems": 1,
 "selection_objective": "final_validation", "search_modes": ["structure_and_constants", "constants_only"],
 "selection_candidates": 4, "scoring_path": "batched"}
```

**Environment.** `protocol.json` records under `environment` (`environment_description`) the versions `python`,
`torch`, `numpy`, `scipy` and `neat_python`, the `platform`, the commit of the installed neat-python
(`neat_python_commit`, the `vcs_info.commit_id` of its `direct_url.json`), the CPU capability of torch
(`torch_cpu_capability`), the BLAS, LAPACK, MKL and MKL-DNN of torch (`torch_blas_info`, `torch_lapack_info`,
`torch_mkl_version` and `torch_mkldnn_version`), the BLAS of NumPy (`numpy_blas_name` and `numpy_blas_version`), the
values of the environment variables that choose instruction sets (`instruction_set_variables`: `ATEN_CPU_CAPABILITY`,
`MKL_CBWR`, `MKL_ENABLE_INSTRUCTIONS`, `ONEDNN_MAX_CPU_ISA`, `NPY_DISABLE_CPU_FEATURES`, `NPY_ENABLE_CPU_FEATURES` and
`OPENBLAS_CORETYPE`) and thread counts (`thread_count_variables`: `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and
`OPENBLAS_NUM_THREADS`), the model name of the CPU (`cpu_model`) and its instruction-set flags of the families of
`CPU_FLAG_PREFIXES` (`cpu_instruction_set_flags`). An entry that is missing, unset or would hold a path is null.

The runs use the environment in which this document was written. The copy of section 6 compares the versions of
`LIBRARY_NAMES` and the build entries (`BUILD_ENTRIES`: `neat_python_commit`, `torch_blas_info`, `torch_lapack_info`,
`torch_mkl_version`, `torch_mkldnn_version`, `numpy_blas_name`, `numpy_blas_version` and `instruction_set_variables`)
with these values, read from the `protocol.json` of the run of section 3 and of the two runs of the whole-run check
below, made at the parent of the commit that adds this document; all three record the same values. This JSON object
is the expected environment of the runs and of the gate (`--expected-environment` of `scripts/copy_run_files.py`,
`expected_environment` of the driver):

```
{"python": "3.12.3", "torch": "2.15.0+cpu", "numpy": "1.26.4", "scipy": "1.17.1", "neat_python": "0.93",
 "neat_python_commit": "37bc8bb73fd6153a115001c2646f9f02bac3ad81",
 "torch_blas_info": "mkl", "torch_lapack_info": "mkl",
 "torch_mkl_version": "Intel(R) oneAPI Math Kernel Library Version 2024.2-Product Build 20240605 for Intel(R) 64 architecture applications",
 "torch_mkldnn_version": "Intel(R) MKL-DNN v3.13.3 (Git Hash b38f97eb6f2173513112f15a0481750b8a66e901)",
 "numpy_blas_name": "openblas64", "numpy_blas_version": "0.3.23.dev",
 "instruction_set_variables": {"ATEN_CPU_CAPABILITY": null, "MKL_CBWR": null, "MKL_ENABLE_INSTRUCTIONS": null,
  "ONEDNN_MAX_CPU_ISA": null, "NPY_DISABLE_CPU_FEATURES": null, "NPY_ENABLE_CPU_FEATURES": null,
  "OPENBLAS_CORETYPE": null}}
```

The same three runs record `torch_cpu_capability` AVX512, `cpu_model` "Intel(R) Xeon(R) Processor", flags that
include `avx512f` and every thread-count variable unset (null). The copy does not compare these entries, nor the
platform (section 7). `constraints-py312-cpu.txt` was written by `pip freeze` with Python 3.12.3 on Linux x86-64 with
the CPU build of torch on 25 December 2026; on 26 December 2026 the pins of mlflow, pandas and the 49 packages that
only they pulled in were removed with the TorchScript pipeline. It pins torch 2.15.0+cpu, numpy 1.26.4 and scipy
1.17.1. `requirements.txt` installs neat-python from commit `37bc8bb73fd6153a115001c2646f9f02bac3ad81` of its
repository and requires numpy 1.23 or later and torch below 2.16. The summary script compares the versions of
`LIBRARY_NAMES` and the entries of `ENVIRONMENT_ENTRIES_COMPARED` (the build entries, `torch_cpu_capability` and
`cpu_instruction_set_flags`) as part of the code version and lists the platform and the entries of
`ENVIRONMENT_ENTRIES_LISTED` (`cpu_model` and `thread_count_variables`) without comparing them (section 6).

`protocol.json` records the neat-python commit of every run (`neat_python_commit`), and the copy compares it with the
value above as soon as a run has finished, so no separate check of `direct_url.json` is made: it would read the same
entry of the same file. `code.source_file_sha256` covers only files of the repository (`loaded_source_files`), not
the files of the installed libraries; the driver watches those (section 7).

No environment variable is set for the runs: the driver adds the variables of the `environment` of its configuration,
an empty object for the pilot and the confirmatory runs, to its own environment, and a run inherits the result. The
driver sets `PYTHONDONTWRITEBYTECODE=1` only for its check whether a run has finished (`run_is_finished`) and
`GIT_TERMINAL_PROMPT=0` only for its push, and `scripts/copy_run_files.py` removes `GZIP` from the environment of
gzip. The gate and the checks of this section set no variable. `instruction_set_variables` and
`thread_count_variables` record the variables that choose instruction sets and thread counts as a run found them;
the expected environment above expects every instruction-set variable to be unset.

`--workers` may differ between runs only if the scores do not depend on it. What the code and its tests show:

- `RuleEvaluator` scores rules in a pool of worker processes started with "spawn" when `--workers` is above 1 and
  more than one new rule is to be scored; otherwise it scores them in the main process. Every process scores with one
  intra-op thread (`_initialize_worker`; `score_rule` runs inside `one_intra_op_thread`). A process scores a rule on
  every problem of its evaluator, so with `--scoring-path batched` the problems that are trained together
  (`run_rule_on_problems`) do not depend on the number of workers.
- `score_rule` draws no random numbers, and the training batch of a step is fixed by the step
  (`EvaluationProblem.training_batch`). So neither a score nor the random draws of the searches in the main process
  depend on the number of workers. The module docstring of `update_rule_evaluation.py` says so: "a rule's score does
  not depend on the worker that computed it".
- `test_worker_processes_give_the_scores_of_a_single_process` (`tests/test_update_rule_evaluation.py`) checks that
  four seed rules on one problem of each of `teacher_student_streaming` and `least_squares` at 5 steps get exactly the
  same scores, field by field, with 1 and with 2 workers, on the default scoring path `batched`.
  `test_two_workers_give_the_scores_of_one_on_the_batched_path` (`tests/test_update_rule_batched_scoring.py`) checks
  the same for three seed rules and rules that diverge on some problems only, on two problems of each of the five
  families at 10 steps.
- The summary script does not compare `workers` (`ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL`: "it does not change a
  result"). `test_runs_may_differ_in_the_arguments_that_do_not_define_the_protocol` checks that it combines runs that
  differ in it.
- No test of the repository compares whole runs made with different `--workers`. For this document a small run that
  reaches every stage (the arguments of `SMALL_UPDATE_RULE_RUN_ARGUMENTS` in `tests/conftest.py`: task seed and search
  seed 3, scoring path `batched`) was made at the parent of the commit that adds this document, in a detached worktree
  with no changed tracked file and no untracked file, once with `--workers 1` and once with `--workers 2`. The two runs
  passed the whole-run check below. Their `summary.json` differed in 11 wall-clock times. That check is not part of
  the repository.

The whole-run check: from the root of the run checkout (section 7), the first command is run once and the second
once for each value w above 1 that a pilot or confirmatory run will give to `--workers` (section 8.1):

```
python evolve_update_rules.py --population-size 12 --generations 2 --steps 5 --long-horizon-steps 8 \
    --meta-training-problems 1 --selection-problems 1 --held-out-problems 2 --retuning-problems 1 \
    --selection-candidates 4 --random-seed 3 --workers 1 --output-dir artifacts/workers_check/workers_1
python evolve_update_rules.py --population-size 12 --generations 2 --steps 5 --long-horizon-steps 8 \
    --meta-training-problems 1 --selection-problems 1 --held-out-problems 2 --retuning-problems 1 \
    --selection-candidates 4 --random-seed 3 --workers <w> --output-dir artifacts/workers_check/workers_<w>
```

The check passes when each run with w workers differs from the run with 1 worker only here: the parsed
`protocol.json` in `arguments.workers` and `arguments.output_directory_name`; the parsed `summary.json` in
`protocol.arguments.workers`, `protocol.arguments.output_directory_name` and values under keys named `seconds`.
`selection.json` must be equal byte for byte, and so must the decompressed content of
`per_problem_log_ratios.json.gz` (the compressed files differ in the time of writing that gzip stores in their
header).

So, at the parent of the commit that adds this document, `--workers` may differ between runs. The whole-run check is
made again at the commit of the runs before the pilot. Until it has passed there, and if it fails, every pilot and
confirmatory run uses the same `--workers`.

## 5. Runs

- Confirmatory runs: task seeds 80 to 99 (20 task seeds), one run each, with the search seed equal to the task seed.
  The number of runs is fixed now. It was chosen as a compromise between the time of the runs and what the sign test
  can show; no target power was set. 20 runs as long as the full-size run of older code below (1921 seconds) take
  about 10.7 hours; if batched scoring makes a full-size run 1.56 times as fast as it made the smaller run below, they
  take about 6.8 hours. Both are estimates; the pilot measures the wall time of a run (section 8.1). With 20 task seeds
  a claim needs 15 task seeds below zero in every training family, which happens in one family with a probability of
  0.80 when each task seed is below zero with a probability of 0.8 (section 2). With one run per task seed, the value
  of a task seed is the number of its run. The output directory of a confirmatory run is the default,
  `artifacts/update_rules/task_seed_<t>_search_seed_<t>` (`resolve_arguments`).
- Pilot: task seeds 70 to 72, with the search seed equal to the task seed, the configuration of section 4 and the
  commit of the runs. The three pilot runs are made before the first confirmatory run starts. A pilot run gets
  `--output-dir artifacts/update_rules_pilot/task_seed_<t>_search_seed_<t>` from the driver (below), so its directory
  is not among those of the confirmatory runs; the output directory does not define the protocol
  (`output_directory_name` in `ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL`). The pilot checks that every stage
  completes (the run writes all five files of `RUN_FILE_NAMES`) and measures the wall time of each stage and in total
  (`summary.json["seconds"]`: `seed_rule_tuning`, `random_search`, `evolution_evolved`, `evolution_constants_only`,
  `selection`, `held_out_comparison`, `retuned_comparison` and `total`). The wall times are entered in section 8.1.
  The pilot enters no claim and no table, and its directories are never given to the summary script. The files of
  each pilot run are copied and committed as those of a confirmatory run are (section 6), under
  `results/update_rules/pilot/task_seed_<t>_search_seed_<t>/`. The results document gives the result of the primary
  analysis of each pilot run alone (`primary_analysis` in its `summary.json`) under a heading that says that these
  results enter no claim and no table.
- A pilot run that stops follows the rules of section 7. A pilot run that finished without a rule (no `evolved` rule,
  a claim that is not available or a failed selection) is a result of the pilot and no reason for a fix. If a pilot
  task seed is without a rule by its stops at the commit of the runs (`LARGEST_STOPS_OF_KIND_A` stops of kind (a) or
  `LARGEST_STOPS_OF_KIND_B` of kind (b), exclusions included; section 7), the driver goes on with the next pilot task
  seeds (it makes the attempts of each task seed in turn); once it has ended, the cause is fixed in a new commit, which
  becomes the commit of the runs. A cause that a person finds after an exit status 1, 2, 3, 4 or 6 of the driver or
  after its end by an interrupt (section 7), and that only a change of a file of the commit of the runs can remove, is
  fixed in the same way once the driver has stopped. This holds for the driver of the confirmatory runs too while their
  ledger (`results/update_rules/runs_ledger.jsonl`) holds no entry (section 7). No check or run at the new commit starts
  while a process of `evolve_update_rules.py` runs in an earlier run checkout; a person checks this, since the driver
  looks for one only in its own run checkout (section 7). At most two fixes are made: if the cause cannot be found or
  fixed, or if a third fix would be needed, no confirmatory run starts and this document is revised (section 8.2). A fix
  is a deviation: its entry in section 8.2 names the fix and lists the files outside `docs/` and `results/` that
  `git diff --stat` shows from the parent of the commit that adds this document to the new commit. At the new commit the
  first check of section 4 may list those files besides files under `docs/` and `results/`; the other checks are made
  again and entered in section 8.1. The runs then use a new run checkout at the new commit (section 7) and a
  configuration of the driver with the new commit as `git_commit` and `results/update_rules/pilot_after_fix_<m>` as
  `results_root`, with m = 1 for the first fix and m = 2 for the second; the ledger stays
  `results/update_rules/pilot_ledger.jsonl`. The earlier run checkout is kept with its logs and copies; it is used again
  only when an attempt of its commit has no end, by the driver of its commit (section 7). The driver numbers the
  attempts of a task seed over every entry of the stage in the ledger and counts its stops over the attempts at
  `git_commit` alone, so the log numbers k go on from the last k of the earlier pilot, the stops of the pilot task seeds
  are counted anew and the copies of stopped runs in the new run checkout are numbered from n = 1 (section 7). The whole
  pilot is made again in the new run checkout, and its files are committed under
  `results/update_rules/pilot_after_fix_<m>/task_seed_<t>_search_seed_<t>/`; the files of the earlier pilot runs stay
  committed. The gate is not run again: its outcome stands, and the entry in section 8.2 says whether the fix changed a
  file that the gate loaded (`code.source_file_sha256` of the gate output).
- The pilot cannot change the number of confirmatory runs or any other part of the configuration. A change of any
  kind after this document is a deviation (section 8.2). Its entry says which results had been read when the change
  was decided: the gate output, the per-run results of the pilot or those of any confirmatory run.
- Task seeds 60 and 61 (the gate), 70 to 72 (the pilot) and 40 (the cost estimate) are never run as confirmatory runs;
  the driver refuses them in a configuration of the confirmatory runs (`TASK_SEEDS_OF_OTHER_STAGES`). The gate draws
  the problems that a run with its task seed and the gate's families as training families would draw (step 1 of the
  module docstring of `scripts/check_problem_families.py`).

**Why task seeds 80 to 99.** The confirmatory runs, the pilot and the gate use task seeds whose problems no earlier run
drew. Before this document, and after every other run made for it, a search found these task seeds. It read the
command logs of this work and the scripts of its reviews and of the corrections that followed them. It also read
every `protocol.json`, `summary.json`, gate output, output of `scripts/evaluate_latent_guidance.py` and run log on the
work machine, with the copies of runs and the temporary directories of the tests:

- runs of the search that drew the problems of task seeds 0 to 8, 10 to 12, 20 to 25, 31, 38, 41, 43, 47, 53, 101 to
  104, 150 to 153, 190, 191 and 498999. The search took the task seed whose problems a run drew from the problem seeds
  of its record (`problem_sets` in `protocol.json`; the problem seeds in the `summary.json` of older code), not from the
  task seed that the record names. One review run at task seed 31 drew its held-out problems from the problem seeds of
  task seed 38, which its record does not show; the search found this in the script of the review. Copies of runs with
  a changed task seed, made by tests of the summary script and by reviews, name task seeds 2, 3 and 11 to 16. One
  review raised the task seeds and search seeds of its small test runs by 100 before each run and then wrote the
  original ones back, so the records of the runs at 101 to 104 name task seeds 1 to 4. All runs were smaller than the
  configuration of section 4 except one run of older code at task seed 0 (commit `728ac3a`), which had the problem
  counts, steps and budget of section 4; its wall times are given below. The results of the README came from runs with
  random seeds 0, 1 and 2 at commit `57d8c65`, which drew only problems of `RegressionTask` from the problem seeds 1000
  and 2000000 plus the random seed. `update_rule_problems.py` gives these as the problems of its family
  `noisy_regression_full_batch`, whose problem seeds have no offset, so these runs drew problems of task seeds 0 to 2.
  The record of run 0 (`docs/audit-2026-12/baseline_run0/summary.json`) gives 40 generations, 8 meta-training and 40
  held-out problems and 30 and 150 steps. No record gives the arguments of runs 1 and 2; the README gives the same
  sizes for all three runs. These runs had no selection or retuning problems, no random search and no constants-only
  search, so they were smaller than the configuration of section 4. The example run of the README uses task seed 0;
- runs of the gate at task seeds 7, 40, 41, 150, 151, 152 and 154, each with fewer held-out problems than the gate of
  section 3;
- runs of `scripts/evaluate_latent_guidance.py` at random seeds 0 to 4 and 4294967295 and of
  `scripts/time_rule_evaluation.py` at its default task seed 0. The first draws the meta-training and the selection
  problems of the task seed equal to its `--random-seed` (`META_TRAIN_SEED_BASE` and `SELECTION_SEED_BASE` of
  `evolve_update_rules.py`), and the problem seeds of random seed 4294967295 lie above those of every task seed; the
  second draws the meta-training problems of its `--task-seed`;
- scripts and commands, written for the reviews and the corrections, that call `draw_problem_sets`,
  `make_problem_suite` or `make_problems` themselves. They drew problems of task seeds 0 to 5, 7, 10 to 12, 17, 20 to
  49, 100 to 199, 3242, 99000, 277002, 388002 and 498999 and problems from seeds of no problem set of a task seed, such
  as the problem seeds of `make_problem_suite` below 1000. Task seeds 17, 26 to 30, 32 to 37, 39, 42, 44 to 46, 48 and
  49 were drawn only by two of these scripts, which computed the digests of the problems and scored no rule. Task seed
  99000 was drawn only by one command of the corrections: it drew the first meta-training problem of each family to
  print the model of that problem and scored no rule;
- the test suite, which scores rules on problems of task seeds 0, 1, 2, 3, 4, 7 and 40 and draws problems of task seed
  41 without scoring a rule. A test of `scripts/evaluate_latent_guidance.py` draws problems at its largest random seed
  (`largest_random_seed`), whose problem seeds lie above those of every task seed. No test draws a problem of task
  seeds 60, 61, 70 to 72 or 80 to 99: `test_an_existing_output_file_is_refused` calls the gate with its default task
  seeds 60 and 61 and is refused before any problem is drawn, and a test of the driver gives it a configuration of the
  confirmatory runs with task seed 60, which it refuses (`TASK_SEEDS_OF_OTHER_STAGES`). The tests and the reviews of
  the driver and of the copy also run a fake `evolve_update_rules.py` or write made-up gate outputs under other task
  seeds; these draw no problem. For this document the gate was also called as `test_an_existing_output_file_is_refused`
  calls it, outside the test suite and with `code_state`, `draw_problem_sets` and `RuleEvaluator` replaced by functions
  that raise an exception; the gate refused the call, as in the test, before any of them was called. A review of this
  document gave the two configurations of the driver below (task seeds 70 to 72 and 80 to 99) and variants of them only
  to the checks `configuration_refusals` and `expected_values_refusals` of the driver, which start no run. One variant
  was a configuration of the confirmatory runs with task seed 60 in place of 80; the driver refuses it
  (`TASK_SEEDS_OF_OTHER_STAGES`).

No run, script, command or test that the search found drew the problems of task seeds 60, 61, 70 to 72 or 80 to 99.
The search covered the files of the work machine and the command logs of this work, so it cannot rule out a run that
left neither. The smaller runs of the search at task seeds 20 to 25, 31 and 41 scored rules on the first problems of a
full-size run at the same task seed (section 3), which is why the earlier plan, whose confirmatory runs started at
task seed 20, was given up.

Wall time measured before this document: the full-size run of older code (commit `728ac3a`, before batched scoring and
before `protocol.json`), task seed 0, `--workers 3`, took 1921 seconds: seed-rule tuning 45, random search 486,
structure search 278, constants-only search 100, selection 34, held-out comparison 310 and retuned comparison 667
seconds. Batched scoring, added in commit `e275bb8`, was timed with a smaller run made once on each scoring path while
other processes ran on the machine (the commit message reports it): task seed 0, 2 generations (120 rules per search),
the problem counts and steps of section 4 and `--workers 1`. The run took 364 seconds on the batched path and 567
seconds on the per-problem path, 1.56 times as long; by stage the factor was 1.45 to 1.66. The two runs wrote the same
`selection.json` byte for byte and the same decompressed content of `per_problem_log_ratios.json.gz`. The factor was not
measured on a full-size run, so it does not give the wall time of one; the pilot measures that (section 8.1). The work
machine has 4 CPUs and 15.7 GiB of memory.

**The driver.** The pilot and the confirmatory runs are made by `scripts/drive_update_rule_runs.py` of the run
checkout, one configuration per stage, started as `python scripts/drive_update_rule_runs.py <configuration>`. The
configuration is a JSON object with the keys of `CONFIGURATION_KEYS`:

| key | pilot | confirmatory runs |
|---|---|---|
| `stage` | `pilot` | `confirmatory` |
| `task_seeds` | [70, 71, 72] | [80, 81, ..., 99], the 20 task seeds in their order |
| `run_arguments` | the arguments of the command below after `--task-seed <t> --search-seed <t>`, a list of strings | the same |
| `output_root` | `artifacts/update_rules_pilot` | `artifacts/update_rules` (`DEFAULT_OUTPUT_ROOT`) |
| `pass_output_dir` | true | false |
| `stopped_root` | `artifacts/update_rules_stopped` | `artifacts/update_rules_stopped` |
| `log_root` | `artifacts/update_rules_logs` | `artifacts/update_rules_logs` |
| `ledger` | `results/update_rules/pilot_ledger.jsonl` | `results/update_rules/runs_ledger.jsonl` |
| `results_root` | `results/update_rules/pilot`; after a fix `results/update_rules/pilot_after_fix_<m>` | `results/update_rules/runs` |
| `git_commit` | the commit of the runs | the commit of the runs |
| `push` | true | true |
| `push_target` | the refspec that pushes the branch of the results checkout to its remote `origin` | the same |
| `commit_trailer` | the attribution lines that every commit of this work carries | the same |
| `environment` | {} | {} |
| `expected_environment` | the expected environment of section 4 | the same |
| `expected_arguments` | the JSON object below | the same |
| `watched_directories` | the site-packages directory of the interpreter of the runs | the same |
| `runs_checkout`, `results_checkout`, `python_executable` and `publish_script` | the run checkout, the results checkout, the interpreter of the runs and `scripts/copy_run_files.py` of the run checkout | the same |

The configuration files are not committed, since they hold paths of the work machine. The expected arguments, as
`protocol.json` records the arguments that define the protocol (every argument but those of
`ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL`):

```
{"population_size": 60, "rules_per_search": 2400, "steps": 30, "long_horizon_steps": 150,
 "training_families": [<training families of section 3>], "held_out_families": [<held-out families of section 3>],
 "meta_training_problems": 8, "selection_problems": 16, "held_out_problems": 40, "retuning_problems": 8,
 "selection_objective": "final_validation", "search_modes": ["structure_and_constants", "constants_only"],
 "selection_candidates": 10, "scoring_path": "batched"}
```

The command of attempt k of the run of task seed t, which the driver starts in the root of the run checkout, with
every value that defines the protocol given:

```
python evolve_update_rules.py --task-seed <t> --search-seed <t> \
    --population-size 60 --rules-per-search 2400 --steps 30 --long-horizon-steps 150 \
    --training-families <training families of section 3> --held-out-families <held-out families of section 3> \
    --meta-training-problems 8 --selection-problems 16 --held-out-problems 40 --retuning-problems 8 \
    --selection-objective final_validation --search-modes structure_and_constants constants_only \
    --selection-candidates 10 --workers <w> --scoring-path batched
```

The driver adds `--output-dir artifacts/update_rules_pilot/task_seed_<t>_search_seed_<t>` for a pilot run and
`--overwrite-output-dir` for a rerun: an attempt after an attempt at `git_commit` whose run started. The run arguments
may hold no option that the driver sets (`OPTIONS_SET_BY_THE_DRIVER`) or an abbreviation of one. The standard output
and the standard error of the attempt go together to its log,
`artifacts/update_rules_logs/task_seed_<t>_search_seed_<t>_<k>.log`. The attempts of a task seed are numbered from
k = 1 over every entry of its stage in the ledger, an attempt whose process never started included (section 7). The
task seeds of the pilot and of the confirmatory runs differ, so their logs have different names.

For this document the driver made a stage `confirmatory` of two small runs at task seeds 190 and 191 (the arguments
of `SMALL_UPDATE_RULE_RUN_ARGUMENTS` with `--workers 2`) at the parent of the commit that adds this document, with
the site-packages directory of the interpreter as the watched directory and a scratch repository as the results
checkout. Both runs finished and were copied, committed with their ledger entries and pushed; the ledger and the
commits held no path of the work machine. Their copies were restored as section 6 says, and the summary script
combined the restored runs with `--expected-task-seeds 190 191`.

On the command line the training families stand in the order of `DEFAULT_TRAINING_FAMILIES` and the held-out families
in the order of `DEFAULT_HELD_OUT_FAMILIES`; where section 3 adds `noisy_regression_streaming`, it stands last. The
summary script compares these lists in their order (`differing_entries`): runs that list the training families in
another order have different primary analyses and are refused whatever the flags (`check_runs`). The copy of section
6 compares them in their order too. The gate lists the eligible families in the order of its `--families`
(`eligible_families`), by default the order of `PROBLEM_FAMILIES`, which puts `noisy_regression_full_batch` before
`mixture_classification_streaming`.

## 6. Analysis

The commands below are run after the last confirmatory run has ended and the last commit of the confirmatory runs has
been pushed (section 7), from the root of the run checkout, so with the code of the commit of the runs. They read only
committed files: for each confirmatory task seed t whose run has a committed copy in
`results/update_rules/runs/task_seed_<t>_search_seed_<t>/` of the results checkout (by the driver or by hand,
section 7), the files of its run are first restored from that copy into `artifacts/update_rules_analysis/` of the run
checkout, with one command per task seed:

```
python -I scripts/copy_run_files.py restore \
    <results checkout>/results/update_rules/runs/task_seed_<t>_search_seed_<t> \
    artifacts/update_rules_analysis/task_seed_<t>_search_seed_<t>
```

The restore checks every committed file of the copy against `manifest.json` (its SHA-256 and its size), decompresses
`protocol.json.gz`, `selection.json.gz` and `summary.json.gz`, copies `per_problem_log_ratios.json.gz` and checks
each restored file in which the copy replaced no string against the SHA-256 and the size of the original that
`manifest.json` gives. It writes the files to a directory beside the run directory, which it then renames. It
refuses the restore (exit status 2) and writes nothing when the copy holds no `manifest.json` that can be read or one
that is not the manifest of a copy of a run, when it holds a file that `manifest.json` does not list, when a file that
it lists is missing, differs from `manifest.json` or does not decompress and when the run directory exists. For each
file whose copy replaced strings it prints their key paths: the restored file holds the replacements, not the strings
of the run. So the analysis rests only on committed files: anyone can repeat it from the repository, and a loss of the
machine does not touch a run whose files were committed. A copy that the restore refuses gives no run directory: its
task seed is left out of the loop of the first command, which counts it as without a rule. The refusal is listed in
section 8.2.

```
python scripts/summarize_update_rule_runs.py \
    $(for t in 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95 96 97 98 99; do echo artifacts/update_rules_analysis/task_seed_${t}_search_seed_${t}; done) \
    --expected-task-seeds 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95 96 97 98 99 \
    --extract-output results/update_rules/runs.json
python scripts/summarize_update_rule_runs.py --from-extract results/update_rules/runs.json
python scripts/summarize_update_rule_runs.py --from-extract results/update_rules/runs.json --readme-table
```

The loop of the first command names the directory of every confirmatory task seed; a task seed without such a copy (one
that section 7 makes without a rule: by its stops and exclusions or because the confirmatory runs ended) or whose copy
the restore refused is removed from the loop and stays in `--expected-task-seeds`. `--expected-task-seeds` stands after
the run directories, because it takes every argument after it that is not an option. With it the script counts a listed
task seed without a run as without a rule in every claim, family and secondary row, and it refuses a run of a task seed
that the list does not hold. The extract stores the list (`expected_task_seeds`), and the two commands with
`--from-extract` use the stored list. The extract `results/update_rules/runs.json` is then copied to the results
checkout (section 7).

The first command is run without `--allow-differing-arguments` and without `--allow-differing-code`. It is given
`--allow-differing-processors` only when the restored runs record more than one value of `torch_cpu_capability` or
of `cpu_instruction_set_flags`, which only a move of the runs to another machine can cause (section 7). That flag
leaves these two entries (`PROCESSOR_ENTRIES`) out of the code version and lists them; every other entry is still
compared. The extract records the flags (`allowed_differences`), and the commands with `--from-extract` apply the
stored flags. What the script refuses (exit status 2, with the reason):

- a directory that lacks `protocol.json`, `selection.json` or `summary.json` (`read_run`: it is not the directory of a
  finished run);
- a directory whose `summary.json` does not hold the `protocol.json` and the `selection.json` of the directory;
- a run file that is not standard JSON, NaN and infinities included (`read_json`);
- an empty list of runs (`check_runs`);
- a list of `--expected-task-seeds` without an entry, with an entry listed twice or with an entry that is not an
  integer from 0 to 498999 (`checked_expected_task_seeds`), and a run whose task seed the list does not hold;
- two runs with the same task seed, search seed, arguments that define the protocol and code version (one run listed
  twice);
- runs whose primary analyses differ, even with all three flags;
- runs that differ in an argument that defines the protocol: every argument except `task_seed`, `search_seed`,
  `random_seed`, `generations`, `workers`, `overwrite_output_dir`, `output_directory_name` and `config_file_name`
  (`ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL`), so `scoring_path` included;
- runs whose code version differs and runs whose code changed while they ran. The code version is the SHA-256 of
  every source file that a run loaded and of its NEAT config, the library versions of `LIBRARY_NAMES` and the entries
  of `ENVIRONMENT_ENTRIES_COMPARED`; with `--allow-differing-processors` the entries of `PROCESSOR_ENTRIES` are left
  out of it and listed. Commits, changed tracked files, the number of untracked files, the platform and the entries of
  `ENVIRONMENT_ENTRIES_LISTED` (`cpu_model` and `thread_count_variables`) are listed but not compared;
- with `--from-extract`: a file that is not an extract of the script, a stored list of expected task seeds that the
  option would refuse, a given `--expected-task-seeds` that differs from the stored list and an extract whose stored
  analysis differs from the one computed from its runs (`load_extract`).

The script does not refuse too few task seeds. The number of task seeds of the analysis is the number listed, 20. When
only some of them have a run, the report gives the smallest p-values that these runs allow
(`smallest_p_values_with_the_runs`) and says when no claim can hold with them (`_primary_description_lines`). With 20
listed task seeds no claim can hold when fewer than 15 have a restored run.

**Primary analysis**: as in section 2, in the tables "Claims over task seeds" and "By training family over task seeds"
of the report.

**Secondary analyses over task seeds** (`SECONDARY_TABLES`). Each table is one Holm family: the p-values of its rows are
adjusted together. Nothing is adjusted across tables. The values of a row are formed as in the primary analysis
(Hodges-Lehmann estimate per run, mean per task seed, median over task seeds and one-sided sign test in which a task
seed that is equal or without a rule counts as higher). A listed task seed without a run is without a rule in every row.
A row also uses the tests that its run reports separately and gives the number of runs in which one of its two rules was
not valid before held-out scoring. None of these p-values is part of the primary analysis. No secondary analysis has a
level, and no secondary result is called a result that holds: the report gives the one-sided sign-test p-value of each
row and its Holm-adjusted p-value within the table without a decision (`_secondary_lines`), and the results document
presents them as descriptions.

| table | comparison | steps | families | score field |
|---|---|---|---|---|
| `long_horizon` | `evolved` against the best tuned seed and against `constants_only` | 150 | training families | final validation |
| `other_score_fields` | the same | 30 | training families | training area and validation area |
| `held_out_families_as_selected` | the same, with the rules as selected | 30 and 150 | each held-out family | final validation |
| `held_out_families_update_scale_retuned` | the same, after the update scale of every rule is retuned on the retuning problems of the family (`retune_update_scales`) | 30 and 150 | each held-out family | final validation |
| `constants_only_against_the_best_tuned_seed` | `constants_only` against the best tuned seed | 30 | training families | final validation |

**Secondary analyses of each run** (`SECONDARY_ANALYSES_TEXT` in `protocol.json`; `compare_on_held_out` and
`add_holm_adjustment`). Each run compares each of its two evolved rules (`evolved` and `constants_only`) with every
other selected rule: the ten grid-tuned seed rules, the ten results of their random searches and the other evolved rule.
It does so in every family and score field, at both horizons, with the rules as selected and with update scales retuned
on each held-out family. The one-sided p-values of one comparison, candidate, family and score field form one Holm
family. In the comparisons of the rules as selected, the claims over the training families (`claims_over_families`) and
over every tuned seed rule (`every_tuned_seed`) are intersection-union claims; in the comparisons with retuned update
scales the same claims are over the one held-out family (`_compare_with_retuned_update_scales`). The comparisons with
each random-search result are among these tests of single runs; the summary script does not combine them over runs. At
the long horizon the selected rules are checked before held-out scoring (`check_rules_at_horizon`: on the selection
problems for the training families and on the retuning problems for the held-out families). The tests in a family where
the candidate or the other rule failed that check are reported separately (`tests_reported_separately`) and enter no
claim; the separately reported tests of one candidate, family and score field form one Holm family. A candidate that
failed that check in one of the families of its claims makes no claim (`claims_not_made`). At 30 steps a rule whose
selection or retuning failed is only marked. These tests of single runs are not in the extract (`extract_run`). They are
in the `summary.json` of each run, which is committed (below); none of them is read as a result on its own.

**Descriptive tables.** The sections of the report (`render_report`), in their order:

| section | content |
|---|---|
| header | the runs and their task and search seeds, the listed task seeds and those without a run, the commits, the library versions, the platform and the processor (`cpu_model`) of the first run, the differences between the runs that a flag allowed, a line when `--allow-differing-processors` was given and the entries that differ between the runs but are only listed |
| Primary analysis | the candidate, comparators, horizon, families and score field, the text of `COMBINING_RUNS`, the smallest p-values that the number of task seeds allows and the fewest task seeds with which a claim can hold |
| Claims over task seeds | per claim the sign-test p-value of each family, the claim p-value, the Holm-adjusted p-value, whether it holds and the numbers of task seeds and runs |
| By training family over task seeds | per claim and family the median and its interval with the achieved confidence, the counts lower, higher, equal and without a rule, the sign-test p-value, the numbers of task seeds and runs, the failure counts of the held-out problems behind the numbers (summed over the runs whose number enters the value of a task seed) and the runs whose comparator was not valid on the selection problems |
| Per run | per run, claim and family the Hodges-Lehmann estimate, the number used for the task seed ("not used" when the task seed is without a rule because another of its runs has no number), the problems on which the candidate is lower, higher or equal, the problems on which each rule diverged or ended above its initial validation loss, the two discordant counts and notes |
| Secondary comparisons | the five tables above |
| Runs | per run: the best tuned seed and the problems on which it was chosen; for each of the two evolutions, whether its rule is structurally new, its complexity and the number of rules run of its budget; the Holm-adjusted p-values of the two claims of the run alone (signed-rank tests over its problems); the rules with no candidate valid on the selection problems and whether the code changed during the run (`runs_table`) |
| Rules of the evolutions | the rules of the two evolutions of each run |

**Run files.** As soon as a confirmatory run has finished (section 7), the driver copies its files with
`scripts/copy_run_files.py run` to `results/update_rules/runs/task_seed_<t>_search_seed_<t>/` of the results checkout
and commits the copy in the same commit as the end entry of the attempt in the ledger. The copy holds
`protocol.json.gz`, `selection.json.gz` and `summary.json.gz` (the files of the run compressed with
`gzip --no-name --best`, without the options that the environment variable `GZIP` would add), the run's
`per_problem_log_ratios.json.gz` and `manifest.json`. `rules.pkl` is not committed: it is a pickle file, and
`summary.json` gives each evolved rule as text (`evolutions`).

Before the copy, each file is checked for absolute paths and for names of untracked files (the check of this
section). The check lists every string of the parsed file, keys included, that begins with `/`, that holds the
absolute path of the run checkout, of the results checkout or of the home directory or that holds an entry of
`code.git_untracked_files` or `code_at_end.git_untracked_files` as a whole name: with no letter, digit, `.`, `_` or
`-` (`NAME_CHARACTER`) directly before or after it, so that the name x is found in max(x, y) but not in max_x, x-ray
or x.orig. In a listed string, the names of untracked files are replaced in one pass that tries longer names first,
each by `untracked file <k>`, where k is the position of the name in the sorted list of the names of both lists (1,
2, ...), so that no name is replaced inside another name or inside a replacement. Then each absolute path is replaced
by its last component (`os.path.basename` of the path without a trailing `/`), as
`results/graph_vae/encoder_comparison_98ed5a2/README.md` describes for `arguments.output_dir`. An absolute path
(`ABSOLUTE_PATH`) starts with a `/` at the start of the string or after any character other than a letter, a digit,
`.`, `_` or `-` (a whitespace character or `=`, for example) and ends before the next whitespace character, `"` or
`'` or at the end of the string. A path that is the home directory, alone or followed by a rest that holds no `/` and
begins with a character that is not a `NAME_CHARACTER` (a parenthesis or a colon, for example), is replaced by `~` and
that rest instead, so that the user name, the last component of the home directory, is not committed. A path below
the home directory is replaced by its last component, as every other path is.

A replacement that makes two keys of one object equal is refused, since the written file would lose an entry. A file
with a replacement is written from the parsed file as the run writes it (`WRITE_OPTIONS`):
`json.dumps(value, indent=1, allow_nan=False)` for `protocol.json`, `selection.json` and `summary.json` (`write_json`)
and `json.dumps(value, separators=(",", ":"), allow_nan=False)` for the content of `per_problem_log_ratios.json.gz`
(`run`); it is then compressed with `gzip --no-name --best`. Written so without a replacement, the files of the two
runs of the `--workers` check of section 4 keep their bytes. A file without a replacement is committed as the
compressed original (the three JSON files) or as the file of the run (`per_problem_log_ratios.json.gz`). The copy is
then checked again with the paths and names of the first check, leaving out the texts `untracked file <k>` that the
replacement wrote (`REPLACED_NAME`). It is refused (exit status 2) when that check still lists a string or when a
string holds an absolute path that names a file or a directory (`NAMED_ABSOLUTE_PATH`), so that no absolute path of
the work machine is committed. A refused copy writes nothing. A person then makes the copy by hand as
`committed_copy` makes it, with one more replacement for each string that the check still lists, written and
compressed as above. Its `manifest.json` has every key that `copy_run_files.py run` writes (`run`, `git_commit`,
`gzip`, `files` and `files_of_the_run_not_committed`; for each of the four files `original`, `original_sha256`,
`original_bytes`, `committed`, `committed_sha256`, `committed_bytes`, `how` and `replaced_strings`). The
`replaced_strings` of each file name every string replaced in it, those replaced by hand included, by its `key_path`
and by `replaced` (a key or a value).
Before the copy made by hand is committed, `python -I scripts/copy_run_files.py restore` restores it into a directory
outside both checkouts and must end with exit status 0. The copy made by hand is listed in section 8.2 (section 7).
The files of a copy are written to a directory beside the destination, which is then renamed, so that a copy that
fails leaves no destination; a destination that holds the files of the copy already is accepted.

`manifest.json` gives the run, the commit, the gzip version (the first line of `gzip --version`), the files of the
run that are not committed and, for every committed file, the SHA-256 and the size of the original and of the
committed file and the key path of every replaced string as the copy holds it, with whether it was a key or a value
(an empty list when nothing was replaced). The original of `protocol.json.gz`, `selection.json.gz` and
`summary.json.gz` is the uncompressed file of the run, and that of `per_problem_log_ratios.json.gz` is the compressed
file of the run. In the run of section 3 and the two runs of the `--workers` check of section 4, made at the parent of
the commit that adds this document in a detached worktree, no string began with `/` or held the absolute path of a
checkout or of the home directory and the runs recorded no untracked file. `copy_run_files.py run` copied all three
with exit status 0 and replaced no string, and each committed JSON file equaled the output of
`gzip --no-name --best` for the original (gzip 1.12).

**Results.** Every outcome is reported, a failed claim included. The results go into the README's results section of
"Update-Rule Search" and into a results document under `docs/`. The README shows the tables that `--readme-table`
renders from the committed extract `results/update_rules/runs.json` (`COMMITTED_EXTRACT_PATH`) between
`README_TABLE_BEGIN_MARKER` and `README_TABLE_END_MARKER`;
`test_the_readme_table_and_the_committed_extract_exist_together_and_agree` checks that the two agree. The results
document `docs/results_update_rules.md` holds the report that the second command prints, unchanged, followed by the
primary analysis of each pilot run (section 5), every attempt of section 7 as the ledgers record it (for a stop its
kind, the last `LAST_LOG_LINE_COUNT` lines of its log and the copy of the run directory with the names of its files;
for an exclusion its reason and that copy), the processor of every run (`cpu_model` and whether
`cpu_instruction_set_flags` holds `avx512f`, from its `protocol.json`), the key paths of the strings that a copy
replaced and the entries of section 8.

An analysis that this document does not name is marked "not pre-registered" wherever it is reported, and no claim of
section 2 holds or fails by it. When a deviation of section 8.2 changes an analysis, the results document reports the
analysis of this document beside the changed one, and the claims of section 2 hold or fail by the analysis of this
document. When that analysis cannot be computed, the results document says why, and neither claim holds.

The results document reads the outcome of the two claims as follows:

| outcome | what the results document says |
|---|---|
| both claims hold | yes to both questions of section 2, in the sense of section 9 |
| only `lower_than_the_best_tuned_seed` holds | the rule of the structure search ends lower than the best tuned seed in the sense of section 9; the runs do not show that this needs a new structure, since the constants-only search, which keeps the structure of a seed rule, is not shown to end higher (module docstring of `evolve_update_rules.py`: a gain that the controls also reach comes from tuning constants) |
| only `lower_than_constants_only` holds | the rule of the structure search ends lower than the rule of the constants-only search in the sense of section 9; the runs do not show that it ends lower than the best tuned seed |
| neither claim holds | the runs show neither claim; this is not evidence that the rules end equally low |

## 7. Exclusions and reruns

The driver of section 5 applies the rules of this section to the pilot and the confirmatory runs. For the gate, a
person applies the rules of this section for stops and their counts by hand; `copy_run_files.py gate` applies the
exclusion rule of this section to the gate output (section 3).

- Every pilot and confirmatory run is made in a checkout of the repository that serves only the runs, the run checkout
  (`runs_checkout`: a detached git worktree at the commit of the runs). In that checkout no tracked file is changed and
  nothing is committed until the last confirmatory run, reruns included, has ended. This document, the README, the
  results document, the gate output, the ledgers and the run files of section 6 are edited and committed in another
  checkout, the results checkout (`results_checkout`). The driver commits the ledger and the copies of the runs there
  with `git commit --only` and the paths it names, so that changes staged by hand stay out of its commits. While the
  driver runs, nobody merges, rebases or pulls in the results checkout, and a person commits there only with named
  paths. `.gitignore` holds `artifacts/`, so the run directories, the logs and the state files of the driver, the
  copies of stopped runs, the restored runs of section 6 and the runs of the `--workers` check change neither the
  tracked files nor the list of untracked files that a run records (`git ls-files --others --exclude-standard`).
- A run records the state of every tracked file of its checkout at its start and at its end (`git_state`:
  `git status --porcelain --untracked-files=no`) and the SHA-256 of the repository files of the Python modules that
  it loaded and of its NEAT config (`code`). It stops with `update_rule_evaluation.CodeChangedDuringRun`, which names
  the file, in three cases: one of these files has another SHA-256 when a pool of worker processes is to start; a
  `load_neat_config` finds another SHA-256 of the config; or a task of a worker process finds that the worker has
  loaded a repository file with another SHA-256, one written after its pool started or one that the record does not
  list. A commit, an edit of another tracked file, an edit of a recorded file after the last pool of the run started
  (at any time with `--workers 1`) and an edit of the config after its last load only set `code_changed_during_run`
  (`code_differences`, from `code_at_end`). The run does not cover the installed libraries, nor a file or the config
  changed after the run read it and before the record was read (module docstring of `evolve_update_rules.py`, entry
  `code`). The driver covers more: before each attempt it records the state (size, modification time and change time,
  `st_ctime_ns`, which `os.utime` cannot set, unlike the modification time) of every tracked file of the run checkout
  and of every file under `watched_directories` (the site-packages directory of the interpreter of the runs) outside
  `__pycache__` directories, and it compares that state after the attempt. Its end entry names every file that
  changed, appeared or disappeared, as `checkout/<path>` or `watched_<i>/<path>`.
- A run has finished when the attempt wrote `summary.json` (its state after the attempt differs from the one before)
  and `read_run` accepts its directory, whatever the exit status of its process: the directory holds `protocol.json`,
  `selection.json` and `summary.json`, each standard JSON, and `summary.json` holds the other two. A run writes
  `summary.json` last and only then prints its results (`run`). So the files of an earlier run in the directory never
  make an attempt that stopped early look finished. An attempt whose process started and ended without a finished run
  has stopped.
- Every attempt writes its standard output and its standard error to its log (section 5). A stop is of kind (a) when
  the log ends with a Python traceback (`log_ends_with_a_traceback`: with empty lines left out, the log ends with the
  last line `Traceback (most recent call last):` that it holds, then indented lines of the traceback with a line
  `  File ...` among them and then one line of the exception, so that a chained traceback counts by its last part)
  whose exception (`last_exception_name`) is not one of `EXCEPTIONS_OF_STOPS_OF_KIND_B` (`KeyboardInterrupt` and
  `update_rule_evaluation.CodeChangedDuringRun`), the attempt wrote `protocol.json`, the driver did not end the run and
  no file changed during the attempt. Every other stop is of kind (b): for example a stop without a traceback by a
  signal, when the kernel ended the process for want of memory (a Python `MemoryError` leaves a traceback, so that
  stop is of kind (a)), by a restart or by the loss of the machine; a log in which a line follows the line of the
  exception, such as the rest of a message over several lines or a warning; the stop of a run whose code changed
  while it ran (`CodeChangedDuringRun`: the event for which a finished run is excluded, found during the run); a run
  that the driver ended at the time limit; an attempt during which a file changed; and a stop before the run wrote
  `protocol.json`, a refusal of the argument parser or of `resolve_arguments` among them, since no rule is scored
  before the run writes it. Kind (a) is meant for failures that a rerun with the same seeds repeats.
- Every run starts in a session of its own, so that its process group holds its process and its worker processes and
  neither a signal to the terminal of the driver nor the end of the driver stops it. A run whose process has not ended
  `RUN_TIME_LIMIT_SECONDS` (6 hours) after its start, more than ten times the 1921 seconds of the full-size run of
  section 5, is ended by the driver with `SIGTERM` to its process group and with `SIGKILL` to that group when it has
  not ended `KILL_WAIT_SECONDS` (60 seconds) later; its stop is of kind (b). Without that limit a run can wait without
  end with `--workers` above 1: when a worker process is killed (`SIGKILL`), for example by the kernel for want of
  memory, `multiprocessing.Pool.map` in `RuleEvaluator.score_many` does not return. The gate runs under `timeout` with
  the same limit (section 3). The time limit of a run that goes on after its driver stopped is kept by hand. No run is
  ended with an interrupt (`SIGINT`).
- After each stop the driver counts the stops of the task seed by kind, over the end entries of the ledger at the
  commit of the runs (`git_commit`); an exclusion counts as a stop of kind (b). The task seed is without a rule once it
  has `LARGEST_STOPS_OF_KIND_A` (2) stops of kind (a) or `LARGEST_STOPS_OF_KIND_B` (4) stops of kind (b). Otherwise
  the run is made again from scratch, with the same seeds, arguments, code and environment. So a task seed has at most
  five attempts whose process started: after one stop of kind (a) and three of kind (b) it is run once more, and the
  next stop of either kind makes it without a rule. An attempt whose process never started is no stop: its end entry
  has the outcome `not_started`, and the next attempt has the next number. The driver records it so when the start of
  the process fails and, at its next start, for an attempt that the ledger shows as started without the state file
  that the driver writes beside the log once the process has started. That file is missing both when the process never
  started and when the machine was lost with the run checkout; the driver cannot tell the two apart, and counting such
  an attempt as no stop gives at most one more attempt and depends on no result. The confirmatory runs are made at one
  commit: the driver refuses a ledger with confirmatory attempts at another commit than `git_commit`.
- A rerun uses the same output directory with `--overwrite-output-dir`, which removes the files of `RUN_FILE_NAMES`
  that the directory holds and every file whose name begins with `best_genome` and ends with `.pkl`, as earlier
  versions of the script named their files (`files_of_an_earlier_run`: `best_genome.pkl` and
  `best_genome_<rule>.pkl`). It logs the names of the files it removed; other files in the directory stay
  (`prepare_output_directory`; `overwrite_output_dir` does not define the protocol). A run draws its problems from its
  task seed and its searches from its search seed, and the two runs of the `--workers` check of section 4 gave equal
  selections and per-problem results, so a rerun on the same machine is expected to give the results that the stopped
  run would have given. On another CPU the batched path can round differently (section 4).
- After each stop and each exclusion, the last of a task seed included, the driver copies the whole run directory to
  `artifacts/update_rules_stopped/<directory name>_<n>/` of the run checkout (`stopped_root`), with n the smallest
  number from 1 on for which no copy exists there. It makes the copy whenever the run directory exists after the
  attempt, so the copy can hold files of an earlier attempt. The end entry of the attempt names the copy and its files.
- The driver stops, so that a person examines the attempt before another run starts: after a run that the copy
  excludes or refuses (exit status 3); after an attempt during which a file changed or whose log holds the line of the
  exception `update_rule_evaluation.CodeChangedDuringRun` anywhere, also before a warning or another exception
  (`names_a_code_change`; exit status 4; the end of the log still decides the kind of the stop, as above); and after a
  stop before the run wrote `protocol.json`, the stop that a fault of the setup of the runs gives every run (exit
  status 6). Before the driver is started again, the cause of the exclusion, of the change or of the early stop is
  removed and listed in section 8.2. A cause that only a change of a file of the commit of the runs can remove is
  removed only during the pilot, by a fix of section 5. During the confirmatory runs, which are made at one commit
  (above), such a cause is listed in section 8.2 and not removed: the driver is started again and the stops of the
  task seed count as above. A file under `watched_directories` that changed, appeared or disappeared is restored by
  installing its package again at the version of section 4: the version that `constraints-py312-cpu.txt`
  pins or, for neat-python, the commit that `requirements.txt` names. A package that neither file names is
  uninstalled; a file that no package holds is removed. The entry in section 8.2 names the package or the file. No tool
  checks the restored file: the driver records the state of the files anew before the next attempt; the copy compares
  the versions and the build entries, not the files. After a refused copy of a run that the copy does not exclude,
  the copy is made by hand as section 6 says, committed with named paths and listed in section 8.2. Started again, the
  driver goes on: it makes the rerun after an exclusion or a stop and the next task seed after a refused copy. An
  attempt that the ledger shows as started and not ended (the driver or the machine stopped during it) is judged by
  these rules when the driver starts again; its state file lets the driver check its files as well.
- The driver refuses to start (exit status 2) in all but two of the cases that its `--help` lists, among them: a run
  checkout that is not at `git_commit` or has changed tracked files; a ledger that differs from its last commit in the
  results checkout or holds what no driver writes; and expected values that the copy refuses. In the other two it
  refuses to go on (exit status 2): when it reaches a task seed whose last attempt has no end and started at another
  commit than `git_commit` and, before the first attempt of a task seed at `git_commit`, when the run directory of the
  task seed exists already, which a person moves away and lists in section 8.2; by then every task seed before that one
  has a finished run or is without a rule at `git_commit`. It refuses to start (exit status 5) while another driver
  holds the lock of the run checkout or of the results checkout (`LOCK_FILE_NAME`) or while a process of
  `evolve_update_rules.py` runs in the run checkout. Before the driver is started again, a person acts as follows:
  - A ledger that differs from its last commit (the driver stopped between the append of an entry and its commit) is
    committed with the run files under `results_root` that its last entry added, by `git add` and `git commit --only`
    of the paths named, as `commit_paths` commits them. It is never restored with `git checkout`: after an end entry
    the driver would then judge the attempt again at its next start without its exit status, its signal and whether
    the driver ended it (`JUDGED_AT_THE_NEXT_START`), so that the second judgment could differ from the first.
  - For an attempt without an end that started at another commit, the driver is started with the configuration of
    that commit and its run checkout and left to end, so that it judges the attempt by the rules of this section; this
    is listed in section 8.2. Such an attempt is one of the pilot, since the confirmatory runs are made at one commit.
    That driver goes on with the pilot at its commit as section 5 says. Only once that driver has ended is the driver at
    the new commit started again. If the driver of the other commit ends again while an attempt of that commit has no
    end, for a cause that only a change of a file of that commit can remove, no confirmatory run starts and this
    document is revised (section 8.2).
  - The cause of every other refusal with exit status 2 is removed and listed in section 8.2.
  - After exit status 5, the person waits until the other driver or the run has ended; the time limit of a run that
    goes on after its driver stopped is kept by hand (above).
  - After exit status 1 (an exception that the driver does not catch, such as a commit that fails in `commit_paths`) or
    the end of the driver by an interrupt, the cause is removed and listed in section 8.2. Started again, the driver
    judges the attempt that was running when it ended, as above. An end of the driver by another signal, such as
    `SIGTERM`, `SIGHUP` or `SIGKILL`, counts as an end by an interrupt in this section and in section 5, unless it ended
    because the machine was restarted or lost.
  - When only a change of a file of the commit of the runs can remove the cause of exit status 1, of the end of the
    driver by an interrupt or of a refusal with exit status 2, the cause is removed by a fix of section 5 during the
    pilot and while the ledger of the confirmatory runs holds no entry. Once that ledger holds an entry, such a cause is
    listed in section 8.2 and not removed, and the confirmatory runs end there: every task seed that has no run with a
    committed copy in the results checkout by then is without a rule (section 2, `task_seeds_without_a_run`). A cause
    that a person cannot find is listed in section 8.2, and the driver is started again. If, before its ledger holds a
    new end entry whose outcome is not `not_started`, it ends again for a cause that a person cannot find, that cause
    counts as one that only a change of a file of the commit of the runs can remove. Ends for other causes in between,
    such as exit status 5 while a run goes on or exit status 2 because the run directory of a task seed exists already,
    do not change this.
  - After exit status 7 (below), a person pushes the commits of the ledger to `push_target`.
- The ledger. The driver appends an entry with the event `started` before an attempt and one with the event `ended`
  after it, and commits the ledger after each; every commit carries the lines of `commit_trailer`, the attribution
  lines that every commit of this work carries. A start entry records the commit, the command (with the interpreter
  written as `python`), the variables of `environment` and the log. An end entry records the command, the exit status,
  the name of the signal that ended the process, whether the driver ended it and whether that took `SIGKILL`, the
  seconds, the log, the outcome (`finished`, `excluded`, `stopped_kind_a`, `stopped_kind_b` or `not_started`), the
  files that changed and the output of the copy or, for a run that finished during an attempt in which a file changed,
  the `exclusion_reason` `FILES_CHANGED_DURING_THE_ATTEMPT`. After a stop it records the last `LAST_LOG_LINE_COUNT`
  (15) lines of the log and, after a stop or an exclusion, the copy of the run directory with the names of its files.
  In the strings of an entry every e-mail address is replaced by `<e-mail address>`. Every absolute path (as section 6
  defines it) is replaced as section 6 replaces it in the run files (`last_component`); a home directory that is still
  left after a letter, a digit, `.`, `_` or `-` is then replaced by `~` as well. So the ledger holds no e-mail
  address, no absolute path as section 6 defines it and no home directory. A path outside the home directory that
  follows a letter, a digit, `.`, `_` or `-` is kept.
- The push. The driver pushes every commit of its ledger to `push_target`; a push that fails is tried again after each
  wait of `PUSH_WAIT_SECONDS` and then left to the next push, so a push never stops the driver. When it has gone
  through the task seeds of its configuration or stopped at one of them (`make_the_runs`), the driver pushes once
  more and ends with exit status 7 when that push fails and nothing else went wrong. It makes no last push when it
  refuses to start before its first task seed (exit status 2 for its configuration, its checkouts, its expected values
  or its ledger; exit status 5 for a lock or a running run) or when it ends with an exception or an interrupt. The
  commits that it left unpushed go with its next push unless a person pushes them to `push_target` first, as after
  exit status 7. The analysis of section 6 starts only after the last commit of the confirmatory runs has been pushed.
- The `--help` of the driver at the parent of the commit that adds this document differs from this document in five
  statements. Where they differ, this document holds; the help is corrected after the runs. The help says:
  - that the driver pushes once more before it ends, which it does not in the cases of the bullet above;
  - that the driver refuses to start when the last attempt of a task seed has no end and started at another commit,
    and when the run directory of a task seed exists before its first attempt at `git_commit`: it refuses only when it
    reaches that task seed (above);
  - that the cause of an exclusion or of a change is removed before the rerun, which during the confirmatory runs does
    not hold for a cause that only a change of a file of the commit of the runs can remove (above);
  - that the absolute path (section 6) of a name directly in the home directory becomes `~` and the rest of the path,
    whereas the code replaces it by its last component, as section 6 replaces every path below the home directory;
  - that no program can set the change time of a file back, which a program that may set the system clock can.
- A run is not used, and is made again with the code, environment and arguments of sections 4 and 5, when the copy
  excludes it. As soon as a run has finished and before anything is committed, the driver calls
  `scripts/copy_run_files.py run` with the commit of the runs and the `expected_environment` and `expected_arguments`
  of its configuration; the copy excludes the run (exit status 3) when its files record any of these:
  - a commit other than the commit of the runs or changed tracked files at the start of the run (`code.git_commit` and
    `code.git_changed_tracked_files` in `protocol.json`);
  - a `code.source_file_sha256` entry for a file that the commit of the runs does not hold or holds with another
    SHA-256;
  - a commit of the runs that does not hold `neat-config-update-rules` or a `code.config_file_sha256` other than the
    SHA-256 of that file at the commit (section 4);
  - library versions of `LIBRARY_NAMES` or values of the build entries (`BUILD_ENTRIES`: `neat_python_commit`,
    `torch_blas_info`, `torch_lapack_info`, `torch_mkl_version`, `torch_mkldnn_version`, `numpy_blas_name`,
    `numpy_blas_version` and `instruction_set_variables`) other than those of section 4 (`environment`);
  - a value of an argument that defines the protocol other than the one of sections 4 and 5 (`arguments`);
  - a change of the code during the run (`code_changed_during_run` not false or `code_differences` not empty in
    `summary.json`).

  A run that finished during an attempt in which the driver found a changed file is excluded as well, without that
  call (`exclusion_reason`). A run that is excluded and refused at once ends as excluded. The processor entries
  `torch_cpu_capability`, `cpu_instruction_set_flags` and `cpu_model` are not part of the rule: they can differ only
  when a loss of the machine moves the remaining runs to another processor (below). The summary script only lists
  `cpu_model`; it compares the other two entries unless `--allow-differing-processors` is given (section 6). An
  excluded run is not copied to the results checkout. The driver copies its directory as it copies that of a stopped
  run (above). The exclusion counts as a stop of kind (b) of its task seed. The results document lists the excluded
  run with the record that excluded it. The cause is removed before the rerun and listed in section 8.2, unless only a
  change of a file of the commit of the runs can remove it. Such a cause is removed during the pilot by a fix of
  section 5; during the confirmatory runs it is listed and not removed (above). The summary script also refuses runs
  whose code version or arguments that define the protocol differ, and runs whose code changed during the run, unless
  `--allow-differing-code` or `--allow-differing-arguments` is given, but it does not compare commits. Neither flag is
  ever given; `--allow-differing-processors` is given only as section 6 says.
- After the loss of the machine the remaining runs are made in a new environment that has the versions and the build
  entries of section 4: `protocol.json` records them, and the exclusion rule above applies. A run whose end entry and
  files were committed and pushed before the loss enters the analysis from its copy (section 6). An attempt whose end
  was not committed and pushed before the loss is recorded as not started at the next start of the driver, as above,
  and made again; it counts as no stop. `protocol.json` records the processor of every run
  (`environment.cpu_model`, `environment.cpu_instruction_set_flags` and `environment.torch_cpu_capability`), and the
  results document gives for every run the model name of the CPU and whether its flags include `avx512f`, from that
  record. A processor with other instruction sets can change the rounding of the batched path (section 4), not the
  method, so its runs are samples of the same claims. The summary script then needs `--allow-differing-processors`,
  which lifts only the comparison of `torch_cpu_capability` and `cpu_instruction_set_flags` and lists them with
  `cpu_model` (section 6). The remaining runs keep the values of `--workers` that section 8.1 gives for the pilot
  and for the confirmatory runs. Another value is used only after the whole-run check of section 4 has passed for it
  in the new environment; the change is listed in section 8.2.
- A task seed that is without a rule by its stops counts as the protocol counts a task seed without a rule: as higher
  in the sign tests of both claims in every training family and in every secondary row (`COMBINING_RUNS`,
  `statistics_over_task_seeds`). The first command of section 6 makes this count itself: the task seed stays in
  `--expected-task-seeds`, and its directory is left out of the run directories.
- No run is left out for its result. A run without a rule (no `evolved` rule, a claim that is not available or a failed
  selection) has finished and enters the analysis as without a rule.

## 8. Planned entries and deviations

### 8.1 Planned entries

This table lists the entries that this document plans. Each is entered with its date and committed in the results
checkout. The first two are made by the commit of the runs; the others follow it, before the first pilot run starts,
except the wall times of the pilot, which follow the pilot.

| date | entry | section that plans it |
|---|---|---|
| 27 December 2026 | outcome of the family rule: the training families and the held-out families, with the commit that the gate output records (`code.git_commit`): training families `teacher_student_streaming` and `least_squares`, held-out family `mixture_classification_streaming`, commit `f568759e4a51d9d6a05cce39da1b35942325dd5e` | 3 |
| 27 December 2026 | `results/benchmark/check_problem_families.json` added, with the SHA-256 and the size of the original and of the committed file in `results/benchmark/README.md`, as `copy_run_files.py gate` printed them: original 950104 bytes, SHA-256 `9bb607b7fb097920d3001ea1e1f78dfa79da151cc0671dd4590ec615d4562233`; committed file 950059 bytes, SHA-256 `5fa0ddfa692af6dbfe3abbb4232c24480aa5cc401e1bd743329f0c50da6ad458` | 3 |
| 27 December 2026 | the commit of the runs: `35d7cab7a61b20a7ee2e1fd5c49f2d0677cf15e2` | 4 |
| 27 December 2026 | `git diff --stat` from the parent of the commit that adds this document to the commit of the runs: four files, all under `docs/` and `results/` (`docs/preregistration_update_rules.md`, `results/benchmark/README.md`, `results/benchmark/check_problem_families.json` and `results/benchmark/cost_estimate_task_seed_40_held_out_8.json`) | 4 |
| 27 December 2026 | the `--help` check at the commit of the runs: `python evolve_update_rules.py --help` prints the 22 options of the table of section 4 | 4 |
| 27 December 2026 | the value of `--workers` of the gate (`arguments.workers` of its output) and the values of `--workers` in the `run_arguments` of the configurations of the driver for the pilot and for the confirmatory runs: 3, 3 and 3 | 4 |
| 27 December 2026 | the whole-run `--workers` check at the commit of the runs and the copy of its runs with `copy_run_files.py run`: the two commands of section 4, the second with w = 3, ended with exit status 0, and the check passes: the parsed `protocol.json` of the run with 3 workers differs from that of the run with 1 worker only in `arguments.workers` and `arguments.output_directory_name`; the parsed `summary.json` differs only in `protocol.arguments.workers`, `protocol.arguments.output_directory_name` and 11 values under keys named `seconds`; `selection.json` and the decompressed content of `per_problem_log_ratios.json.gz` are equal byte for byte; the compressed files differ only in the time that gzip stores in their header. `python -I scripts/copy_run_files.py run` accepted each run (exit status 0), with task seed and search seed 3, the commit of the runs, the expected environment of section 4, the expected arguments of the command of the check and the run checkout and the results checkout as `--run-checkout` and `--results-checkout`; each run was copied to a destination of its own outside both checkouts, and no string was replaced | 4 |
| 27 December 2026 | the wall times of the three pilot runs by stage and in total, in seconds (`summary.json["seconds"]`): task seed 70: `seed_rule_tuning` 4, `random_search` 81, `evolution_evolved` 87, `evolution_constants_only` 89, `selection` 40, `held_out_comparison` 48, `retuned_comparison` 38, `total` 393; task seed 71: `seed_rule_tuning` 4, `random_search` 84, `evolution_evolved` 89, `evolution_constants_only` 93, `selection` 44, `held_out_comparison` 56, `retuned_comparison` 44, `total` 419; task seed 72: `seed_rule_tuning` 4, `random_search` 87, `evolution_evolved` 102, `evolution_constants_only` 104, `selection` 46, `held_out_comparison` 53, `retuned_comparison` 43, `total` 446 | 5 |

### 8.2 Deviations

Every other change of this document after its commit, every change of the configuration of section 4 and every
departure from sections 3 to 7 is listed here. Each entry gives its date, the change, its reason and which results
had been read when the change was decided: the gate output, the per-run results of the pilot or those of any
confirmatory run. A copy made by hand (sections 3, 6 and 7) is listed with the key path of every string replaced by
hand and the text that replaced it, never the replaced text.

| date | change | reason | results read when the change was decided: the gate output, the per-run results of the pilot or those of a confirmatory run |
|---|---|---|---|
| 27 December 2026 | row 7 of section 8.1, the whole-run `--workers` check, reworded after the pilot: it now gives the exit status of the two commands, every condition of the check of section 4 and the arguments of the copy | as first entered (commit `032e515`), the row said that the two runs differ only in entries of `protocol.json` and `summary.json`, but their compressed `per_problem_log_ratios.json.gz` files differ too, in the time that gzip stores in their header, as section 4 allows; the row also left out the exit status of the two commands, the arguments of the copy and the conditions on `selection.json` and on the decompressed content of `per_problem_log_ratios.json.gz` | the gate output; of the pilot, the wall times of its three runs (`summary.json["seconds"]`), progress lines that the run at task seed 70 printed to its log while it ran and the last lines of that log, which print the results of the run and which the review that found the fault read; no result of a confirmatory run |
| 27 December 2026 | the commit of the runs filled in where section 4 marked it as to be filled in, after the pilot | section 8.1 plans the entries of section 4 before the first pilot run; the commit of the runs was entered in row 3 of section 8.1 before the pilot (commit `032e515`), but the place in section 4 was left as it was | the same as in the entry above |

## 9. What the runs cannot show

Even if both claims hold, the runs show only this: in every training family, the Hodges-Lehmann estimate of a task
seed at 30 steps on new problems from the generators of the training family is below zero with a probability above one
half, against the best tuned seed and against the rule of the constants-only search (section 2: an estimate of the
pseudo-median of the differences, not a lower loss on most problems). They show nothing about other problem families,
horizons longer than `--long-horizon-steps` (150 steps; a streaming problem holds enough samples for 200 steps before
its pool repeats, `STREAMING_POOL_STEPS`) or optimizers outside the grammar of `update_rule_graph.py` (per-parameter
rules with commutative aggregations, three state slots and a fixed outer loop). Neither claim needs the rule to be
structurally new (the report says for each run whether it is). A rule that counts as structurally new
(`is_structurally_new`) has a graph that differs from that of every seed rule, which does not show that it computes
something that no seed structure with other constants computes. Each task seed has one search seed, equal to it, so
the variation that comes from the problems cannot be told apart from the variation that comes from the search
(README, "What these results do not show").

The five families are generators written for this work. The training and the held-out families are those that the
gate of section 3 keeps; its criteria were set in this work, and criterion 1 was revised after the values of the cost
estimate had been seen (section 3). The problems are small: linear least squares in 10 to 50 dimensions and networks
with two hidden layers of 16 or 20 units (`update_rule_problems.py`, `models.ManyLossMinimaModel`), and the primary
measure is taken after 30 steps. The claims are made for the budget of section 4: 2400 rules for each search, 240 of
them for each seed rule in the random search (`rule_quota_by_seed_rule`). With another budget the result can differ. The
runs use one machine and the library versions of section 4, unless the loss of the machine moves the remaining runs to
another (section 7). At 150 steps and on the held-out families the report describes the comparisons without a level
(section 6), so the claims decide nothing there.

The questions of section 2, the primary measure, the selection objective `final_validation` and the two comparators
were chosen after the results of the README on the first benchmark had been seen (README, "Results on the first
benchmark (commit 57d8c65)" and "What these results do not show"): in those runs the search optimized the
training-loss area; in every row of their table the evolved rule ended with a higher validation ratio than the best
tuned seed. These results may have shaped the claims. The smaller runs of the search at task seeds 20 to 25, 31 and
41 (sections 3 and 5) were made by reviews of the code. Their records give 2 or 3 held-out problems per family and 24
or 48 rules per search. Their results count as seen. The confirmatory runs draw none of their problems (section 5).

## References

Berger, R. L. (1982). Multiparameter Hypothesis Testing and Acceptance Sampling. Technometrics 24(4), 295-300.
https://doi.org/10.1080/00401706.1982.10487790. The intersection-union test; from the abstract: "The method consists
of testing each parameter individually and deciding that the product is acceptable only if each parameter passes its
test."

Coakley, C. W. and Heise, M. A. (1996). Versions of the Sign Test in the Presence of Ties. Biometrics 52(4), first page
1242. https://doi.org/10.2307/2532840. Versions of the sign test that treat ties in different ways.

Dixon, W. J. and Mood, A. M. (1946). The Statistical Sign Test. Journal of the American Statistical Association
41(236), 557-566. https://doi.org/10.1080/01621459.1946.10501898. The exact sign test.

Hodges, J. L. and Lehmann, E. L. (1963). Estimates of Location Based on Rank Tests. The Annals of Mathematical
Statistics 34(2), 598-611. https://doi.org/10.1214/aoms/1177704172. The Hodges-Lehmann estimate.

Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. Scandinavian Journal of Statistics 6, 65-70.
Holm's step-down adjustment.

Nosek, B. A., Ebersole, C. R., DeHaven, A. C. and Mellor, D. T. (2018). The preregistration revolution. Proceedings of
the National Academy of Sciences 115(11), 2600-2606. https://doi.org/10.1073/pnas.1708274114. From the abstract: "An
effective solution is to define the research questions and analysis plan before observing the research outcomes—a
process called preregistration."

Pratt, J. W. (1959). Remarks on Zeros and Ties in the Wilcoxon Signed Rank Procedures. Journal of the American
Statistical Association 54(287), 655-667. https://doi.org/10.1080/01621459.1959.10501526. Pratt's treatment of zero
differences.

Thompson, W. R. (1936). On Confidence Ranges for the Median and Other Expectation Distributions for Populations of
Unknown Distribution Form. The Annals of Mathematical Statistics 7(3), 122-128. https://doi.org/10.1214/aoms/1177732502.
The distribution-free interval for the median between two order statistics.

Wilcoxon, F. (1945). Individual Comparisons by Ranking Methods. Biometrics Bulletin 1(6), first page 80.
https://doi.org/10.2307/3001968. The signed-rank test.
