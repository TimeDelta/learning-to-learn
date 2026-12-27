# Runs of evolve_update_rules.py combined over task seeds

- Runs: 20, of 20 task seeds: 80 (search seed 80), 81 (search seed 81), 82 (search seed 82), 83 (search seed 83), 84 (search seed 84), 85 (search seed 85), 86 (search seed 86), 87 (search seed 87), 88 (search seed 88), 89 (search seed 89), 90 (search seed 90), 91 (search seed 91), 92 (search seed 92), 93 (search seed 93), 94 (search seed 94), 95 (search seed 95), 96 (search seed 96), 97 (search seed 97), 98 (search seed 98) and 99 (search seed 99). The task seed is the unit; runs that share one are averaged before any statistic over runs.
- Task seeds of the analysis (--expected-task-seeds): 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98 and 99 (20 task seeds); every listed task seed has a run.
- Code: commit 35d7cab7a61b; libraries of the first run: python 3.12.3, torch 2.15.0+cpu, numpy 1.26.4, scipy 1.17.1, neat_python 0.93; platform of the first run: Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39; processor of the first run: Intel(R) Xeon(R) Processor.
- Primary analysis, arguments that define the protocol and code version: the same in every run.

## Primary analysis

Candidate `evolved` minus each comparator (best_tuned_seed and constants_only), at 30 steps on the held-out problems of the training families teacher_student_streaming and least_squares, score field final_validation_log_ratio (log loss ratio; below zero the candidate ends lower). The number of a run in a family is the Hodges-Lehmann estimate of its paired comparison over the held-out problems of the family. The best tuned seed is the rule that each run resolved on its selection problems (on its meta-training problems when it had none) and wrote to selection.json before held-out scoring.

Rule for combining runs (evolve_update_rules.COMBINING_RUNS):

- unit: the task seed; runs that share a task seed are averaged first and a task seed with a run that has no number is without a rule; exact duplicates of a run are refused; when the summary script is given --expected-task-seeds, a listed task seed without a run is without a rule and a run of a task seed that is not listed is refused
- per_run_number: for each claim and training family, the Hodges-Lehmann estimate of the primary comparison; a run has no number when it has no primary analysis, when the claim is not available or when no candidate of the structure search was valid on the selection problems (a failed selection)
- per_family_report: the median over the task seeds that have a value, with the distribution-free interval from order statistics (its achieved confidence level printed; no interval below 6 task seeds), the counts lower, higher, equal and without a rule out of the number of task seeds and the one-sided exact sign test that the candidate is lower, in which a task seed that is equal (a tie: its value exactly zero) or without a rule counts as higher: the exact binomial test over all task seeds that the value of a task seed is below zero with a probability above one half
- claim_over_families: the largest per-family p-value of the sign tests; the p-values of the two claims are adjusted for each other by Holm's method; a claim holds when its adjusted p-value is at most the level
- differing_protocols: runs whose primary analysis differs are refused; runs whose protocol arguments or code version differ are refused unless a flag allows it; the report lists the differences

With 20 task seeds the one-sided sign test cannot go below 9.537e-07 (2^-20) and the Holm-adjusted p-value of a claim not below 1.907e-06; at level 0.05 a claim can hold only with 6 task seeds or more. The median gets an interval from 6 task seeds with a value on.

### Claims over task seeds

| claim | comparator | one-sided sign test p by family | claim p-value (largest over the families) | Holm-adjusted over the 2 claims | holds at 0.05 | task seeds (runs) |
|---|---|---|---|---|---|---|
| `lower_than_the_best_tuned_seed` | best tuned seed as each run resolved it in selection.json: adabelief_random_search, adam_random_search and adamw_random_search | teacher_student_streaming 0.9941; least_squares 1 | 1 | 1 | no | 20 (20) |
| `lower_than_constants_only` | constants_only | teacher_student_streaming 0.9423; least_squares 0.9793 | 0.9793 | 1 | no | 20 (20) |

### By training family over task seeds

| claim | family | median over task seeds | two-sided interval (achieved confidence) | lower / higher / equal / without a rule, of N task seeds | one-sided sign test p | task seeds (runs) | failure counts of the held-out problems behind the numbers | runs whose comparator was not valid on the selection problems |
|---|---|---|---|---|---|---|---|---|
| `lower_than_the_best_tuned_seed` | teacher_student_streaming | +0.05802 (over the 11 of 20 task seeds with a value) | [-0.1085, +0.1312] at 0.988 | 5 / 6 / 0 / 9 of 20 | 0.9941 | 20 (20) | 440 problems of 11 runs; diverged: candidate 6, comparator 0; ended above the initial validation loss: candidate 10, comparator 0, only the candidate 10, only the comparator 0 | 0 |
| `lower_than_the_best_tuned_seed` | least_squares | +1.615 (over the 11 of 20 task seeds with a value) | [-0.5632, +3.36] at 0.988 | 2 / 9 / 0 / 9 of 20 | 1 | 20 (20) | 440 problems of 11 runs; diverged: candidate 6, comparator 0; ended above the initial validation loss: candidate 6, comparator 0, only the candidate 6, only the comparator 0 | 0 |
| `lower_than_constants_only` | teacher_student_streaming | -0.03368 (over the 11 of 20 task seeds with a value) | [-0.1104, +0.05221] at 0.988 | 7 / 4 / 0 / 9 of 20 | 0.9423 | 20 (20) | 440 problems of 11 runs; diverged: candidate 6, comparator 7; ended above the initial validation loss: candidate 10, comparator 8, only the candidate 4, only the comparator 2 | 0 |
| `lower_than_constants_only` | least_squares | -0.04589 (over the 11 of 20 task seeds with a value) | [-0.5292, +1.77] at 0.988 | 6 / 5 / 0 / 9 of 20 | 0.9793 | 20 (20) | 440 problems of 11 runs; diverged: candidate 6, comparator 0; ended above the initial validation loss: candidate 6, comparator 0, only the candidate 6, only the comparator 0 | 0 |

### Per run

| task seed | search seed | claim | comparator | family | Hodges-Lehmann estimate of the run | number used for the task seed | held-out problems lower / higher / equal, of n | problems diverged / ended above the initial validation loss | only the candidate / only the comparator ended above the initial validation loss | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| 80 | 80 | `lower_than_the_best_tuned_seed` | adabelief_random_search | teacher_student_streaming | -0.03965 | none (without a rule) | 24 / 16 / 0 of 40 | candidate 5 / 6, comparator 0 / 0 | 6 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 80 | 80 | `lower_than_the_best_tuned_seed` | adabelief_random_search | least_squares | +1.8 | none (without a rule) | 11 / 29 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 80 | 80 | `lower_than_constants_only` | constants_only | teacher_student_streaming | -0.1699 | none (without a rule) | 29 / 11 / 0 of 40 | candidate 5 / 6, comparator 0 / 0 | 6 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 80 | 80 | `lower_than_constants_only` | constants_only | least_squares | -2.196 | none (without a rule) | 37 / 3 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 81 | 81 | `lower_than_the_best_tuned_seed` | adamw_random_search | teacher_student_streaming | -0.2436 | none (without a rule) | 31 / 9 / 0 of 40 | candidate 1 / 2, comparator 0 / 0 | 2 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 81 | 81 | `lower_than_the_best_tuned_seed` | adamw_random_search | least_squares | +1.331 | none (without a rule) | 18 / 22 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 81 | 81 | `lower_than_constants_only` | constants_only | teacher_student_streaming | -0.03281 | none (without a rule) | 21 / 19 / 0 of 40 | candidate 1 / 2, comparator 0 / 0 | 2 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 81 | 81 | `lower_than_constants_only` | constants_only | least_squares | -2.079 | none (without a rule) | 34 / 6 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 82 | 82 | `lower_than_the_best_tuned_seed` | adabelief_random_search | teacher_student_streaming | +0.2669 | none (without a rule) | 16 / 24 / 0 of 40 | candidate 8 / 9, comparator 0 / 0 | 9 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 82 | 82 | `lower_than_the_best_tuned_seed` | adabelief_random_search | least_squares | +0.827 | none (without a rule) | 16 / 24 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 82 | 82 | `lower_than_constants_only` | constants_only | teacher_student_streaming | +0.214 | none (without a rule) | 20 / 20 / 0 of 40 | candidate 8 / 9, comparator 0 / 0 | 9 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 82 | 82 | `lower_than_constants_only` | constants_only | least_squares | -2.431 | none (without a rule) | 35 / 5 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 83 | 83 | `lower_than_the_best_tuned_seed` | adabelief_random_search | teacher_student_streaming | +0.05802 | +0.05802 | 13 / 27 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 83 | 83 | `lower_than_the_best_tuned_seed` | adabelief_random_search | least_squares | +1.615 | +1.615 | 9 / 31 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 83 | 83 | `lower_than_constants_only` | constants_only | teacher_student_streaming | -0.09413 | -0.09413 | 31 / 9 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 83 | 83 | `lower_than_constants_only` | constants_only | least_squares | -0.109 | -0.109 | 30 / 10 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 84 | 84 | `lower_than_the_best_tuned_seed` | adam_random_search | teacher_student_streaming | -0.1085 | -0.1085 | 22 / 18 / 0 of 40 | candidate 1 / 1, comparator 0 / 0 | 1 / 0 |  |
| 84 | 84 | `lower_than_the_best_tuned_seed` | adam_random_search | least_squares | +1.145 | +1.145 | 12 / 28 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 84 | 84 | `lower_than_constants_only` | constants_only | teacher_student_streaming | -0.1093 | -0.1093 | 28 / 12 / 0 of 40 | candidate 1 / 1, comparator 1 / 1 | 1 / 1 |  |
| 84 | 84 | `lower_than_constants_only` | constants_only | least_squares | -0.5292 | -0.5292 | 35 / 5 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 85 | 85 | `lower_than_the_best_tuned_seed` | adabelief_random_search | teacher_student_streaming | +0.1312 | +0.1312 | 15 / 25 / 0 of 40 | candidate 0 / 1, comparator 0 / 0 | 1 / 0 |  |
| 85 | 85 | `lower_than_the_best_tuned_seed` | adabelief_random_search | least_squares | +3.36 | +3.36 | 1 / 39 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 85 | 85 | `lower_than_constants_only` | constants_only | teacher_student_streaming | +0.002351 | +0.002351 | 15 / 25 / 0 of 40 | candidate 0 / 1, comparator 1 / 1 | 0 / 0 |  |
| 85 | 85 | `lower_than_constants_only` | constants_only | least_squares | +0.02032 | +0.02032 | 7 / 33 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 86 | 86 | `lower_than_the_best_tuned_seed` | adabelief_random_search | teacher_student_streaming | +0.1706 | none (without a rule) | 17 / 23 / 0 of 40 | candidate 7 / 7, comparator 0 / 0 | 7 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 86 | 86 | `lower_than_the_best_tuned_seed` | adabelief_random_search | least_squares | +1.248 | none (without a rule) | 12 / 28 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 86 | 86 | `lower_than_constants_only` | constants_only | teacher_student_streaming | +0.1371 | none (without a rule) | 19 / 21 / 0 of 40 | candidate 7 / 7, comparator 0 / 0 | 7 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 86 | 86 | `lower_than_constants_only` | constants_only | least_squares | -0.6315 | none (without a rule) | 27 / 13 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 87 | 87 | `lower_than_the_best_tuned_seed` | adabelief_random_search | teacher_student_streaming | +0.05053 | none (without a rule) | 17 / 23 / 0 of 40 | candidate 4 / 5, comparator 0 / 0 | 5 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 87 | 87 | `lower_than_the_best_tuned_seed` | adabelief_random_search | least_squares | +1.694 | none (without a rule) | 11 / 29 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 87 | 87 | `lower_than_constants_only` | constants_only | teacher_student_streaming | -0.09719 | none (without a rule) | 31 / 9 / 0 of 40 | candidate 4 / 5, comparator 0 / 0 | 5 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 87 | 87 | `lower_than_constants_only` | constants_only | least_squares | -0.6552 | none (without a rule) | 34 / 6 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 88 | 88 | `lower_than_the_best_tuned_seed` | adabelief_random_search | teacher_student_streaming | +0.1376 | +0.1376 | 11 / 29 / 0 of 40 | candidate 3 / 3, comparator 0 / 0 | 3 / 0 |  |
| 88 | 88 | `lower_than_the_best_tuned_seed` | adabelief_random_search | least_squares | +0.9576 | +0.9576 | 12 / 28 / 0 of 40 | candidate 4 / 4, comparator 0 / 0 | 4 / 0 |  |
| 88 | 88 | `lower_than_constants_only` | constants_only | teacher_student_streaming | -0.009142 | -0.009142 | 21 / 17 / 2 of 40 | candidate 3 / 3, comparator 2 / 2 | 1 / 0 |  |
| 88 | 88 | `lower_than_constants_only` | constants_only | least_squares | -0.04589 | -0.04589 | 26 / 14 / 0 of 40 | candidate 4 / 4, comparator 0 / 0 | 4 / 0 |  |
| 89 | 89 | `lower_than_the_best_tuned_seed` | adabelief_random_search | teacher_student_streaming | -1.792e-05 | -1.792e-05 | 22 / 18 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 89 | 89 | `lower_than_the_best_tuned_seed` | adabelief_random_search | least_squares | +2.017 | +2.017 | 10 / 30 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 89 | 89 | `lower_than_constants_only` | constants_only | teacher_student_streaming | +0.06424 | +0.06424 | 16 / 24 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 89 | 89 | `lower_than_constants_only` | constants_only | least_squares | +3.657 | +3.657 | 1 / 39 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 90 | 90 | `lower_than_the_best_tuned_seed` | adabelief_random_search | teacher_student_streaming | +0.006209 | none (without a rule) | 21 / 19 / 0 of 40 | candidate 0 / 4, comparator 0 / 0 | 4 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 90 | 90 | `lower_than_the_best_tuned_seed` | adabelief_random_search | least_squares | +0.5368 | none (without a rule) | 18 / 22 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 90 | 90 | `lower_than_constants_only` | constants_only | teacher_student_streaming | -0.1653 | none (without a rule) | 33 / 7 / 0 of 40 | candidate 0 / 4, comparator 1 / 1 | 3 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 90 | 90 | `lower_than_constants_only` | constants_only | least_squares | -0.1684 | none (without a rule) | 28 / 12 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 91 | 91 | `lower_than_the_best_tuned_seed` | adabelief_random_search | teacher_student_streaming | -0.05466 | -0.05466 | 23 / 17 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 91 | 91 | `lower_than_the_best_tuned_seed` | adabelief_random_search | least_squares | +2.756 | +2.756 | 8 / 32 / 0 of 40 | candidate 1 / 1, comparator 0 / 0 | 1 / 0 |  |
| 91 | 91 | `lower_than_constants_only` | constants_only | teacher_student_streaming | -0.1104 | -0.1104 | 26 / 14 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 91 | 91 | `lower_than_constants_only` | constants_only | least_squares | +1.77 | +1.77 | 12 / 28 / 0 of 40 | candidate 1 / 1, comparator 0 / 0 | 1 / 0 |  |
| 92 | 92 | `lower_than_the_best_tuned_seed` | adabelief_random_search | teacher_student_streaming | +0.1023 | +0.1023 | 12 / 28 / 0 of 40 | candidate 1 / 3, comparator 0 / 0 | 3 / 0 |  |
| 92 | 92 | `lower_than_the_best_tuned_seed` | adabelief_random_search | least_squares | -0.5632 | -0.5632 | 25 / 15 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 92 | 92 | `lower_than_constants_only` | constants_only | teacher_student_streaming | -0.05369 | -0.05369 | 27 / 12 / 1 of 40 | candidate 1 / 3, comparator 2 / 2 | 1 / 0 |  |
| 92 | 92 | `lower_than_constants_only` | constants_only | least_squares | +0.1257 | +0.1257 | 7 / 33 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 93 | 93 | `lower_than_the_best_tuned_seed` | adabelief_random_search | teacher_student_streaming | +0.1431 | none (without a rule) | 16 / 24 / 0 of 40 | candidate 4 / 5, comparator 0 / 0 | 5 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 93 | 93 | `lower_than_the_best_tuned_seed` | adabelief_random_search | least_squares | +0.2283 | none (without a rule) | 19 / 21 / 0 of 40 | candidate 0 / 1, comparator 0 / 0 | 1 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 93 | 93 | `lower_than_constants_only` | constants_only | teacher_student_streaming | +0.003097 | none (without a rule) | 22 / 18 / 0 of 40 | candidate 4 / 5, comparator 0 / 0 | 5 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 93 | 93 | `lower_than_constants_only` | constants_only | least_squares | -0.5916 | none (without a rule) | 37 / 3 / 0 of 40 | candidate 0 / 1, comparator 0 / 0 | 1 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 94 | 94 | `lower_than_the_best_tuned_seed` | adabelief_random_search | teacher_student_streaming | +0.06346 | +0.06346 | 14 / 26 / 0 of 40 | candidate 0 / 1, comparator 0 / 0 | 1 / 0 |  |
| 94 | 94 | `lower_than_the_best_tuned_seed` | adabelief_random_search | least_squares | +2.838 | +2.838 | 6 / 34 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 94 | 94 | `lower_than_constants_only` | constants_only | teacher_student_streaming | +0.05221 | +0.05221 | 12 / 28 / 0 of 40 | candidate 0 / 1, comparator 1 / 2 | 0 / 1 |  |
| 94 | 94 | `lower_than_constants_only` | constants_only | least_squares | +0.04842 | +0.04842 | 11 / 29 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 95 | 95 | `lower_than_the_best_tuned_seed` | adabelief_random_search | teacher_student_streaming | +0.297 | none (without a rule) | 6 / 34 / 0 of 40 | candidate 7 / 8, comparator 0 / 0 | 8 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 95 | 95 | `lower_than_the_best_tuned_seed` | adabelief_random_search | least_squares | +1.733 | none (without a rule) | 8 / 32 / 0 of 40 | candidate 3 / 3, comparator 0 / 0 | 3 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 95 | 95 | `lower_than_constants_only` | constants_only | teacher_student_streaming | +0.3134 | none (without a rule) | 11 / 29 / 0 of 40 | candidate 7 / 8, comparator 0 / 0 | 8 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 95 | 95 | `lower_than_constants_only` | constants_only | least_squares | -2.528 | none (without a rule) | 37 / 3 / 0 of 40 | candidate 3 / 3, comparator 0 / 0 | 3 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 96 | 96 | `lower_than_the_best_tuned_seed` | adabelief_random_search | teacher_student_streaming | +0.3665 | none (without a rule) | 4 / 36 / 0 of 40 | candidate 3 / 3, comparator 0 / 0 | 3 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 96 | 96 | `lower_than_the_best_tuned_seed` | adabelief_random_search | least_squares | +0.6769 | none (without a rule) | 18 / 22 / 0 of 40 | candidate 1 / 1, comparator 0 / 0 | 1 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 96 | 96 | `lower_than_constants_only` | constants_only | teacher_student_streaming | -0.06768 | none (without a rule) | 23 / 17 / 0 of 40 | candidate 3 / 3, comparator 0 / 0 | 3 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 96 | 96 | `lower_than_constants_only` | constants_only | least_squares | -2.568 | none (without a rule) | 34 / 6 / 0 of 40 | candidate 1 / 1, comparator 0 / 0 | 1 / 0 | without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection |
| 97 | 97 | `lower_than_the_best_tuned_seed` | adabelief_random_search | teacher_student_streaming | +0.08576 | +0.08576 | 15 / 25 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 97 | 97 | `lower_than_the_best_tuned_seed` | adabelief_random_search | least_squares | -0.582 | -0.582 | 27 / 13 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 97 | 97 | `lower_than_constants_only` | constants_only | teacher_student_streaming | -0.03368 | -0.03368 | 20 / 20 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 97 | 97 | `lower_than_constants_only` | constants_only | least_squares | -0.876 | -0.876 | 39 / 1 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 98 | 98 | `lower_than_the_best_tuned_seed` | adabelief_random_search | teacher_student_streaming | -0.3016 | -0.3016 | 30 / 10 / 0 of 40 | candidate 1 / 1, comparator 0 / 0 | 1 / 0 |  |
| 98 | 98 | `lower_than_the_best_tuned_seed` | adabelief_random_search | least_squares | +4.034 | +4.034 | 5 / 35 / 0 of 40 | candidate 1 / 1, comparator 0 / 0 | 1 / 0 |  |
| 98 | 98 | `lower_than_constants_only` | constants_only | teacher_student_streaming | +0.01594 | +0.01594 | 18 / 22 / 0 of 40 | candidate 1 / 1, comparator 0 / 0 | 1 / 0 |  |
| 98 | 98 | `lower_than_constants_only` | constants_only | least_squares | -0.2657 | -0.2657 | 37 / 3 / 0 of 40 | candidate 1 / 1, comparator 0 / 0 | 1 / 0 |  |
| 99 | 99 | `lower_than_the_best_tuned_seed` | adabelief_random_search | teacher_student_streaming | -0.03136 | -0.03136 | 19 / 21 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 99 | 99 | `lower_than_the_best_tuned_seed` | adabelief_random_search | least_squares | +1.332 | +1.332 | 17 / 23 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 99 | 99 | `lower_than_constants_only` | constants_only | teacher_student_streaming | -0.2136 | -0.2136 | 32 / 8 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |
| 99 | 99 | `lower_than_constants_only` | constants_only | least_squares | -0.362 | -0.362 | 25 / 15 / 0 of 40 | candidate 0 / 0, comparator 0 / 0 | 0 / 0 |  |

## Secondary comparisons

Secondary: none of these p-values is part of the primary analysis. Each table is one family for Holm's adjustment over its rows, and nothing is adjusted across tables. Values are formed as in the primary analysis: the Hodges-Lehmann estimate of each run, the mean over the runs of a task seed, the median over task seeds and the one-sided sign test in which a task seed that is equal or without a rule counts as higher. A rule that was not valid before held-out scoring in the family of a row (for example at the long horizon on the selection or retuning problems) is still compared here, although its run reports that test separately; the last column counts the runs in which one of the two rules of a row was not valid.

### Secondary, not adjusted across tables: the two primary comparisons at the long horizon on the held-out problems of the training families

| candidate | comparator | steps | family | score field | median over task seeds | two-sided interval (achieved confidence) | lower / higher / equal / without a rule, of N task seeds | one-sided sign test p | Holm-adjusted within this table (4 rows) | task seeds (runs) | runs in which a rule was not valid before held-out scoring |
|---|---|---|---|---|---|---|---|---|---|---|---|
| evolved | best_tuned_seed (adabelief_random_search, adam_random_search and adamw_random_search) | 150 | teacher_student_streaming | final_validation_log_ratio | -0.1527 (over the 11 of 20 task seeds with a value) | [-0.7435, +0.8235] at 0.988 | 7 / 4 / 0 / 9 of 20 | 0.9423 | 1 | 20 (20) | 10 |
| evolved | best_tuned_seed (adabelief_random_search, adam_random_search and adamw_random_search) | 150 | least_squares | final_validation_log_ratio | +2.318 (over the 11 of 20 task seeds with a value) | [-3.557, +10.07] at 0.988 | 3 / 8 / 0 / 9 of 20 | 0.9998 | 1 | 20 (20) | 1 |
| evolved | constants_only | 150 | teacher_student_streaming | final_validation_log_ratio | -0.02221 (over the 11 of 20 task seeds with a value) | [-0.6346, +0.2452] at 0.988 | 7 / 4 / 0 / 9 of 20 | 0.9423 | 1 | 20 (20) | 11 |
| evolved | constants_only | 150 | least_squares | final_validation_log_ratio | -0.1293 (over the 11 of 20 task seeds with a value) | [-3.854, +3.924] at 0.988 | 6 / 5 / 0 / 9 of 20 | 0.9793 | 1 | 20 (20) | 1 |

### Secondary, not adjusted across tables: the two primary comparisons at the training horizon on the training families, in the score fields of the two other selection objectives

| candidate | comparator | steps | family | score field | median over task seeds | two-sided interval (achieved confidence) | lower / higher / equal / without a rule, of N task seeds | one-sided sign test p | Holm-adjusted within this table (8 rows) | task seeds (runs) | runs in which a rule was not valid before held-out scoring |
|---|---|---|---|---|---|---|---|---|---|---|---|
| evolved | best_tuned_seed (adabelief_random_search, adam_random_search and adamw_random_search) | 30 | teacher_student_streaming | training_area_log_ratio | +0.04715 (over the 11 of 20 task seeds with a value) | [-0.5296, +0.1097] at 0.988 | 3 / 8 / 0 / 9 of 20 | 0.9998 | 1 | 20 (20) | 9 |
| evolved | best_tuned_seed (adabelief_random_search, adam_random_search and adamw_random_search) | 30 | teacher_student_streaming | validation_area_log_ratio | +0.04231 (over the 11 of 20 task seeds with a value) | [-0.4143, +0.1113] at 0.988 | 3 / 8 / 0 / 9 of 20 | 0.9998 | 1 | 20 (20) | 9 |
| evolved | best_tuned_seed (adabelief_random_search, adam_random_search and adamw_random_search) | 30 | least_squares | training_area_log_ratio | -0.3469 (over the 11 of 20 task seeds with a value) | [-0.6605, +0.09661] at 0.988 | 8 / 3 / 0 / 9 of 20 | 0.8684 | 1 | 20 (20) | 9 |
| evolved | best_tuned_seed (adabelief_random_search, adam_random_search and adamw_random_search) | 30 | least_squares | validation_area_log_ratio | -0.5398 (over the 11 of 20 task seeds with a value) | [-1.026, +0.127] at 0.988 | 8 / 3 / 0 / 9 of 20 | 0.8684 | 1 | 20 (20) | 9 |
| evolved | constants_only | 30 | teacher_student_streaming | training_area_log_ratio | +0.0006355 (over the 11 of 20 task seeds with a value) | [-0.04493, +0.05511] at 0.988 | 5 / 6 / 0 / 9 of 20 | 0.9941 | 1 | 20 (20) | 9 |
| evolved | constants_only | 30 | teacher_student_streaming | validation_area_log_ratio | -0.0007595 (over the 11 of 20 task seeds with a value) | [-0.06221, +0.0715] at 0.988 | 6 / 5 / 0 / 9 of 20 | 0.9793 | 1 | 20 (20) | 9 |
| evolved | constants_only | 30 | least_squares | training_area_log_ratio | -0.0729 (over the 11 of 20 task seeds with a value) | [-0.3728, +0.1169] at 0.988 | 7 / 4 / 0 / 9 of 20 | 0.9423 | 1 | 20 (20) | 9 |
| evolved | constants_only | 30 | least_squares | validation_area_log_ratio | -0.1114 (over the 11 of 20 task seeds with a value) | [-0.5724, +0.1554] at 0.988 | 7 / 4 / 0 / 9 of 20 | 0.9423 | 1 | 20 (20) | 9 |

### Secondary, not adjusted across tables: the two primary comparisons on the held-out families, the rules as selected

| candidate | comparator | steps | family | score field | median over task seeds | two-sided interval (achieved confidence) | lower / higher / equal / without a rule, of N task seeds | one-sided sign test p | Holm-adjusted within this table (4 rows) | task seeds (runs) | runs in which a rule was not valid before held-out scoring |
|---|---|---|---|---|---|---|---|---|---|---|---|
| evolved | best_tuned_seed (adabelief_random_search, adam_random_search and adamw_random_search) | 30 | mixture_classification_streaming | final_validation_log_ratio | -0.02374 (over the 11 of 20 task seeds with a value) | [-0.1398, +0.002544] at 0.988 | 8 / 3 / 0 / 9 of 20 | 0.8684 | 1 | 20 (20) | 0 |
| evolved | best_tuned_seed (adabelief_random_search, adam_random_search and adamw_random_search) | 150 | mixture_classification_streaming | final_validation_log_ratio | -0.05619 (over the 11 of 20 task seeds with a value) | [-0.1005, +0.0853] at 0.988 | 8 / 3 / 0 / 9 of 20 | 0.8684 | 1 | 20 (20) | 0 |
| evolved | constants_only | 30 | mixture_classification_streaming | final_validation_log_ratio | -0.002544 (over the 11 of 20 task seeds with a value) | [-0.04919, +0.003498] at 0.988 | 7 / 4 / 0 / 9 of 20 | 0.9423 | 1 | 20 (20) | 0 |
| evolved | constants_only | 150 | mixture_classification_streaming | final_validation_log_ratio | -0.002366 (over the 11 of 20 task seeds with a value) | [-0.1569, +0.03322] at 0.988 | 8 / 3 / 0 / 9 of 20 | 0.8684 | 1 | 20 (20) | 0 |

### Secondary, not adjusted across tables: the two primary comparisons on the held-out families after the update scale of every rule was retuned on the retuning problems of the family

| candidate | comparator | steps | family | score field | median over task seeds | two-sided interval (achieved confidence) | lower / higher / equal / without a rule, of N task seeds | one-sided sign test p | Holm-adjusted within this table (4 rows) | task seeds (runs) | runs in which a rule was not valid before held-out scoring |
|---|---|---|---|---|---|---|---|---|---|---|---|
| evolved | best_tuned_seed (adabelief_random_search, adam_random_search and adamw_random_search) | 30 | mixture_classification_streaming | final_validation_log_ratio | +0.009049 (over the 11 of 20 task seeds with a value) | [+0.003284, +0.02472] at 0.988 | 1 / 10 / 0 / 9 of 20 | 1 | 1 | 20 (20) | 0 |
| evolved | best_tuned_seed (adabelief_random_search, adam_random_search and adamw_random_search) | 150 | mixture_classification_streaming | final_validation_log_ratio | +0.008404 (over the 11 of 20 task seeds with a value) | [-0.008994, +0.04947] at 0.988 | 3 / 8 / 0 / 9 of 20 | 0.9998 | 1 | 20 (20) | 0 |
| evolved | constants_only | 30 | mixture_classification_streaming | final_validation_log_ratio | -0.001224 (over the 11 of 20 task seeds with a value) | [-0.006861, +0.03562] at 0.988 | 6 / 5 / 0 / 9 of 20 | 0.9793 | 1 | 20 (20) | 0 |
| evolved | constants_only | 150 | mixture_classification_streaming | final_validation_log_ratio | -0.000611 (over the 11 of 20 task seeds with a value) | [-0.00349, +0.04219] at 0.988 | 6 / 5 / 0 / 9 of 20 | 0.9793 | 1 | 20 (20) | 0 |

### Secondary, not adjusted across tables: the constants_only rule against the best tuned seed at the training horizon on the training families

| candidate | comparator | steps | family | score field | median over task seeds | two-sided interval (achieved confidence) | lower / higher / equal / without a rule, of N task seeds | one-sided sign test p | Holm-adjusted within this table (2 rows) | task seeds (runs) | runs in which a rule was not valid before held-out scoring |
|---|---|---|---|---|---|---|---|---|---|---|---|
| constants_only | best_tuned_seed (adabelief_random_search, adam_random_search and adamw_random_search) | 30 | teacher_student_streaming | final_validation_log_ratio | +0.1051 | [+0.03109, +0.1384] at 0.959 | 3 / 17 / 0 / 0 of 20 | 0.9998 | 1 | 20 (20) | 0 |
| constants_only | best_tuned_seed (adabelief_random_search, adam_random_search and adamw_random_search) | 30 | least_squares | final_validation_log_ratio | +1.745 | [+0.5715, +3.359] at 0.959 | 2 / 18 / 0 / 0 of 20 | 1 | 1 | 20 (20) | 0 |

## Runs

| task seed | search seed | best tuned seed (problems it was chosen on) | evolved rule | constants_only rule | the run alone: Holm-adjusted p-values of its claims (signed-rank tests over its problems) | rules with no candidate valid on the selection problems | code changed during the run |
|---|---|---|---|---|---|---|---|
| 80 | 80 | adabelief_random_search (on the selection problems) | structurally new, complexity 18; 2400 of 2400 rules run | not structurally new, complexity 33; 2400 of 2400 rules run | `lower_than_the_best_tuned_seed` 0.9998; `lower_than_constants_only` 0.04816 | evolved | no |
| 81 | 81 | adamw_random_search (on the selection problems) | structurally new, complexity 14; 2400 of 2400 rules run | not structurally new, complexity 32; 2400 of 2400 rules run | `lower_than_the_best_tuned_seed` 0.9789; `lower_than_constants_only` 0.5627 | sgd_random_search and evolved | no |
| 82 | 82 | adabelief_random_search (on the selection problems) | structurally new, complexity 10; 2400 of 2400 rules run | not structurally new, complexity 32; 2400 of 2400 rules run | `lower_than_the_best_tuned_seed` 1; `lower_than_constants_only` 1 | evolved | no |
| 83 | 83 | adabelief_random_search (on the selection problems) | structurally new, complexity 11; 2400 of 2400 rules run | not structurally new, complexity 5; 2400 of 2400 rules run | `lower_than_the_best_tuned_seed` 1; `lower_than_constants_only` 0.1119 | none | no |
| 84 | 84 | adam_random_search (on the selection problems) | structurally new, complexity 9; 2400 of 2400 rules run | not structurally new, complexity 5; 2400 of 2400 rules run | `lower_than_the_best_tuned_seed` 0.9996; `lower_than_constants_only` 0.01107 | none | no |
| 85 | 85 | adabelief_random_search (on the selection problems) | not structurally new, complexity 12; 2400 of 2400 rules run | not structurally new, complexity 8; 2400 of 2400 rules run | `lower_than_the_best_tuned_seed` 1; `lower_than_constants_only` 1 | none | no |
| 86 | 86 | adabelief_random_search (on the selection problems) | structurally new, complexity 13; 2400 of 2400 rules run | not structurally new, complexity 32; 2400 of 2400 rules run | `lower_than_the_best_tuned_seed` 1; `lower_than_constants_only` 1 | evolved | no |
| 87 | 87 | adabelief_random_search (on the selection problems) | structurally new, complexity 17; 2400 of 2400 rules run | not structurally new, complexity 5; 2400 of 2400 rules run | `lower_than_the_best_tuned_seed` 0.9996; `lower_than_constants_only` 0.08415 | sgd_random_search and evolved | no |
| 88 | 88 | adabelief_random_search (on the selection problems) | structurally new, complexity 6; 2400 of 2400 rules run | not structurally new, complexity 5; 2400 of 2400 rules run | `lower_than_the_best_tuned_seed` 0.9856; `lower_than_constants_only` 0.3717 | none | no |
| 89 | 89 | adabelief_random_search (on the selection problems) | structurally new, complexity 9; 2400 of 2400 rules run | not structurally new, complexity 33; 2400 of 2400 rules run | `lower_than_the_best_tuned_seed` 1; `lower_than_constants_only` 1 | none | no |
| 90 | 90 | adabelief_random_search (on the selection problems) | structurally new, complexity 14; 2400 of 2400 rules run | not structurally new, complexity 5; 2400 of 2400 rules run | `lower_than_the_best_tuned_seed` 0.876; `lower_than_constants_only` 0.08171 | evolved | no |
| 91 | 91 | adabelief_random_search (on the selection problems) | structurally new, complexity 12; 2400 of 2400 rules run | not structurally new, complexity 33; 2400 of 2400 rules run | `lower_than_the_best_tuned_seed` 1; `lower_than_constants_only` 1 | none | no |
| 92 | 92 | adabelief_random_search (on the selection problems) | structurally new, complexity 11; 2400 of 2400 rules run | not structurally new, complexity 5; 2400 of 2400 rules run | `lower_than_the_best_tuned_seed` 1; `lower_than_constants_only` 1 | none | no |
| 93 | 93 | adabelief_random_search (on the selection problems) | structurally new, complexity 23; 2400 of 2400 rules run | not structurally new, complexity 5; 2400 of 2400 rules run | `lower_than_the_best_tuned_seed` 1; `lower_than_constants_only` 1 | evolved | no |
| 94 | 94 | adabelief_random_search (on the selection problems) | structurally new, complexity 10; 2400 of 2400 rules run | not structurally new, complexity 8; 2400 of 2400 rules run | `lower_than_the_best_tuned_seed` 1; `lower_than_constants_only` 1 | none | no |
| 95 | 95 | adabelief_random_search (on the selection problems) | structurally new, complexity 11; 2400 of 2400 rules run | not structurally new, complexity 33; 2400 of 2400 rules run | `lower_than_the_best_tuned_seed` 1; `lower_than_constants_only` 1 | sgd_random_search and evolved | no |
| 96 | 96 | adabelief_random_search (on the selection problems) | structurally new, complexity 12; 2400 of 2400 rules run | not structurally new, complexity 14; 2400 of 2400 rules run | `lower_than_the_best_tuned_seed` 1; `lower_than_constants_only` 0.3336 | evolved | no |
| 97 | 97 | adabelief_random_search (on the selection problems) | structurally new, complexity 33; 2400 of 2400 rules run | not structurally new, complexity 33; 2400 of 2400 rules run | `lower_than_the_best_tuned_seed` 0.9579; `lower_than_constants_only` 0.4517 | none | no |
| 98 | 98 | adabelief_random_search (on the selection problems) | structurally new, complexity 8; 2400 of 2400 rules run | not structurally new, complexity 8; 2400 of 2400 rules run | `lower_than_the_best_tuned_seed` 1; `lower_than_constants_only` 1 | none | no |
| 99 | 99 | adabelief_random_search (on the selection problems) | structurally new, complexity 11; 2400 of 2400 rules run | not structurally new, complexity 33; 2400 of 2400 rules run | `lower_than_the_best_tuned_seed` 0.9888; `lower_than_constants_only` 0.1618 | none | no |

## Rules of the evolutions

task seed 80 (search seed 80), evolved:

```
n6 = 0.9029165941637233*state_0 + -0.0035680958682682336*parameter + 1.3091301439451517*gradient + 0.0009814431640573617*1.4468483944832866*loss
parameter_update = -0.002513309966000733*loss + -0.16549170505218247*(0.7613898461149916*gradient + 0.8688504894820553*n6)
next_state_0 = -0.0016909185971287193*previous_loss + 0.9452330882565355*n6
```

task seed 80 (search seed 80), constants_only:

```
n30 = 0.9*state_0 + 0.09999999999999998*gradient
n32 = 0.999*state_1 + 0.0013984177837960507*square(gradient)
parameter_update = -0.001*parameter + -0.1*n30 * reciprocal(1 + -1*exp(-0.10536051565782628*step)) * reciprocal(1e-08 + sqrt(n32 * reciprocal(1 + -1*exp(-0.0010005003335835344*step))))
next_state_0 = n30
next_state_1 = n32
```

task seed 81 (search seed 81), evolved:

```
n6 = 0.917660972831877*state_0 + 1.412382257192996*gradient
n7 = 0.377588687863564*gradient + 0.9800312747234561*1.0565024614611462*n6
parameter_update = -0.13134436743351074*n7 + 0.0006325286820163141*parameter
next_state_0 = 0.9122290814066715*n6 + 0.00014979038897897705*n7
```

task seed 81 (search seed 81), constants_only:

```
n18 = 0.8692053718460089*state_0 + 0.09999999999999998*gradient
n20 = 0.9992100877790212*state_1 + 0.0010000000000000009*square(gradient)
parameter_update = -0.1*n18 * reciprocal(1 + -1*exp(-0.10536051565782628*step)) * reciprocal(1e-08 + sqrt(n20 * reciprocal(1 + -1*exp(-0.0010005003335835344*step))))
next_state_0 = n18
next_state_1 = n20
```

task seed 82 (search seed 82), evolved:

```
n6 = 0.0010998052509969519 + 0.9246823808674086*state_0 + 2.5756193899705213*gradient
parameter_update = -0.0009006992670298929 + -0.12218512644977093*(-0.0036657140152418083*state_2 + 0.9492304105585054*gradient + 0.962931220019121*n6)
next_state_0 = -0.00283771769019417*parameter + 0.8394384107495609*n6
next_state_2 = sign(-0.010572988985474348)
```

task seed 82 (search seed 82), constants_only:

```
n18 = 0.8541747271052161*state_0 + 0.09999999999999998*gradient
n20 = 0.999*state_1 + 0.0006249314374156766*square(gradient)
parameter_update = -0.1*n18 * 0.7894878954911114*reciprocal(1 + -1*exp(-0.10536051565782628*step)) * reciprocal(1e-08 + sqrt(n20 * reciprocal(1 + -1*exp(-0.0010005003335835344*step))))
next_state_0 = n18
next_state_1 = n20
```

task seed 83 (search seed 83), evolved:

```
n6 = 0.8531197263308231*state_0 + 1.4449251671914238*gradient
parameter_update = -0.11247975784331661*(0.009779274376698123 + 0.928462334548906*gradient + 0.9331964183940115*n6)
next_state_0 = 0.0013584472316181043 + 0.00022153899005056447*gradient + 0.9769969937167747*n6
```

task seed 83 (search seed 83), constants_only:

```
n5 = 0.6878650852347625*state_0 + 1.0319871462874473*gradient
parameter_update = -0.0008830071063001663 + -0.27495610347834404*n5
next_state_0 = 0.00013758690593564929 + 0.9573115039141014*n5
```

task seed 84 (search seed 84), evolved:

```
n6 = 0.8769201647061005*state_0 + 1.864219968488249*gradient
parameter_update = 0.004266638506260994*parameter + -0.13717140136513759*(0.0010018087835908605 + 0.42685594420001366*gradient + 0.9529357866861312*n6)
next_state_0 = tanh(0.9185178019582478*n6)
```

task seed 84 (search seed 84), constants_only:

```
n5 = 0.9*state_0 + 1.1713135242916886*gradient
parameter_update = -0.2678274028296019*n5
next_state_0 = 0.7212245147222459*n5
```

task seed 85 (search seed 85), evolved:

```
n6 = 0.8771761154606897*state_0 + 1.5290129393629546*gradient
parameter_update = -0.00205666218593865 + -0.1051747945782954*(0.7779432556249387*gradient + 0.9219675761707329*n6)
next_state_0 = n6
```

task seed 85 (search seed 85), constants_only:

```
n6 = 0.9*state_0 + 1.2909847509428334*gradient
parameter_update = -0.1250399146118994*(0.017536042184036326 + 0.6534266360697176*gradient + 0.92156253132826*n6)
next_state_0 = 0.9724641039096937*n6
```

task seed 86 (search seed 86), evolved:

```
n6 = 0.9061431422438992*state_0 + 1.4877083371799107*gradient
parameter_update = 0.00017583440801409816*parameter + -0.12165427578994184*(-0.0006270142610330118*state_1 + 0.7865508127237626*gradient + 0.9919572749280915*n6) + 0.007317490890348993*loss
next_state_0 = 0.8875779654386474*n6
next_state_1 = 0
```

task seed 86 (search seed 86), constants_only:

```
n18 = 0.7635117949719038*state_0 + 0.09999999999999998*gradient
n20 = 0.999*state_1 + 0.0006890269125728244*square(gradient)
parameter_update = -0.1*n18 * reciprocal(1 + -1*exp(-0.11983952350170579*step)) * 0.8523122259928927*reciprocal(1e-08 + sqrt(1.2290973325740273*n20 * reciprocal(1 + -1*exp(-0.0010005003335835344*step))))
next_state_0 = n18
next_state_1 = 0.8203806295868291*n20
```

task seed 87 (search seed 87), evolved:

```
n6 = -0.002173762870782008*state_1 + 0.8710164582587228*state_0 + 1.0572915455169254*gradient
parameter_update = 0.000897959036491465*n6 + -0.10833759539897724*(0.9373395256122058*gradient + 0.9189319006986642*n6 + 0.929750290610009*1.0489035544152594*n6)
next_state_0 = 0.9445503180101331*n6
next_state_1 = -0.0023896322530570823*state_0 + 0.00031342814774706657*step
```

task seed 87 (search seed 87), constants_only:

```
n5 = 0.8186635485287838*state_0 + 1.383157323042384*gradient
parameter_update = -0.17661850601714268*n5
next_state_0 = 0.0017824923138587826 + 0.8704891082776793*n5
```

task seed 88 (search seed 88), evolved:

```
n5 = 0.8062946371600744*state_0 + 1.7143802209745589*gradient
parameter_update = -0.20017128466615297*n5
next_state_0 = tanh(-0.00030445519202368506*parameter + 0.8914254887968646*n5)
```

task seed 88 (search seed 88), constants_only:

```
n5 = 0.00026041564834255505 + 0.9123245091384964*state_0 + 1.8547746241102971*gradient
parameter_update = -0.000228226471078917 + -0.179626866713577*n5
next_state_0 = -0.0011073497804867055 + 0.7633282195481457*n5
```

task seed 89 (search seed 89), evolved:

```
n6 = 0.8781801345919646*state_0 + 2.1214003768795626*gradient
parameter_update = 0.01297792979753025*parameter + -0.09117922572573599*tanh(0.6911586744155996*gradient + 0.9616275531550224*n6)
next_state_0 = clamp(0.9286957060916635*n6)
```

task seed 89 (search seed 89), constants_only:

```
n42 = 0.7024239078888139*state_0 + 0.17223159773057808*gradient
n44 = 1e-16 + 0.9990279007207502*state_1 + 0.0010221367420515683*square(0.6588586483799708*gradient + -1.2244436938350511*n42)
parameter_update = -0.0562429155258461*0.5282377743680917*0.8707991663281166*n42 * 1.580885994714181*reciprocal(1 + -1*exp(-0.04116258020170606*step)) * 0.9726568748292479*reciprocal(1e-16 + 3.5567808666323653*sqrt(0.7357274647904289*1.1200686201854064*n44 * 0.6477350817681408*reciprocal(1 + -1*exp(-0.0003641046877102627*step))))
next_state_0 = 0.8498204456806489*n42
next_state_1 = 0.5225223803363095*n44
```

task seed 90 (search seed 90), evolved:

```
n6 = tanh(0.8362021231202721*state_0 + 1.1621522997032698*gradient)
n7 = 0.0006584915752647996*state_2 + 0.6298027674525584*gradient + 0.948240803472654*n6
parameter_update = clamp(0.00048164901682676617*state_1 + 0.006009108956766781*parameter + -0.20004144003821636*n7)
next_state_0 = 0.973227492637408*n6
next_state_1 = exp(-0.00016508286385962155*state_2 + -0.0011443630284634382*state_0 + 0.001336578135144346*n7)
next_state_2 = 0
```

task seed 90 (search seed 90), constants_only:

```
n5 = 0.8164250890708309*state_0 + 2.1620932338066003*gradient
parameter_update = -0.12555012562679346*n5
next_state_0 = 0.892895778882243*n5
```

task seed 91 (search seed 91), evolved:

```
n6 = 0.8309094825521527*state_0 + 1.8207210509477996*gradient
parameter_update = 0.01041194376718953*parameter + -0.12333064878256868*(0.4022741093966659*gradient + -0.002064760044249854*tanh(n6) + 0.9579742994479727*n6)
next_state_0 = tanh(n6)
```

task seed 91 (search seed 91), constants_only:

```
n42 = 0.6430493645494482*state_0 + 0.18240921231266286*gradient
n44 = 1e-16 + 0.9978319767410192*state_1 + 0.001180813834114074*square(0.4943722413687568*gradient + -1.0820902923934599*n42)
parameter_update = -0.06813437263468032*0.6881105213841288*n42 * 0.5949958574383258*reciprocal(1 + -0.8927323201903704*exp(-0.14145550824856165*step)) * 0.980322107813056*reciprocal(1e-16 + 0.6604034031096064*sqrt(2.390643255972686*n44 * 0.6942855478555836*reciprocal(1 + -1*exp(-0.0013335685116070634*step))))
next_state_0 = 0.8824535065318563*n42
next_state_1 = 0.909580275584524*n44
```

task seed 92 (search seed 92), evolved:

```
n6 = -0.0034598662778061434*state_1 + 0.847037841837629*state_0 + 2.0531340670871745*gradient
parameter_update = -0.08465952826607279*(1.332968486707518*gradient + 0.9124883512991797*n6)
next_state_0 = 0.0002025227717732201*state_1 + 0.9533838509414572*n6
next_state_1 = -0.0023989774816329796*state_0
```

task seed 92 (search seed 92), constants_only:

```
n5 = -0.00374535976546075 + 0.9268163786128468*state_0 + 2.760642842952777*gradient
parameter_update = -0.1*n5
next_state_0 = 0.7711290470587544*n5
```

task seed 93 (search seed 93), evolved:

```
n6 = 0.003100846081840769 + 0.0004914530084575995*loss + 1.904326629405689*gradient + 0.008995448529916333*0 + 0.7743119539673375*state_0
n7 = 0.006075065871845074 + 0.0011686250623674703*sign(0.0012985084252191096*gradient + 0.0012985084252191096*gradient) + 0.8826340676838837*n6 + 0.9811181085214694*(0.0010983718486022283*loss + gradient)
parameter_update = -0.00014080934055595622 + -0.1314452300455958*n7
next_state_0 = 0.9996421954514596*n6 + -0.00029642453253944185*n7
next_state_1 = 0
next_state_2 = sign(0.0012985084252191096*gradient + 0.0012985084252191096*gradient)
```

task seed 93 (search seed 93), constants_only:

```
n5 = 0.8589226972147233*state_0 + 1.2369726233062184*gradient
parameter_update = -0.1888461307350356*n5
next_state_0 = 0.8260180524450774*n5
```

task seed 94 (search seed 94), evolved:

```
n6 = 0.8761643283677545*state_0 + 1.577808550337375*gradient
parameter_update = tanh(-0.1*(0.5371970237837882*gradient + 0.9055918921855829*1.0356041147990047*n6))
next_state_0 = 0.9558256663068202*n6
```

task seed 94 (search seed 94), constants_only:

```
n6 = 0.0022246243412590303 + 0.8232500164847647*state_0 + 1.0090000475228682*gradient
parameter_update = -0.12341053215689553*(-0.008878108059214004 + gradient + 0.9639569299034849*n6)
next_state_0 = 1.0699537746633185*n6
```

task seed 95 (search seed 95), evolved:

```
n5 = 0.9137776794299065*state_0 + 1.4234458361228717*gradient
parameter_update = 0.014340642777175318*state_0 + -0.26426855762730544*n5 + 0.014340642777175318*state_0
next_state_0 = tanh(-0.00035500147466108206 + 0.8405799148058313*n5)
```

task seed 95 (search seed 95), constants_only:

```
n42 = 0.9*state_0 + 0.09999999999999998*gradient
n44 = 1e-16 + 0.999*state_1 + 0.0010000000000000009*square(gradient + -1*n42)
parameter_update = -0.1*n42 * reciprocal(1 + -1*exp(-0.10536051565782628*step)) * reciprocal(1e-16 + sqrt(n44 * reciprocal(1 + -1*exp(-0.0009575865367083629*step))))
next_state_0 = 0.8046408094991848*n42
next_state_1 = n44
```

task seed 96 (search seed 96), evolved:

```
n5 = -0.0028783840419855343*state_2 + 0.8955878011817233*state_0 + 0.003625347386021427*previous_loss + 2.842509472924813*gradient
parameter_update = -0.0015339372874519056*previous_loss + 0.0012094247217561839*parameter + -0.11832359227663017*n5
next_state_0 = clamp(-0.00047623648509420417*state_1 + -0.0015688210768380906*state_0 + -0.0018751639494389522*parameter + 0.8266729777237388*n5)
next_state_1 = 0.01015170903870075
next_state_2 = 0
```

task seed 96 (search seed 96), constants_only:

```
n9 = state_1 + square(gradient)
parameter_update = -0.36241565567501305*gradient * reciprocal(1e-10 + 1.322177573333166*sqrt(n9))
next_state_1 = n9
```

task seed 97 (search seed 97), evolved:

```
n42 = 0.8814178878223595*state_0 + 0.09164164110775017*gradient
n44 = 1e-16 + 0.9980617775890365*state_1 + 0.0028526771454166064*square(2.0532334246776247*gradient + -5.114131235594776*0.8322831319571359*n42)
parameter_update = -0.13536623849617932*0.4645881184577981*1.5464801992355264*n42 * 2.3017449386712605*reciprocal(1) * 1.0968133746372826*reciprocal(1e-16 + 0.9515125629898228*sqrt(0.000965622981238417*previous_loss + 0.8180911193217723*-0.6475543619307287*n44 * 0.5040414752876495*reciprocal(1 + -1.065792907457015*exp(0.0013322340493068464*step))))
next_state_0 = 0.8325177768940304*n42
next_state_1 = 0.9750462736906241*n44
```

task seed 97 (search seed 97), constants_only:

```
n42 = 0.9318191613211132*state_0 + 0.1531092047266937*gradient
n44 = 1e-16 + 0.998007930589191*state_1 + 0.0007589621004606446*square(0.938800669205669*gradient + -1.6490746279849053*n42)
parameter_update = -0.048093951876613944*0.6644102649209127*0.8333651609812907*n42 * 0.8473171445141174*reciprocal(1 + -0.6197540522330647*exp(-0.06838453822152059*step)) * 1.7434168723922976*reciprocal(1e-16 + 0.7880914176109375*sqrt(0.93768172463139*0.6949544046312502*n44 * 1.3204545355025996*reciprocal(1 + -1*exp(-0.0014806701714937742*step))))
next_state_0 = 0.7948331135514992*n42
next_state_1 = 0.9258741351064339*n44
```

task seed 98 (search seed 98), evolved:

```
n5 = 0.8518743024947668*state_0 + 0.9572568500733932*gradient + -0.00015340131476537485*0.004913386505379153
parameter_update = 0.0014769611065833055*previous_loss + -0.30079919650829906*n5
next_state_0 = tanh(-0.004835497923130982*loss + 0.8093300417212164*n5)
next_state_1 = 0.004913386505379153
```

task seed 98 (search seed 98), constants_only:

```
n6 = 0.9063917257729648*state_0 + 1.3380170233407735*gradient
parameter_update = -0.11708353459596775*(gradient + 0.9*n6)
next_state_0 = 0.8536520604973005*n6
```

task seed 99 (search seed 99), evolved:

```
n6 = tanh(0.8179898929128291*state_0 + 2.6683806507320034*gradient + 0.00011307503178617255*0)
parameter_update = 0.00011330604734512485*previous_loss + 0.006628036154371341*parameter + -0.11696679945186866*(0.8449656086313743*gradient + 0.9590402369083671*n6)
next_state_0 = 0.9384759684051022*n6
next_state_2 = 0
```

task seed 99 (search seed 99), constants_only:

```
n42 = 0.9*state_0 + 0.09999999999999998*gradient
n44 = 1e-16 + 0.999*state_1 + 0.0010000000000000009*square(gradient + -1*n42)
parameter_update = -0.1*n42 * reciprocal(1 + -1*exp(-0.10536051565782628*step)) * reciprocal(1e-16 + 0.7586587705866539*sqrt(0.7370278359482013*n44 * 1.1579507188609117*reciprocal(1 + -1*exp(-0.0010005003335835344*step))))
next_state_0 = 0.9124732367885858*n42
next_state_1 = n44
```

## Pilot runs: their results enter no claim and no table

Section 5 of `docs/preregistration_update_rules.md`: the pilot enters no claim and no table, and its directories are never given to the summary script. Below is the primary analysis of each pilot run alone, `primary_analysis` of its `summary.json` as the run wrote it, read from the committed copy of the run. These are tests over the held-out problems of one run (section 2, "One run"), not claims over task seeds.

### Pilot run at task seed 70 (search seed 70)

- commit 35d7cab7a61b20a7ee2e1fd5c49f2d0677cf15e2; committed copy `results/update_rules/pilot/task_seed_70_search_seed_70/`
- candidate `evolved`, comparison held_out_30_steps, families teacher_student_streaming, least_squares, score field final_validation_log_ratio, level 0.05; candidate valid on the selection problems: True
- `lower_than_the_best_tuned_seed`: comparator adabelief_random_search; teacher_student_streaming Hodges-Lehmann estimate 0.1525, one-sided p 0.9376; least_squares Hodges-Lehmann estimate -0.5826, one-sided p 0.08295; intersection-union p 0.9376; Holm-adjusted p 0.9376; holds at the level: False (the Holm-adjusted p-value is above the level 0.05)
- `lower_than_constants_only`: comparator constants_only; teacher_student_streaming Hodges-Lehmann estimate -0.05165, one-sided p 0.1668; least_squares Hodges-Lehmann estimate -3.407, one-sided p 1.819e-12; intersection-union p 0.1668; Holm-adjusted p 0.3336; holds at the level: False (the Holm-adjusted p-value is above the level 0.05)

```json
{
 "candidate": "evolved",
 "comparison": "held_out_30_steps",
 "families": [
  "teacher_student_streaming",
  "least_squares"
 ],
 "score_field": "final_validation_log_ratio",
 "level": 0.05,
 "available": true,
 "reason": null,
 "candidate_valid_on_selection_problems": true,
 "claims": {
  "lower_than_the_best_tuned_seed": {
   "comparator": "adabelief_random_search",
   "available": true,
   "reason": null,
   "by_family": {
    "teacher_student_streaming": {
     "problem_count": 40,
     "one_sided_p_candidate_lower": 0.93764180805465,
     "hodges_lehmann": {
      "estimate": 0.15246246391260687,
      "interval": [
       -0.03345141541924068,
       0.3285481427732392
      ],
      "achieved_confidence": 0.9502394321807515,
      "requested_confidence": 0.95,
      "one_sided_upper_bound": 0.30858221739636127,
      "one_sided_upper_bound_achieved_confidence": 0.9513827525670422
     },
     "share_of_problems_candidate_lower": 0.45,
     "candidate_lower_on_problems": 18,
     "candidate_higher_on_problems": 22,
     "candidate_equal_on_problems": 0,
     "discordant_count_candidate_ends_above_initial": 1,
     "discordant_count_comparator_ends_above_initial": 0
    },
    "least_squares": {
     "problem_count": 40,
     "one_sided_p_candidate_lower": 0.08294982236930082,
     "hodges_lehmann": {
      "estimate": -0.5826032559323915,
      "interval": [
       -1.4865710227942754,
       0.28991198375242444
      ],
      "achieved_confidence": 0.9502394321807515,
      "requested_confidence": 0.95,
      "one_sided_upper_bound": 0.09686105849510973,
      "one_sided_upper_bound_achieved_confidence": 0.9513827525670422
     },
     "share_of_problems_candidate_lower": 0.6,
     "candidate_lower_on_problems": 24,
     "candidate_higher_on_problems": 16,
     "candidate_equal_on_problems": 0,
     "discordant_count_candidate_ends_above_initial": 0,
     "discordant_count_comparator_ends_above_initial": 0
    }
   },
   "intersection_union_p_value": 0.93764180805465,
   "hodges_lehmann_estimate_below_zero_in_every_family": false,
   "comparator_valid_on_selection_problems": true,
   "holm_adjusted_p_value": 0.93764180805465,
   "holds_at_level": false,
   "reason_it_does_not_hold": "the Holm-adjusted p-value is above the level 0.05"
  },
  "lower_than_constants_only": {
   "comparator": "constants_only",
   "available": true,
   "reason": null,
   "by_family": {
    "teacher_student_streaming": {
     "problem_count": 40,
     "one_sided_p_candidate_lower": 0.16678311529085477,
     "hodges_lehmann": {
      "estimate": -0.051649943769224826,
      "interval": [
       -0.14597360442677776,
       0.05931520925163869
      ],
      "achieved_confidence": 0.9502394321807515,
      "requested_confidence": 0.95,
      "one_sided_upper_bound": 0.0382821475953764,
      "one_sided_upper_bound_achieved_confidence": 0.9513827525670422
     },
     "share_of_problems_candidate_lower": 0.575,
     "candidate_lower_on_problems": 23,
     "candidate_higher_on_problems": 17,
     "candidate_equal_on_problems": 0,
     "discordant_count_candidate_ends_above_initial": 1,
     "discordant_count_comparator_ends_above_initial": 0
    },
    "least_squares": {
     "problem_count": 40,
     "one_sided_p_candidate_lower": 1.8189894035458565e-12,
     "hodges_lehmann": {
      "estimate": -3.4068704679107995,
      "interval": [
       -4.135449299893464,
       -2.6157410381332955
      ],
      "achieved_confidence": 0.9502394321807515,
      "requested_confidence": 0.95,
      "one_sided_upper_bound": -2.71785951408886,
      "one_sided_upper_bound_achieved_confidence": 0.9513827525670422
     },
     "share_of_problems_candidate_lower": 0.975,
     "candidate_lower_on_problems": 39,
     "candidate_higher_on_problems": 1,
     "candidate_equal_on_problems": 0,
     "discordant_count_candidate_ends_above_initial": 0,
     "discordant_count_comparator_ends_above_initial": 0
    }
   },
   "intersection_union_p_value": 0.16678311529085477,
   "hodges_lehmann_estimate_below_zero_in_every_family": true,
   "comparator_valid_on_selection_problems": true,
   "holm_adjusted_p_value": 0.33356623058170953,
   "holds_at_level": false,
   "reason_it_does_not_hold": "the Holm-adjusted p-value is above the level 0.05"
  }
 }
}
```

### Pilot run at task seed 71 (search seed 71)

- commit 35d7cab7a61b20a7ee2e1fd5c49f2d0677cf15e2; committed copy `results/update_rules/pilot/task_seed_71_search_seed_71/`
- candidate `evolved`, comparison held_out_30_steps, families teacher_student_streaming, least_squares, score field final_validation_log_ratio, level 0.05; candidate valid on the selection problems: False
- `lower_than_the_best_tuned_seed`: comparator adabelief_random_search; teacher_student_streaming Hodges-Lehmann estimate -0.06526, one-sided p 0.195; least_squares Hodges-Lehmann estimate 1.929, one-sided p 1; intersection-union p 1; Holm-adjusted p 1; holds at the level: False (no candidate of the structure search was valid on the selection problems (a failed selection, which the analysis over runs counts as a run without a rule))
- `lower_than_constants_only`: comparator constants_only; teacher_student_streaming Hodges-Lehmann estimate -0.2258, one-sided p 0.005099; least_squares Hodges-Lehmann estimate -2.446, one-sided p 2.728e-12; intersection-union p 0.005099; Holm-adjusted p 0.0102; holds at the level: False (no candidate of the structure search was valid on the selection problems (a failed selection, which the analysis over runs counts as a run without a rule))

```json
{
 "candidate": "evolved",
 "comparison": "held_out_30_steps",
 "families": [
  "teacher_student_streaming",
  "least_squares"
 ],
 "score_field": "final_validation_log_ratio",
 "level": 0.05,
 "available": true,
 "reason": null,
 "candidate_valid_on_selection_problems": false,
 "claims": {
  "lower_than_the_best_tuned_seed": {
   "comparator": "adabelief_random_search",
   "available": true,
   "reason": null,
   "by_family": {
    "teacher_student_streaming": {
     "problem_count": 40,
     "one_sided_p_candidate_lower": 0.19499637000808434,
     "hodges_lehmann": {
      "estimate": -0.06526294864579285,
      "interval": [
       -0.20028305437384186,
       0.09937252735228752
      ],
      "achieved_confidence": 0.9502394321807515,
      "requested_confidence": 0.95,
      "one_sided_upper_bound": 0.06780817962121866,
      "one_sided_upper_bound_achieved_confidence": 0.9513827525670422
     },
     "share_of_problems_candidate_lower": 0.625,
     "candidate_lower_on_problems": 25,
     "candidate_higher_on_problems": 15,
     "candidate_equal_on_problems": 0,
     "discordant_count_candidate_ends_above_initial": 1,
     "discordant_count_comparator_ends_above_initial": 0
    },
    "least_squares": {
     "problem_count": 40,
     "one_sided_p_candidate_lower": 0.9999809349656061,
     "hodges_lehmann": {
      "estimate": 1.9293160121077064,
      "interval": [
       1.0541842727088042,
       2.821153237333194
      ],
      "achieved_confidence": 0.9502394321807515,
      "requested_confidence": 0.95,
      "one_sided_upper_bound": 2.7013765552360725,
      "one_sided_upper_bound_achieved_confidence": 0.9513827525670422
     },
     "share_of_problems_candidate_lower": 0.275,
     "candidate_lower_on_problems": 11,
     "candidate_higher_on_problems": 29,
     "candidate_equal_on_problems": 0,
     "discordant_count_candidate_ends_above_initial": 0,
     "discordant_count_comparator_ends_above_initial": 0
    }
   },
   "intersection_union_p_value": 0.9999809349656061,
   "hodges_lehmann_estimate_below_zero_in_every_family": false,
   "comparator_valid_on_selection_problems": true,
   "holm_adjusted_p_value": 0.9999809349656061,
   "holds_at_level": false,
   "reason_it_does_not_hold": "no candidate of the structure search was valid on the selection problems (a failed selection, which the analysis over runs counts as a run without a rule)"
  },
  "lower_than_constants_only": {
   "comparator": "constants_only",
   "available": true,
   "reason": null,
   "by_family": {
    "teacher_student_streaming": {
     "problem_count": 40,
     "one_sided_p_candidate_lower": 0.005098711578284565,
     "hodges_lehmann": {
      "estimate": -0.2257999199049603,
      "interval": [
       -0.370276567676316,
       -0.06311770358367408
      ],
      "achieved_confidence": 0.9502394321807515,
      "requested_confidence": 0.95,
      "one_sided_upper_bound": -0.09734533466527029,
      "one_sided_upper_bound_achieved_confidence": 0.9513827525670422
     },
     "share_of_problems_candidate_lower": 0.7,
     "candidate_lower_on_problems": 28,
     "candidate_higher_on_problems": 12,
     "candidate_equal_on_problems": 0,
     "discordant_count_candidate_ends_above_initial": 1,
     "discordant_count_comparator_ends_above_initial": 0
    },
    "least_squares": {
     "problem_count": 40,
     "one_sided_p_candidate_lower": 2.7284841053187847e-12,
     "hodges_lehmann": {
      "estimate": -2.4457905842017453,
      "interval": [
       -2.934975912757783,
       -1.9798601652839334
      ],
      "achieved_confidence": 0.9502394321807515,
      "requested_confidence": 0.95,
      "one_sided_upper_bound": -2.0375265103460727,
      "one_sided_upper_bound_achieved_confidence": 0.9513827525670422
     },
     "share_of_problems_candidate_lower": 0.975,
     "candidate_lower_on_problems": 39,
     "candidate_higher_on_problems": 1,
     "candidate_equal_on_problems": 0,
     "discordant_count_candidate_ends_above_initial": 0,
     "discordant_count_comparator_ends_above_initial": 0
    }
   },
   "intersection_union_p_value": 0.005098711578284565,
   "hodges_lehmann_estimate_below_zero_in_every_family": true,
   "comparator_valid_on_selection_problems": true,
   "holm_adjusted_p_value": 0.01019742315656913,
   "holds_at_level": false,
   "reason_it_does_not_hold": "no candidate of the structure search was valid on the selection problems (a failed selection, which the analysis over runs counts as a run without a rule)"
  }
 }
}
```

### Pilot run at task seed 72 (search seed 72)

- commit 35d7cab7a61b20a7ee2e1fd5c49f2d0677cf15e2; committed copy `results/update_rules/pilot/task_seed_72_search_seed_72/`
- candidate `evolved`, comparison held_out_30_steps, families teacher_student_streaming, least_squares, score field final_validation_log_ratio, level 0.05; candidate valid on the selection problems: True
- `lower_than_the_best_tuned_seed`: comparator adabelief_random_search; teacher_student_streaming Hodges-Lehmann estimate 0.2328, one-sided p 0.9999; least_squares Hodges-Lehmann estimate 0.9395, one-sided p 0.9964; intersection-union p 0.9999; Holm-adjusted p 0.9999; holds at the level: False (the Holm-adjusted p-value is above the level 0.05)
- `lower_than_constants_only`: comparator constants_only; teacher_student_streaming Hodges-Lehmann estimate -0.05708, one-sided p 0.1133; least_squares Hodges-Lehmann estimate -0.4014, one-sided p 0.005768; intersection-union p 0.1133; Holm-adjusted p 0.2265; holds at the level: False (the Holm-adjusted p-value is above the level 0.05)

```json
{
 "candidate": "evolved",
 "comparison": "held_out_30_steps",
 "families": [
  "teacher_student_streaming",
  "least_squares"
 ],
 "score_field": "final_validation_log_ratio",
 "level": 0.05,
 "available": true,
 "reason": null,
 "candidate_valid_on_selection_problems": true,
 "claims": {
  "lower_than_the_best_tuned_seed": {
   "comparator": "adabelief_random_search",
   "available": true,
   "reason": null,
   "by_family": {
    "teacher_student_streaming": {
     "problem_count": 40,
     "one_sided_p_candidate_lower": 0.9999460168919541,
     "hodges_lehmann": {
      "estimate": 0.2327531887984467,
      "interval": [
       0.11387758748853732,
       0.4320561524522114
      ],
      "achieved_confidence": 0.9502394321807515,
      "requested_confidence": 0.95,
      "one_sided_upper_bound": 0.3939366308277267,
      "one_sided_upper_bound_achieved_confidence": 0.9513827525670422
     },
     "share_of_problems_candidate_lower": 0.25,
     "candidate_lower_on_problems": 10,
     "candidate_higher_on_problems": 30,
     "candidate_equal_on_problems": 0,
     "discordant_count_candidate_ends_above_initial": 5,
     "discordant_count_comparator_ends_above_initial": 0
    },
    "least_squares": {
     "problem_count": 40,
     "one_sided_p_candidate_lower": 0.9963679672582657,
     "hodges_lehmann": {
      "estimate": 0.9395375756252096,
      "interval": [
       0.321328365038402,
       1.4685048374425334
      ],
      "achieved_confidence": 0.9502394321807515,
      "requested_confidence": 0.95,
      "one_sided_upper_bound": 1.3880981075597054,
      "one_sided_upper_bound_achieved_confidence": 0.9513827525670422
     },
     "share_of_problems_candidate_lower": 0.25,
     "candidate_lower_on_problems": 10,
     "candidate_higher_on_problems": 30,
     "candidate_equal_on_problems": 0,
     "discordant_count_candidate_ends_above_initial": 0,
     "discordant_count_comparator_ends_above_initial": 0
    }
   },
   "intersection_union_p_value": 0.9999460168919541,
   "hodges_lehmann_estimate_below_zero_in_every_family": false,
   "comparator_valid_on_selection_problems": true,
   "holm_adjusted_p_value": 0.9999460168919541,
   "holds_at_level": false,
   "reason_it_does_not_hold": "the Holm-adjusted p-value is above the level 0.05"
  },
  "lower_than_constants_only": {
   "comparator": "constants_only",
   "available": true,
   "reason": null,
   "by_family": {
    "teacher_student_streaming": {
     "problem_count": 40,
     "one_sided_p_candidate_lower": 0.11325377130287961,
     "hodges_lehmann": {
      "estimate": -0.05708385100879018,
      "interval": [
       -0.14369792364289657,
       0.0734570916490147
      ],
      "achieved_confidence": 0.9502394321807515,
      "requested_confidence": 0.95,
      "one_sided_upper_bound": 0.03658053876876932,
      "one_sided_upper_bound_achieved_confidence": 0.9513827525670422
     },
     "share_of_problems_candidate_lower": 0.65,
     "candidate_lower_on_problems": 26,
     "candidate_higher_on_problems": 14,
     "candidate_equal_on_problems": 0,
     "discordant_count_candidate_ends_above_initial": 5,
     "discordant_count_comparator_ends_above_initial": 0
    },
    "least_squares": {
     "problem_count": 40,
     "one_sided_p_candidate_lower": 0.005768425607129757,
     "hodges_lehmann": {
      "estimate": -0.40135279722347006,
      "interval": [
       -0.5774016547535188,
       -0.20212709039870114
      ],
      "achieved_confidence": 0.9502394321807515,
      "requested_confidence": 0.95,
      "one_sided_upper_bound": -0.3010080756360529,
      "one_sided_upper_bound_achieved_confidence": 0.9513827525670422
     },
     "share_of_problems_candidate_lower": 0.8,
     "candidate_lower_on_problems": 32,
     "candidate_higher_on_problems": 8,
     "candidate_equal_on_problems": 0,
     "discordant_count_candidate_ends_above_initial": 0,
     "discordant_count_comparator_ends_above_initial": 0
    }
   },
   "intersection_union_p_value": 0.11325377130287961,
   "hodges_lehmann_estimate_below_zero_in_every_family": true,
   "comparator_valid_on_selection_problems": true,
   "holm_adjusted_p_value": 0.22650754260575923,
   "holds_at_level": false,
   "reason_it_does_not_hold": "the Holm-adjusted p-value is above the level 0.05"
  }
 }
}
```

## Every attempt of the pilot and of the confirmatory runs, as the ledgers record it

### `results/update_rules/pilot_ledger.jsonl`: 3 attempts, 6 entries

Every entry of the attempts below is in the committed ledger `results/update_rules/pilot_ledger.jsonl`; the table gives each attempt, and the list after it the details of every attempt that did not end with a run whose copy was committed and of every attempt with a note of the driver (an attempt judged at the next start of the driver).

| stage | task seed | attempt | commit | started | ended | outcome | exit status | signal | ended by the driver | SIGKILL after SIGTERM | seconds | files changed during the attempt | exit status of the copy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pilot | 70 | 1 | 35d7cab7a61b | 2026-12-27T00:31:15Z | 2026-12-27T00:37:54Z | finished | 0 |  | no | no | 395.1 | none | 0 |
| pilot | 71 | 1 | 35d7cab7a61b | 2026-12-27T00:37:57Z | 2026-12-27T00:45:03Z | finished | 0 |  | no | no | 421.5 | none | 0 |
| pilot | 72 | 1 | 35d7cab7a61b | 2026-12-27T00:45:07Z | 2026-12-27T00:52:40Z | finished | 0 |  | no | no | 449.0 | none | 0 |

### `results/update_rules/runs_ledger.jsonl`: 20 attempts, 40 entries

Every entry of the attempts below is in the committed ledger `results/update_rules/runs_ledger.jsonl`; the table gives each attempt, and the list after it the details of every attempt that did not end with a run whose copy was committed and of every attempt with a note of the driver (an attempt judged at the next start of the driver).

| stage | task seed | attempt | commit | started | ended | outcome | exit status | signal | ended by the driver | SIGKILL after SIGTERM | seconds | files changed during the attempt | exit status of the copy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| confirmatory | 80 | 1 | 35d7cab7a61b | 2026-12-27T01:16:38Z | 2026-12-27T01:23:12Z | finished | 0 |  | no | no | 389.8 | none | 0 |
| confirmatory | 81 | 1 | 35d7cab7a61b | 2026-12-27T01:23:15Z | 2026-12-27T01:30:04Z | finished | 0 |  | no | no | 404.7 | none | 0 |
| confirmatory | 82 | 1 | 35d7cab7a61b | 2026-12-27T01:30:07Z | 2026-12-27T01:36:54Z | finished | 0 |  | no | no | 403.0 | none | 0 |
| confirmatory | 83 | 1 | 35d7cab7a61b | 2026-12-27T01:36:58Z | 2026-12-27T01:43:37Z | finished | 0 |  | no | no | 395.6 | none | 0 |
| confirmatory | 84 | 1 | 35d7cab7a61b | 2026-12-27T01:43:41Z | 2026-12-27T01:50:20Z | finished | 0 |  | no | no | 395.6 | none | 0 |
| confirmatory | 85 | 1 | 35d7cab7a61b | 2026-12-27T01:50:24Z | 2026-12-27T01:57:06Z | finished | 0 |  | no | no | 397.9 | none | 0 |
| confirmatory | 86 | 1 | 35d7cab7a61b | 2026-12-27T01:57:09Z | 2026-12-27T02:03:49Z | finished | 0 |  | no | no | 395.8 | none | 0 |
| confirmatory | 87 | 1 | 35d7cab7a61b | 2026-12-27T02:03:52Z | 2026-12-27T02:10:33Z | finished | 0 |  | no | no | 397.1 | none | 0 |
| confirmatory | 88 | 1 | 35d7cab7a61b | 2026-12-27T02:10:37Z | 2026-12-27T02:17:22Z | finished | 0 |  | no | no | 401.3 | none | 0 |
| confirmatory | 89 | 1 | 35d7cab7a61b | 2026-12-27T02:17:26Z | 2026-12-27T02:24:10Z | finished | 0 |  | no | no | 400.1 | none | 0 |
| confirmatory | 90 | 1 | 35d7cab7a61b | 2026-12-27T02:24:13Z | 2026-12-27T02:30:54Z | finished | 0 |  | no | no | 396.9 | none | 0 |
| confirmatory | 91 | 1 | 35d7cab7a61b | 2026-12-27T02:30:58Z | 2026-12-27T02:37:46Z | finished | 0 |  | no | no | 404.5 | none | 0 |
| confirmatory | 92 | 1 | 35d7cab7a61b | 2026-12-27T02:37:49Z | 2026-12-27T02:44:28Z | finished | 0 |  | no | no | 395.4 | none | 0 |
| confirmatory | 93 | 1 | 35d7cab7a61b | 2026-12-27T02:44:32Z | 2026-12-27T02:51:15Z | finished | 0 |  | no | no | 399.2 | none | 0 |
| confirmatory | 94 | 1 | 35d7cab7a61b | 2026-12-27T02:51:18Z | 2026-12-27T02:57:56Z | finished | 0 |  | no | no | 393.8 | none | 0 |
| confirmatory | 95 | 1 | 35d7cab7a61b | 2026-12-27T02:58:00Z | 2026-12-27T03:04:51Z | finished | 0 |  | no | no | 407.2 | none | 0 |
| confirmatory | 96 | 1 | 35d7cab7a61b | 2026-12-27T03:04:54Z | 2026-12-27T03:11:34Z | finished | 0 |  | no | no | 395.4 | none | 0 |
| confirmatory | 97 | 1 | 35d7cab7a61b | 2026-12-27T03:11:37Z | 2026-12-27T03:18:29Z | finished | 0 |  | no | no | 407.6 | none | 0 |
| confirmatory | 98 | 1 | 35d7cab7a61b | 2026-12-27T03:18:32Z | 2026-12-27T03:25:15Z | finished | 0 |  | no | no | 398.5 | none | 0 |
| confirmatory | 99 | 1 | 35d7cab7a61b | 2026-12-27T03:25:18Z | 2026-12-27T03:31:58Z | finished | 0 |  | no | no | 395.5 | none | 0 |

## Processor of every run

From the `protocol.json` of each run with a committed copy (`environment.cpu_model`, `environment.cpu_instruction_set_flags`, `environment.torch_cpu_capability`; section 7 of the pre-registration).

### Confirmatory runs

| task seed | search seed | cpu_model | cpu_instruction_set_flags holds avx512f | torch_cpu_capability |
|---|---|---|---|---|
| 80 | 80 | Intel(R) Xeon(R) Processor | yes | AVX512 |
| 81 | 81 | Intel(R) Xeon(R) Processor | yes | AVX512 |
| 82 | 82 | Intel(R) Xeon(R) Processor | yes | AVX512 |
| 83 | 83 | Intel(R) Xeon(R) Processor | yes | AVX512 |
| 84 | 84 | Intel(R) Xeon(R) Processor | yes | AVX512 |
| 85 | 85 | Intel(R) Xeon(R) Processor | yes | AVX512 |
| 86 | 86 | Intel(R) Xeon(R) Processor | yes | AVX512 |
| 87 | 87 | Intel(R) Xeon(R) Processor | yes | AVX512 |
| 88 | 88 | Intel(R) Xeon(R) Processor | yes | AVX512 |
| 89 | 89 | Intel(R) Xeon(R) Processor | yes | AVX512 |
| 90 | 90 | Intel(R) Xeon(R) Processor | yes | AVX512 |
| 91 | 91 | Intel(R) Xeon(R) Processor | yes | AVX512 |
| 92 | 92 | Intel(R) Xeon(R) Processor | yes | AVX512 |
| 93 | 93 | Intel(R) Xeon(R) Processor | yes | AVX512 |
| 94 | 94 | Intel(R) Xeon(R) Processor | yes | AVX512 |
| 95 | 95 | Intel(R) Xeon(R) Processor | yes | AVX512 |
| 96 | 96 | Intel(R) Xeon(R) Processor | yes | AVX512 |
| 97 | 97 | Intel(R) Xeon(R) Processor | yes | AVX512 |
| 98 | 98 | Intel(R) Xeon(R) Processor | yes | AVX512 |
| 99 | 99 | Intel(R) Xeon(R) Processor | yes | AVX512 |

### Pilot runs

| task seed | search seed | cpu_model | cpu_instruction_set_flags holds avx512f | torch_cpu_capability |
|---|---|---|---|---|
| 70 | 70 | Intel(R) Xeon(R) Processor | yes | AVX512 |
| 71 | 71 | Intel(R) Xeon(R) Processor | yes | AVX512 |
| 72 | 72 | Intel(R) Xeon(R) Processor | yes | AVX512 |

## Strings that the copies replaced

- `pilot/task_seed_70_search_seed_70` (manifest run task_seed_70_search_seed_70, commit 35d7cab7a61b): no string replaced
- `pilot/task_seed_71_search_seed_71` (manifest run task_seed_71_search_seed_71, commit 35d7cab7a61b): no string replaced
- `pilot/task_seed_72_search_seed_72` (manifest run task_seed_72_search_seed_72, commit 35d7cab7a61b): no string replaced
- `runs/task_seed_80_search_seed_80` (manifest run task_seed_80_search_seed_80, commit 35d7cab7a61b): no string replaced
- `runs/task_seed_81_search_seed_81` (manifest run task_seed_81_search_seed_81, commit 35d7cab7a61b): no string replaced
- `runs/task_seed_82_search_seed_82` (manifest run task_seed_82_search_seed_82, commit 35d7cab7a61b): no string replaced
- `runs/task_seed_83_search_seed_83` (manifest run task_seed_83_search_seed_83, commit 35d7cab7a61b): no string replaced
- `runs/task_seed_84_search_seed_84` (manifest run task_seed_84_search_seed_84, commit 35d7cab7a61b): no string replaced
- `runs/task_seed_85_search_seed_85` (manifest run task_seed_85_search_seed_85, commit 35d7cab7a61b): no string replaced
- `runs/task_seed_86_search_seed_86` (manifest run task_seed_86_search_seed_86, commit 35d7cab7a61b): no string replaced
- `runs/task_seed_87_search_seed_87` (manifest run task_seed_87_search_seed_87, commit 35d7cab7a61b): no string replaced
- `runs/task_seed_88_search_seed_88` (manifest run task_seed_88_search_seed_88, commit 35d7cab7a61b): no string replaced
- `runs/task_seed_89_search_seed_89` (manifest run task_seed_89_search_seed_89, commit 35d7cab7a61b): no string replaced
- `runs/task_seed_90_search_seed_90` (manifest run task_seed_90_search_seed_90, commit 35d7cab7a61b): no string replaced
- `runs/task_seed_91_search_seed_91` (manifest run task_seed_91_search_seed_91, commit 35d7cab7a61b): no string replaced
- `runs/task_seed_92_search_seed_92` (manifest run task_seed_92_search_seed_92, commit 35d7cab7a61b): no string replaced
- `runs/task_seed_93_search_seed_93` (manifest run task_seed_93_search_seed_93, commit 35d7cab7a61b): no string replaced
- `runs/task_seed_94_search_seed_94` (manifest run task_seed_94_search_seed_94, commit 35d7cab7a61b): no string replaced
- `runs/task_seed_95_search_seed_95` (manifest run task_seed_95_search_seed_95, commit 35d7cab7a61b): no string replaced
- `runs/task_seed_96_search_seed_96` (manifest run task_seed_96_search_seed_96, commit 35d7cab7a61b): no string replaced
- `runs/task_seed_97_search_seed_97` (manifest run task_seed_97_search_seed_97, commit 35d7cab7a61b): no string replaced
- `runs/task_seed_98_search_seed_98` (manifest run task_seed_98_search_seed_98, commit 35d7cab7a61b): no string replaced
- `runs/task_seed_99_search_seed_99` (manifest run task_seed_99_search_seed_99, commit 35d7cab7a61b): no string replaced

Strings replaced in the 23 copies: 0.

## Entries of section 8 of the pre-registration

As `docs/preregistration_update_rules.md` holds them in the commit that adds this document.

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


## Reading of the outcome (section 6 of the pre-registration)

Neither claim holds. In the table "Claims over task seeds" of the report above, the column `holds at 0.05` reads `no` for both claims:

- `lower_than_the_best_tuned_seed`: one-sided sign-test p-value 0.9941 in `teacher_student_streaming` and 1 in `least_squares`; claim p-value 1; Holm-adjusted p-value 1. Of the 20 task seeds, 5 are lower, 6 higher, 0 equal and 9 without a rule in `teacher_student_streaming`; 2 are lower, 9 higher, 0 equal and 9 without a rule in `least_squares`.
- `lower_than_constants_only`: one-sided sign-test p-value 0.9423 in `teacher_student_streaming` and 0.9793 in `least_squares`; claim p-value 0.9793; Holm-adjusted p-value 1. Of the 20 task seeds, 7 are lower, 4 higher, 0 equal and 9 without a rule in `teacher_student_streaming`; 6 are lower, 5 higher, 0 equal and 9 without a rule in `least_squares`.

With 20 task seeds a claim holds exactly when at least 15 of them are lower in every training family (section 2 of the pre-registration).

By the table of section 6, this outcome is the row "neither claim holds": the runs show neither claim; this is not evidence that the rules end equally low.

Each of the 20 listed task seeds has a run with a committed copy, and each copy was restored with exit status 0. Each run finished at its first attempt (part "Every attempt of the pilot and of the confirmatory runs, as the ledgers record it"). The 9 task seeds without a rule are 80, 81, 82, 86, 87, 90, 93, 95 and 96. For each of them the report gives the reason "without a rule: no candidate of the evolved search was valid on the selection problems: a failed selection". Such a run has no number (section 2, "Over task seeds", item 1), and its task seed counts as higher in the sign tests of both claims in every training family and in every row of the four secondary tables whose candidate is `evolved`. In the secondary table of the `constants_only` rule against the best tuned seed each of these task seeds has a value, since the constants-only search had a candidate valid on the selection problems in every run; no task seed is without a rule there. No task seed is without a rule by its stops, by a refused restore or by an early end of the runs, and no task seed is equal in a training family.

The five secondary tables of the report are descriptions: they have no level, and none of their rows is a result that holds (section 6).

This document reports no analysis that section 6 does not name, and no deviation of section 8.2 changed an analysis.

Section 9 of the pre-registration says what the runs cannot show, whatever their outcome.

## Exploratory diagnosis of the failed selections (not pre-registered)

After this analysis an exploratory diagnosis, which was not pre-registered, looked into the failed selections of the evolved search; `docs/exploration_failed_selections.md` reports it and `results/update_rules_exploration/` holds its record. It decides nothing about the claims above. By its reading, in a failed run the evolved search settles on variants of one momentum or Nesterov rule whose step lies at the edge of validity on its meta-training problems, and the selection problems of the run hold problems past that edge, mostly `teacher_student_streaming` problems with input dimension 1; whether such a problem fails also depends on the step and on the batches that the rule sees. That the other candidates of a failed run are variants of the kept rule is a hypothesis of that note, since they are not recorded.
