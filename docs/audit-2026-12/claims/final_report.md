# Final README text: report

Final README: /tmp/claude-0/s/053510900313/scratchpad/lead/claims/README_final.md (581 lines, sha256 b6da33946b24956a8167e6243ab436c76c58bf1a64e7da90614ee609599ebea6).
Base: /tmp/claude-0/s/053510900313/scratchpad/lead/claims/README_draft.md (576 lines, sha256 1388bd2e7577b20754fa580d88654cfb8b5157c5e867670e350e887872408c01).
Code: /home/user/wt-claims at 2066118ea3a1f010349c5f31186219126bcb85c9 (read only); the code of 57d8c65 was read from `git -C /home/user/wt-claims show 57d8c65:<file>`, saved in /tmp/claude-0/s/053510900313/scratchpad/lead/claims/revise/code_57d8c65/ and /tmp/claude-0/s/053510900313/scratchpad/lead/claims/revise/evolve_update_rules_57d8c65.py.
All scripts and outputs named below are in /tmp/claude-0/s/053510900313/scratchpad/lead/claims/revise/ unless a full path is given.

## What changed

- `diff README_draft.md README_final.md` has hunks only between draft lines 269 and 358 (final lines 269 to 363).
- Lines 1-252 and everything from `### Graph VAE on update-rule graphs` to the end are byte-identical to the draft (checked with `diff` on `head -252` and on `sed -n '/^### Graph VAE on update-rule graphs/,$p'`).
- The headings are unchanged: `### Why it exists` (247), `### What it is` (253), `### Results on the first benchmark (commit 57d8c65)` (288), `### Graph VAE on update-rule graphs` (366).
- "Why it exists" (247-251) is unchanged from the draft, which has it unchanged from /home/user/wt-claims/README.md (the draft-to-worktree diff starts at worktree line 257). No verdict concerned it and I did not re-verify it (the verifier did not run scripts/diagnose_offspring_validity.py at 15d6546 either).
- The table (294-301) and the sentence that it describes 57d8c65 (289) are unchanged.
- No sentence was removed as unverifiable: the verification has no "unverifiable" verdict.

## Source of every changed or added sentence (final line numbers)

### Corrections of "wrong" verdicts (each checked; each holds)

- 283-285 (draft 283, wrong). Draft: "It writes its files to ... and prints the selected rules, the tests by family and the result of the primary analysis."
  - 283 "It writes its files to `artifacts/update_rules/task_seed_0_search_seed_0` under the current directory.": evolve_update_rules.py:2530-2532 builds `os.path.join("artifacts", "update_rules", f"task_seed_{t}_search_seed_{s}")` when `--output-dir` is not given (help text at 2455-2457), a relative path.
  - 284 "It prints the rules selected from the two evolutions, the name of the best tuned seed rule and the result of the primary analysis.": `_print_run_results` (2962-3003) prints `evolution_record["rule"]` for each entry of `summary["evolutions"]`, then "best tuned seed rule on the ... problems: <name> (one of N tuned seed rules)", and ends with `_print_primary_analysis`.
  - 285 "For each horizon it prints the median log ratio of the `--selection-objective` score of every rule in every family and the three least favorable tests of the rules of the two evolutions in every family, also after the update scale is retuned on each held-out family.": `_print_comparison` (2213-2306) prints the median of `SCORE_FIELD_BY_SELECTION_OBJECTIVE[selection_objective]` for every rule of `comparison["rules"]` and family, and for each name in `candidate_names` and family the first 3 tests sorted by one-sided p in reverse (`[:3]`). `candidate_names` is `[name for name in RULE_NAME_BY_SEARCH_MODE.values() if name in rules]` (3031), that is `evolved` and `constants_only` (432). `_print_run_results` calls it for every horizon of `summary["comparison"]` and of each family of `summary["comparison_update_scale_retuned"]` (2987-3002). /tmp/claude-0/s/053510900313/scratchpad/lead/claims/work/ci_small_run.stdout shows this output.
  - Spelling "favorable", as in the code (`least_favorable_comparisons`) and the README's "favors" (line 87); the verifier wrote "favourable".
- 306 (draft 304, wrong): "In every row of the table the evolved rule ends with a higher validation ratio than the best tuned seed." This is the verifier's alternative correction. Checked against the six rows: 0.895 > 0.697, 1.302 > 0.720, 0.749 > 0.743, 0.848 > 0.756, 0.743 > 0.627, 1.117 > 0.641. I did not use the first alternative ("higher ... on 34 or more of 40 problems"), because summary.json stores only how often the evolved rule is lower, so ties cannot be excluded.
- 308-309 (draft 306, wrong), split into two sentences.
  - 308: the seeds above 1 at 150 steps in run 0 are momentum 2.5094, Adam 1.3243, AdamW 1.3057, AdaBelief 1.3631 and Lion 1.0748; SGD 0.7202, sign-SGD 0.7618, Nesterov 0.8359, Adagrad 0.7901 and RMSProp 0.7996 are below. Source: read_run0_summary.out (`python -I read_run0_summary.py`, which prints /tmp/claude-0/s/053510900313/scratchpad/baseline_run0/summary.json).
  - 309: final-validation tests at 150 steps in the same file: momentum 13/40 (p 0.314), Adam 19/40 (p 0.879), AdamW 19/40 (p 0.973), AdaBelief 22/40 (p 0.295), Lion 10/40 (p 3.79e-4). The 57d8c65 test is two-sided (`wilcoxon(evolved, seed_values)`, key `wilcoxon_two_sided_p`, evolve_update_rules_57d8c65.py:392-399). I wrote "its two-sided validation tests against the first four give p >= 0.29" in place of the verifier's "it does not differ from the first four", because a test with p >= 0.29 does not show that there is no difference.
- 311 (draft 308, wrong): the verifier's correction, with "and" in place of ";" inside the brackets and "of run 0" added. Source: /tmp/claude-0/s/053510900313/scratchpad/audit/tasks_verify/v12_regression_fixed.out (78 valid pairs, Spearman 0.81; best 10 by area -0.72; these are the 8 meta-training problems of run 0, as line 355 says) and the tuned-seed correlations of line 312 (-0.20, -0.61, -0.25).
- 327 (draft 324, wrong): 76% becomes 77%. percentages.out (my computation, `python -I -c ...`): gap 0.0894623; seed 0 0.7682 (0.7673 to 0.7691 over the rounding interval of 0.6079), seed 1 0.5011, seed 2 0.3230, mean 0.5308. Inputs: AdaBelief -0.4290209 and evolved -0.518483 mean training-area log ratios (read_run0_summary.out).
- 331 (draft 327, wrong): the verifier's correction, verbatim. /tmp/claude-0/s/053510900313/scratchpad/audit/core/q3_paired_arms.out: 0.6419, 0.6405, 0.6553 against 0.6079, 0.6226, 0.6326; weights-only faster on 33/40 (p 2.28e-7), 34/40 (1.06e-6), 29/40 (2.92e-6). The config of 57d8c65 has `response_mutate_rate = 0.0` (revise/neat-config-update-rules_57d8c65).
- 332 (added, from point (3) of the same verdict): "At 150 steps the weights-only rules of seeds 0 and 2 are faster than its rules on 32 and 40 of 40 problems and that of seed 1 is slower on all 40 (p <= 3.81e-6)." Same file, 150-step part: 32/40 (p 3.81e-6), 0/40 (p 1.82e-12), 40/40 (p 1.82e-12), two-sided Wilcoxon (q3_paired_arms.py:38-41). Added because the 30-step counts alone overstate the weights-only rules.
- 337 (draft 332, wrong): the verifier's correction, verbatim. /tmp/claude-0/s/053510900313/scratchpad/audit/method/e8b_hyperparameter_refine.py docstring ("second stage ... 180 more evaluations (local random search around the five best stage-1 settings ...). Total 240 evaluations"); /tmp/claude-0/s/053510900313/scratchpad/audit/method_verify/v7_run0.out (auditor's 240: 74% and 70%), v7b.out (240 random: 50% and 34%), v7c_60.out (60 + 180: 70% and 61%).

### Style fixes

- 315 (draft 312): the verifier's correction, verbatim (57d8c65 `LEARNING_RATE_FACTORS`, 10 values from 0.01 to 300, evolve_update_rules_57d8c65.py:62).
- 318 (draft 315): the verifier's correction, plus "to 3 digits" (0.6511 = 0.6511; 0.3257 against 0.3256). Source: core-8 verdict (revise/core-8-hygiene-6.txt).
- 319 (draft 316, verdict supported): "it scores" becomes "its held-out training area is", for the same reason as 318. Numbers unchanged (core-8 verdict).
- 325 (draft 322): "held-out" added, as the verifier asks.
- 328 (draft 325): rewritten from the verifier's correction. It says which gradients ("the gradients of tuned AdaBelief's own runs on the first 10 held-out problems") and which size ("the L1 norm of their update"). Source: /tmp/claude-0/s/053510900313/scratchpad/audit/core/q3_effective_schedule.py (docstring; lines 44-60: the reference optimizer is tuned AdaBelief, its new values advance the parameters, size = sum of absolute changes, mean of the per-problem ratios over `make_problems(40, random_seed=2_000_000)[:10]`) and q3_effective_schedule.out (1.56, 0.61, 0.63 at step 1; 14.62, 8.72, 3.04 at step 30). The verifier's own implementation gives the same numbers (/tmp/claude-0/s/053510900313/scratchpad/audit/core_verify/v1b_schedule.py section C, v1b_schedule_2.out). The runs are the longest of each seed: 10 generations for seed 0, 8 for seed 1, 5 for seed 2 (files dynamics_weights_only_g*_s* in /tmp/claude-0/s/053510900313/scratchpad/audit/core).
- 329-330 (draft 326, verdict supported; rewritten because 328 now names the 10-, 8- and 5-generation rules and the draft did not say which seed-0 rule was changed). I checked the intervention myself on the 57d8c65 code:
  - 329 "The 10-generation rule of seed 0 stores 0.6356 times its second moment for the next step, where the AdaBelief seed stores the second moment itself.": show_node_44.out (`python -I show_node_44.py`): `next_state_1` inputs `[('n44', 0.6356)]`; `n44` inputs `[('state_1', 0.999), ('n43', 0.001)]`; `n43` square of `0.6145*gradient - 1.0912*n42`. In the seed, `builder.output("next_state_1", [(second_moment, 1.0)])` (code_57d8c65/update_rule_graph.py:512-514).
  - 330 "With that weight set to 1 its update at step 30 is 0.98 times that of tuned AdaBelief instead of 14.6 times and its held-out training area at 30 steps is 0.6444 instead of 0.6079.": check_growth_slope.out (`python -I check_growth_slope.py`, 3.8 s): as it is 1.56 ... 14.62, slope 0.96; with the weight set to 1: 1.56, 1.47, 1.34, 1.21, 1.07, 1.01, 0.98, 0.98 at steps 1, 2, 3, 5, 10, 15, 20, 30, slope -0.13 (the verifier's -0.13). check_growth_intervention.out (`python -I check_growth_intervention.py`, 16.3 s): 10-generation rule 0.6079 -> 0.6444 (verifier pickle and auditor pickle); the 5-generation rule gives 0.6079 -> 0.6447.
- 348 (draft 343): "20" added, as the verifier asks. count_finalval_g3_tests.out (`python -I count_finalval_g3_tests.py` on /tmp/claude-0/s/053510900313/scratchpad/audit/method/finalval_g3/summary.json): 20 final-validation tests, smallest p 0.15625 (Lion, 150 steps).
- 349 (draft 344): the verifier's correction, written with the win counts: "the rule is faster than AdaBelief on 6 of 6 problems at 30 steps and slower than momentum on 6 of 6 at 150 steps". Same output: 20 training-area tests; AdaBelief at 30 steps, evolved better on 6/6, p 0.03125; momentum at 150 steps, evolved better on 0/6, p 0.03125 (with p = 2/2^6 all 6 differences are nonzero and of one sign); next smallest p 0.0625.
- 361 (draft 356): the verifier's correction, with the interval rounded to "-0.125 to -0.055". Three computations differ in the fourth digit: the verdict's [-0.1253, -0.0551], /tmp/claude-0/s/053510900313/scratchpad/audit/method_verify/v7_run0.out [-0.1247, -0.0552] and the finding's [-0.125, -0.055].
- 363 (draft 358): the verifier's correction, with the four numbers grouped by row (read_run0_summary.out: 0.5954 and 0.8945 at 30 steps, 0.2331 and 1.3016 at 150 steps).

### Optional suggestions of the verifier

- Applied, 269: "(`final_validation` by default, `training_area` or `validation_area`)". evolve_update_rules.py:422-423 (`SELECTION_OBJECTIVES`, `DEFAULT_SELECTION_OBJECTIVE = "final_validation"`), 2438.
- Applied in part, 270: "(the first candidate when none is valid there)". `select_on_problems` docstring (1288-1289: "When no candidate is valid on the evaluator's problems the first candidate is returned, ``no_candidate_valid`` is true") and the warning at 1311.
- Applied, 290: "other training problems and more baselines". The default training families are `teacher_student_streaming` and `least_squares` (372) and one held-out family is `noisy_regression_full_batch`, the `RegressionTask` benchmark (update_rule_problems.py:15-20). The current code has 20 tuned seed rules ("one of 20 tuned seed rules" in ci_small_run.stdout) and the `constants_only` and random-search controls; 57d8c65 had the 10 tuned seeds only.
- Applied in another form, 292 (caption): "of the training area (mean training loss / initial training loss; lower is faster) and of the validation ratio (final validation loss / initial validation loss)". evolve_update_rules_57d8c65.py:157-195: `_capped_log_ratio(float(np.mean(training_losses)), training_losses[0])`, `_capped_log_ratio(final_validation_loss, initial_validation_loss)`, clip to [-ln 1000, ln 1000] (66, 160), `(LOG_RATIO_CAP, LOG_RATIO_CAP)` for a non-finite loss or parameter (176-185). The names match the table header.

### Clarity edit of my own

- 314 (draft 311, verdict supported): "of the best genome (the valid genome with the lowest training area)". 57d8c65 `GenerationRecorder` (evolve_update_rules_57d8c65.py:268-301): `best = min(valid, key=selection_value(...))`; run 0 has `selection_objective` `training_area` (read_run0_summary.out). Numbers unchanged (-0.17756 and -0.031647).

## Not applied

- The second half of the optional L270 addition ("which counts as a failed selection"): `FAILED_SELECTION_REASON` (evolve_update_rules.py:449-452) speaks of the structure search only, and the sentence is about every method.
- The verifier's first alternative for L304 ("on 34 or more of 40 problems"): ties cannot be excluded from the stored counts.
- The verifier's wording "does not differ from the first four" for L306: replaced by the p-values.
- Not added: the 60 + 60 refinement of the verifier's control (78% of the gap, p 0.0269, v7c_60.out), an intermediate stage of the 60 + 180 search. The verdicts did not ask for it.

## Style checks

- `awk 'NR>=253 && NR<=365' README_final.md | grep -n ", and \|, or "` prints nothing now. Before my last two edits it found 270 and 285, where the comma did not close a list, and I rewrote both without it.
- No line in 253-365 holds two sentences (`grep -E "[a-z0-9)\`]\. [A-Z]"`, apart from "et al. (").
- No British spelling in 253-365 (`favour|colour|behaviour|optimis|normalis|analys`).

## Test

- Copy: /tmp/claude-0/s/053510900313/scratchpad/lead/claims/revise/copy, made with `mkdir -p COPY && tar --exclude=.git -cf - -C /home/user/wt-claims . | tar -xf - -C COPY`; no .git in it. README.md was replaced by README_final.md (`cmp` equal).
- From the copy at 01:06:35 UTC: `MLFLOW_DISABLE_AGENT_HINT=1 PYTHONDONTWRITEBYTECODE=1 nice -n 10 /home/user/.venvs/ltl/bin/python -m pytest -q -p no:cacheprovider tests/test_readme.py` gave "5 passed in 0.03s" (real 1.58 s; load average 1.25, 1.79, 2.09; under load from other agents' jobs).
- Also from the copy, at 01:06:41 UTC: the same command with `tests/test_summarize_update_rule_runs.py -k test_the_readme_table_and_the_committed_extract_exist_together_and_agree` gave "1 passed, 93 deselected in 0.98s" (real 2.90 s; load average 1.46).

## What I did not do

- No lint, no full test suite and no run of the README command.
- No rerun of a 57d8c65 experiment. The only computations were scoring 4 stored genomes on the 40 held-out problems of run 0 at 30 steps (16.3 s) and the update-norm schedule of one stored genome on 10 problems (3.8 s), under `nice -n 10` with one torch thread.
- No web request, no memory access and no git command that changes anything (only `git show`).
- Writes only in /tmp/claude-0/s/053510900313/scratchpad/lead/claims/ (README_final.md, final_report.md, revise/).
- `python -I` ignores PYTHONDONTWRITEBYTECODE, so the first run of check_growth_intervention.py wrote revise/code_57d8c65/__pycache__ (in my scratch directory). I removed it. The test runs in the copy did not use -I and wrote no cache.
- No text that tries to steer an AI agent was found in the files I read.
