# Source report: README-CLAIMS (section "Update-Rule Search")

Draft: /tmp/claude-0/s/053510900313/scratchpad/lead/claims/README_draft.md (sha256 1388bd2e7577b20754fa580d88654cfb8b5157c5e867670e350e887872408c01).
Base: /home/user/wt-claims/README.md at 2066118 (read-only; not changed).
Draft lines 253-360 replace README lines 253-287 ("### What it is" up to the line before "### Graph VAE on update-rule graphs").
Lines 1-252 and everything from "### Graph VAE on update-rule graphs" on are byte-identical (`diff <(sed -n '1,252p' README.md) <(sed -n '1,252p' README_draft.md)` and the same from the VAE heading to the end: no output).
"Why it exists" (lines 247-251) is unchanged; see section 4.
No heading was changed or added (the new list is introduced by the plain line "What these results do not show:"), so Contents and every anchor stay valid.
The draft contains no results-table markers (`grep -c "update-rule results table" README_draft.md` gives 0).
`L<n>` below is line n of the draft.

Audit files: /tmp/claude-0/s/053510900313/scratchpad/lead/audit_results/audit_<area>.json (findings) and verify_<area>.json (verdicts).
Extracts of the 11 findings and their verdicts: /tmp/claude-0/s/053510900313/scratchpad/lead/claims/work/findings.txt and /tmp/claude-0/s/053510900313/scratchpad/lead/claims/work/verdicts.txt.
Every quotation below was located with C12; the result of C12 names the file, the finding id and the key of each one.
The audits ran on the code of 57d8c65: the README and code lines they cite match `git show 57d8c65:README.md` (line 222 "step for step", line 237 the run-0 row, lines 244 and 246 the bullets) and `git show 57d8c65:evolve_update_rules.py` (LOG_RATIO_CAP at 66, `_capped_log_ratio` at 157-160, the wilcoxon call at 392, `--selection-objective` at 413).
Where a verifier corrected a number, the corrected number is used.

## 1. Commands I ran (code under `nice -n 10`; timings under the load of two VAE jobs)

C1. README command against the merged parser, the pattern of `tests/test_update_rule_protocol.py::_resolved` (line 866), in a copy of the worktree (/tmp/claude-0/s/053510900313/scratchpad/lead/claims/work/copy):
```
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 nice -n 10 /home/user/.venvs/ltl/bin/python -c "import shlex; from evolve_update_rules import build_argument_parser, resolve_arguments; parser = build_argument_parser(); args = resolve_arguments(parser, parser.parse_args(shlex.split('python evolve_update_rules.py --task-seed 0 --search-seed 0 --workers 2')[2:])); ..."
```
Output: task_seed = 0, search_seed = 0, workers = 2, population_size = 60, generations = 40, rules_per_search = 2400, steps = 30, long_horizon_steps = 150, training_families = ['teacher_student_streaming', 'least_squares'], held_out_families = ['mixture_classification_streaming', 'noisy_regression_full_batch'], meta_training_problems = 8, selection_problems = 16, held_out_problems = 40, retuning_problems = 8, selection_objective = final_validation, search_modes = ['structure_and_constants', 'constants_only'], selection_candidates = 10, output_dir = artifacts/update_rules/task_seed_0_search_seed_0.

C2. Old README command and a removed option, same parser: `--generations 40 --random-seed 0 --output-dir artifacts/update_rules/area_seed0` resolves to task_seed 0, search_seed 0, selection_objective final_validation, output_dir artifacts/update_rules/area_seed0 (still accepted; its directory name refers to the old training_area default). `--hyperparameter-trials 5`: `error: unrecognized arguments: --hyperparameter-trials 5`, SystemExit 2.

C3. Small run of .github/workflows/ci.yml with the output directory in scratch, in the copy:
```
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 nice -n 10 /home/user/.venvs/ltl/bin/python evolve_update_rules.py --generations 2 --steps 5 --long-horizon-steps 8 --meta-training-problems 2 --selection-problems 2 --held-out-problems 3 --retuning-problems 2 --random-seed 0 --output-dir /tmp/claude-0/s/053510900313/scratchpad/lead/claims/work/ci_small_run
```
Exit 0, 14.94 s wall under load (the script prints "total 13s"). Files: per_problem_log_ratios.json.gz, protocol.json, rules.pkl, selection.json, summary.json. Log (stderr): "tuned 10 seed rules (105 rules run)", "random search: 120 rules run", "structure_and_constants: 120 rules run in 3 generations", "constants_only: 120 rules run in 5 generations". Printout (stdout, 264 lines): the rules of evolved and constants_only, "best tuned seed rule on the selection problems: nesterov (one of 20 tuned seed rules)", median tables by family, the tests with Hodges-Lehmann estimates, one-sided p and Holm, and "Primary analysis (fixed in protocol.json): evolved, held_out_5_steps, families teacher_student_streaming, least_squares, final_validation_log_ratio, one-sided level 0.05". protocol.json["primary_analysis"]["level"] = 0.05; its "estimate" entry reads "Hodges-Lehmann estimate of the difference with the two-sided interval that inverts the two-sided signed-rank test, the one-sided upper bound ...".

C4. `torch.optim` classes in the installed torch 2.15.0+cpu: ASGD, Adadelta, Adafactor, Adagrad, Adam, AdamW, Adamax, LBFGS, Muon, NAdam, Optimizer, RAdam, RMSprop, Rprop, SGD, SparseAdam (no sign-SGD, AdaBelief or Lion).

C5. Sign test, scipy 1.17.1 `binomtest(n, n, 0.5)` two-sided: n = 3: 0.25; n = 4: 0.125; n = 5: 0.0625; n = 6: 0.03125; n = 7: 0.015625. `binomtest(2, 3, 0.5)` two-sided: 1.0.

C6. Exact two-sided signed-rank p for 6 differences over all 64 sign patterns (`scipy.stats.wilcoxon(..., method='exact')`): all 6 with one sign 0.03125; one with the other sign at best 0.0625; two at best 0.15625. Cap arithmetic: log(1000) = 6.9078; moving one of 40 log ratios from -0.38 to the cap changes the mean by 0.1822 (one of 8: 0.9110). ln(0.651/0.595) = 0.0899. ln(0.6511/0.6143) / ln(0.6511/0.5954) = 0.651. 0.7160 / 0.6975 = 1.0265. sqrt(1e-8 / (1 - 0.999)) = 0.00316. (pi/10)^2 = 0.0987. 60 x 40 = 2400; 5 x 60 = 300.

C7. The lead's rerun of run 0 at 57d8c65, /tmp/claude-0/s/053510900313/scratchpad/baseline_run0/summary.json (36,468 bytes; arguments: generations 40, meta_train_tasks 8, held_out_tasks 40, random_seed 0, selection_objective training_area), read with `python -I`:
```
held_out_30_steps  evolved: training area 0.5954, final validation 0.8945
  sgd       area 0.6890 valid 0.6975 | area: better on 32/40 p 2.04e-06 | validation: better on 2/40 p 9.75e-10
  sign_sgd  area 0.7017 valid 0.7171 | area: 37/40 p 6e-11      | validation: 6/40 p 3.14e-07
  momentum  area 1.0590 valid 1.0961 | area: 38/40 p 1.82e-11   | validation: 3/40 p 1.86e-06, mean diff -0.2033
  nesterov  area 0.6839 valid 0.6969 | area: 30/40 p 1.22e-05   | validation: 2/40 p 1e-10
  adagrad   area 0.6681 valid 0.7019 | area: 28/40 p 0.000108   | validation: 2/40 p 7.82e-11
  rmsprop   area 0.6679 valid 0.7030 | area: 28/40 p 0.000108   | validation: 3/40 p 1.27e-10
  adam      area 0.6572 valid 0.7405 | area: 32/40 p 1.43e-05   | validation: 2/40 p 1e-10
  adamw     area 0.6574 valid 0.7401 | area: 32/40 p 1.43e-05   | validation: 2/40 p 1e-10
  adabelief area 0.6511 valid 0.7531 | area: 32/40 p 1.95e-05, mean diff -0.0895 | validation: 2/40 p 3.77e-10
  lion      area 0.6865 valid 0.7202 | area: 36/40 p 1.94e-09   | validation: 5/40 p 1.58e-08
held_out_150_steps evolved: training area 0.2331, final validation 1.3016
  every seed: area better on 40/40, p 1.82e-12
  adam valid 1.3243 (validation p 0.879), adamw 1.3057 (0.973), adabelief 1.3631 (0.295), momentum 2.5094 (0.314), lion 1.0748 (0.000379), sgd 0.7202
```
A second command on the same file: Spearman(area, validation) over the 10 tuned seeds at 30 steps -0.20; 40 tests, 36 with p < 0.05, 36 after Holm, 36 after Bonferroni; largest significant p 0.000379; largest training-area p 0.000108; largest 30-step validation p 1.86e-06.

C8. README tests on a copy of the worktree with the final draft as README.md (/tmp/claude-0/s/053510900313/scratchpad/lead/claims/work/copy_with_draft; `cmp` confirmed the copy):
```
MLFLOW_DISABLE_AGENT_HINT=1 PYTHONDONTWRITEBYTECODE=1 nice -n 10 /home/user/.venvs/ltl/bin/python -m pytest -p no:cacheprovider -rA tests/test_readme.py "tests/test_summarize_update_rule_runs.py::test_the_readme_table_and_the_committed_extract_exist_together_and_agree"
```
6 passed in 1.07 s: test_heading_anchors_follow_the_rules_of_github, test_every_link_to_a_section_of_the_readme_finds_its_heading, test_every_other_link_is_a_web_address_or_a_file_of_the_repository, test_no_link_holds_two_addresses, test_every_cited_reference_number_is_in_the_reference_list and the table test; 2.95 s wall, load average 4.25 3.83 3.14.

C9. `git -C /home/user/wt-claims ls-files | grep -c summary.json` 0; `... | grep -c '^artifacts/'` 0; .gitignore line 11 `artifacts/` (line 8 at 57d8c65).

C10. `git show 57d8c65:tests/test_update_rule_graph.py`: `test_seed_rule_matches_the_torch_optimizer` runs 12 steps and then compares `zip(expected, actual)` with `torch.allclose` on the final values only; `git ls-tree --name-only 57d8c65 tests/` has no test_update_rule_seeds.py. `git show 57d8c65:update_rule_graph.py` lines 506-519 and 536-537: no epsilon on the second-moment node, `inverse_root = builder.node([(root, 1.0)], activation="reciprocal", bias=epsilon)`, `_adabelief` calls `_adam_direction(builder, 0.9, 0.999, 1e-8, centered=True)`. `git show 57d8c65:evolve_update_rules.py` lines 432-433: `make_problems(args.meta_train_tasks, random_seed=1_000 + args.random_seed)` and `make_problems(args.held_out_tasks, random_seed=2_000_000 + args.random_seed)`; `make_problems` (line 123) draws the problems one after the other from one seed, so make_problems(12, 2_000_000) and make_problems(20, 2_000_000) are the first 12 and 20 held-out problems of run 0.

C11. data.py lines 14-28 in the worktree: `noise_std = (max_val - min_val) / 10` with the bounds -pi/2 and pi/2. `git diff --stat 57d8c65 HEAD -- data.py tasks.py models.py` changes tasks.py by one line only.

C12. Quote check: `/home/user/.venvs/ltl/bin/python -I /tmp/claude-0/s/053510900313/scratchpad/lead/claims/work/scripts/find_quotes.py /tmp/claude-0/s/053510900313/scratchpad/lead/audit_results /tmp/claude-0/s/053510900313/scratchpad/lead/claims/work/scripts/quotes.txt` walks every string of every audit JSON file and prints file, finding id and key for each of 85 phrases. Every phrase quoted in sections 2-4 was found; the only phrase not found, `build_paper_adabelief`, is in the auditor's script (C13), not in an audit file.

C13. Audit scripts and outputs that the verdicts name, read with grep and sed, not run:
- /tmp/claude-0/s/053510900313/scratchpad/audit/core/q1_adabelief_pipeline.py lines 32-52: `build_paper_adabelief(epsilon_inside, epsilon_outside=1e-8, ...)`, variants `build_paper_adabelief(1e-8)` and `build_paper_adabelief(1e-16, 1e-16)`.
- /tmp/claude-0/s/053510900313/scratchpad/audit/core_verify/v8_adabelief.py lines 140-142: "seed graph rebuilt (no eps in s_t, 1e-8 on root)": (0.0, 1e-8); "Algorithm 2: eps 1e-8 in s_t and on root": (1e-8, 1e-8); "reference default: eps 1e-16 in s_t and on root": (1e-16, 1e-16).
- /tmp/claude-0/s/053510900313/scratchpad/audit/tasks_verify/v12_topk.py lines 28-29 (`meta = fam.FAMILIES[family](8, 1000, ...)`, `held = fam.FAMILIES[family](12, 2_000_000, ...)`) and its output v12_regression_fixed.out: "regression_fixed: 78 valid seed x factor variants"; "all: Spearman(area, final validation) on meta-training 0.81"; "best 10 by training area: Spearman(area, final validation) -0.72".
- /tmp/claude-0/s/053510900313/scratchpad/audit/tasks_verify/v3_curves.py line 1: "Reviewer's own long SGD / Adam runs on the first 20 held-out problems of README run 0 (make_problems(20, 2000000))".

C14. Style checks on the draft section: `grep -n ", and \|, or "` finds only the caption L290 ("lower is faster, and of", base wording that joins two clauses); `grep -nP "[.;:!?]\s+[A-Z][a-z]"`, `grep -nP "\.\s+[\x60(0-9]"` and `grep -nP "\.\s+[a-z]"` find no second sentence on a line (the only hits are "et al. (2017" and "et al. (2020").

## 2. "What it is": every changed or added sentence

Lines 254-256 are unchanged (checked against the docstring of update_rule_graph.py; STATE_SLOT_COUNT = 3).

L257 (changed, first half of the old seeds sentence). "Ten seed rules (...) are built in the same format."
Source: update_rule_graph.py SEED_RULES (lines 1062-1073) lists the ten.

L258 (changed). "`tests/test_update_rule_graph.py` compares seven of them (SGD, momentum, Nesterov, Adagrad, RMSProp, Adam and AdamW) with `torch.optim` after each of 12 steps; `torch.optim` has no sign-SGD, AdaBelief or Lion."
Source: tests/test_update_rule_graph.py: `TORCH_REFERENCES` (line 73) holds sgd, momentum, nesterov, adagrad, rmsprop, adam, adamw; `_assert_close_after_every_step` (lines 86-90) asserts `torch.allclose(expected_value, actual_value, rtol=1e-4, atol=1e-6), f"after step {step_index}"`; `test_seed_rule_matches_the_torch_optimizer` (lines 94-98) uses `step_count=12`. C4 for the optimizers torch.optim lacks.
Note: the brief's premise from core-5 ("final parameters after 12 steps") describes 57d8c65 (C10), not the merged test, which compares after every step. core-5 verdict (verify_core.json, checked_how): "Read: test lines 88-95 (12 steps, final parameters only)".

L259 (added). "`tests/test_update_rule_seeds.py` compares all ten with a reference after each of 60 steps in double precision: `torch.optim` for those seven and the update equations, written out in the test, for sign-SGD, AdaBelief and Lion."
Source: tests/test_update_rule_seeds.py docstring: "Every seed rule against its reference, compared at every step. The references are torch.optim for the seven rules it implements and the update equations, written out below, for sign-SGD, AdaBelief and Lion. Runs use double precision"; `assert_runs_agree` (line 161) loops over the steps (line 164); `test_every_seed_at_its_defaults_takes_the_steps_of_its_reference` (line 193) uses `step_count=60` (lines 198-199); initial values in `torch.float64` (lines 52-53); RELATIVE_TOLERANCE 1e-9, ABSOLUTE_TOLERANCE 1e-12 (lines 40-41).

L260 (added). The AdaBelief seed follows Algorithm 2 of Zhuang et al. (2020, arXiv:2010.07468): epsilon is added to the second moment at every step and to the root of the bias-corrected second moment.
Source: update_rule_graph.py `_adam_direction` (line 987): with centered=True `second_moment = builder.node([("state_1", beta2), (deviation_squared, 1.0 - beta2)], bias=epsilon)` (line 991) and `inverse_root = builder.node([(root, 1.0)], activation="reciprocal", bias=epsilon)` (line 1000); `_adabelief` (line 1023) docstring: "Algorithm 2 of Zhuang, Tang, Ding, Tatikonda, Dvornek, Papademetris and Duncan (2020), "AdaBelief Optimizer: Adapting Stepsizes by the Belief in Observed Gradients", Advances in Neural Information Processing Systems 33 (NeurIPS 2020), 18795-18806, arXiv:2010.07468". core-8 verdict (verify_core.json, checked_how): "the paper's Algorithm 2 (arXiv 2010.07468, read through ar5iv) is s_t = beta2*s_{t-1} + (1-beta2)*(g_t - m_t)^2 + epsilon". The paper is not in the README's reference list, so it is cited inline in the form the section already uses for Bello et al. and Chen et al. I made no web request.

L261 (added). Default epsilon 1e-16, the default of `adabelief_pytorch` 0.2.0; with beta2 = 0.999 an epsilon of 1e-8 would keep the root at or above sqrt(1e-8 / 0.001) = 3.16e-3.
Source: `_adabelief(..., epsilon: float = 1e-16)` (line 1024) and its docstring ("keeps the root of the bias-corrected second moment at or above sqrt(epsilon / (1 - beta2)) ... with beta2 = 0.999, 1e-8 would keep that root above 3.2e-3"); core-8 verdict (checked_how): "adabelief_pytorch 0.2.0 has eps=1e-16 and adds it in place to exp_avg_var" and "sqrt(1e-8 / (1 - 0.999)) = 3.16e-3"; C6; tests/test_update_rule_seeds.py line 37: `"adabelief": (0.001, {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-16})`.

L262 (added). At 57d8c65 the AdaBelief seed added epsilon (1e-8) only to the root.
Source: C10. core-8 finding (audit_core.json, evidence): "no epsilon added to the accumulator; epsilon 1e-8 is added only to the root (line 518)"; verdict "confirmed" (checked_how): "update_rule_graph.py:506-519 read (centered second moment, no epsilon in the accumulator, epsilon 1e-8 as the bias of the reciprocal node)".

L263 (added). The tests of 57d8c65 compared seven seeds with torch.optim only after the last of 12 steps and had no reference for sign-SGD, AdaBelief or Lion.
Source: C10. core-5 finding (audit_core.json, evidence): "the torch comparison at test lines 92-95 runs 12 steps and compares only the final parameters"; proposed change: references "for sign_sgd, Lion and AdaBelief"; verdict "confirmed".

L265 (added; replaces the old process sentence). Four disjoint problem sets from `--task-seed`; the learning rate of every seed is tuned on the meta-training problems.
Source: `python evolve_update_rules.py --help` (the module docstring), step 1: "Draws four disjoint sets of problems from ``--task-seed``: meta-training problems ..., selection problems ..., held-out problems ... and, for each held-out family, ``--retuning-problems`` problems on which update scales are retuned"; step 2: "Tunes the learning rate of every seed rule on the meta-training problems over ``LEARNING_RATE_FACTORS``".

L266 (added). Three searches with a budget of `--rules-per-search` rules (default 60 x 40 = 2400): random search over the learning rate and the other hyperparameters of every seed, `constants_only` and `structure_and_constants`.
Source: docstring step 3: "Searches in three ways on the meta-training problems. Each search may run ``--rules-per-search`` rules (default: population size times ``--generations``)"; "random draws of its learning rate ... and of its own hyperparameters (``update_rule_graph.SEED_HYPERPARAMETER_RANGES``)"; "``constants_only`` evolution NEAT from the tuned seed rules with every structural mutation switched off"; "``structure_and_constants`` evolution NEAT as configured: a child may also get one structural change". C1 (60, 40, 2400); C3 (120 rules in each of the three searches).

L267 (added). "The first two are controls: a gain that they also reach comes from tuning constants, not from a new structure."
Source: docstring step 3: "The first two are controls for the claim "evolution found a new rule": a gain that they also reach comes from tuning constants, not from a new structure."

L268 (changed). Pareto fronts of final validation loss, a loss area (validation under `validation_area`, training otherwise) and rule complexity.
Source: docstring step 3: "Fitness is the Pareto front index (``pareto.nondominated_sort``) over three objectives to minimize: final validation loss, a loss area (validation loss when ``--selection-objective`` is ``validation_area``, training loss otherwise) and rule complexity. Ties within a front are broken by ``--selection-objective``."

L269 (changed). `--selection-objective` (final_validation the default) sets what the learning-rate tuning, the random search, the tie-break, the selection and the retuning of update scales minimize; the primary analysis tests the same score.
Source: C1 (default final_validation); every step calls `selection_value(..., selection_objective, ...)`: `tune_seeds` (def line 839, call 889), `random_search_over_seed_hyperparameters` (def 977, call 1035), `assign_pareto_fitness` (def 535, tie-break 567), `select_on_problems` (def 1279, call 1295), `retune_update_scales` (def 1871, called at 2923-2924 with `args.selection_objective`); the primary analysis records `"score_field": SCORE_FIELD_BY_SELECTION_OBJECTIVE[selection_objective]` (line 1707); docstring: "in the score field of ``--selection-objective``". statistics-r2-6 (fix report /tmp/claude-0/s/053510900313/scratchpad/lead/rework/results/08_v2_38459176c58f5b0bfcac4a82b76b5ef34c392665489966eb14ad30d8a.txt, section 6): the base README already named final_validation as the default; the sentence keeps that.

L270 (added). Every method hands up to `--selection-candidates` rules to selection, which keeps for each method the valid rule with the lowest selection value on the selection problems.
Source: docstring step 4: "The grid of a seed rule, the random search of a seed rule and each evolution hand over up to ``--selection-candidates`` of their rules"; "Of the candidates, the one with the lowest selection value on the selection problems among those valid there is the method's rule; when none is valid there, the first candidate is, and the record says so." (The fallback is left to `--help`.)

L271 (added). Scoring at `--steps` and `--long-horizon-steps` (30 and 150), in the training and held-out families; on a held-out family also after the update scale is retuned.
Source: docstring step 5: "Scores every selected rule on the held-out problems at ``--steps`` and at ``--long-horizon-steps`` ... On a held-out family the rules are compared twice: as they are and after an update scale is retuned for each rule on that family's retuning problems (``retune_update_scales``)". C1.

L272 (added). Default families; noisy_regression_full_batch is the benchmark of the results below; update_rule_problems.py describes all five families.
Source: C1; update_rule_problems.py docstring: "``noisy_regression_full_batch`` ``tasks.RegressionTask`` with ``models.ManyLossMinimaModel``; every step uses all training samples (50 to 700 of them). This is the benchmark of the first update-rule results in the README." and its five family entries.

L273 (added). Exact Wilcoxon signed-rank test per family, Hodges-Lehmann estimate, its two-sided interval, a one-sided upper bound and the share of problems on which the candidate is lower.
Source: docstring: "A test is the exact Wilcoxon signed-rank test with Pratt's treatment of zero differences; its estimate is the Hodges-Lehmann estimate with the two-sided interval that inverts the two-sided test and the one-sided upper bound that inverts the one-sided test. The share of problems on which the candidate is lower is given with them". Fix report section 6: use the label "two-sided interval".

L274 (added). Primary analysis fixed in protocol.json; evolved against the best tuned seed (chosen on the selection problems) and against constants_only, one-sided at 0.05 in every training family, Holm over the two claims.
Source: docstring: "Primary analysis, fixed in ``protocol.json`` before anything is scored: the rule of the structure search (``evolved``) is compared at ``--steps`` on the held-out problems of the training families, in the score field of ``--selection-objective``, with (a) the best tuned seed rule and (b) the ``constants_only`` rule. Each of the two is an intersection-union claim over the training families at one-sided level ``PRIMARY_LEVEL``"; "The best tuned seed rule of the primary analysis is resolved here" (in selection, step 4). C3 (level 0.05).

L275-L276 (added). One run gives one evolved rule; the summary script combines runs with a sign test over task seeds; at level 0.05 a claim can hold only with 6 task seeds or more.
Source: docstring: "One run gives one evolved rule; a claim about the method needs runs with several task seeds (``scripts/summarize_update_rule_runs.py``)". scripts/summarize_update_rule_runs.py docstring: "With N task seeds the sign test cannot go below 2^-N and the adjusted p-value of a claim not below 2^(1-N), so at level 0.05 a claim can hold only with 6 task seeds or more."

L277 and L280 (changed command). `python evolve_update_rules.py --task-seed 0 --search-seed 0 --workers 2`.
Source: C1, the pattern of `tests/test_update_rule_protocol.py::test_the_small_run_of_the_ci_workflow_passes_only_arguments_that_the_script_accepts` (line 903). It replaces `--generations 40 --random-seed 0 --output-dir artifacts/update_rules/area_seed0` (C2: still accepted, but the directory name names the old objective). I did not take the docstring's example `--task-seed 10 --search-seed 10`: task seeds 10-12 are the confirmatory seeds of D12, whose first held-out problems the tiny runs have seen (fix report section 5, open question d, protocol-review2-5), and the README should not take a side on that open question.

L283 (added). Output directory and what a run prints.
Source: C1 (output_dir); C3 (the printout).

L284 (changed; replaces the old pointer). `--help` prints the module docstring, which describes every step and every key of the five files.
Source: `build_argument_parser`, line 2363: `argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)`; RUN_FILE_NAMES (line 459) from the names at lines 454-458; the docstring's section on the files written to ``--output-dir``. As the task asked, the README lists no keys; the fix report's new and renamed keys are covered by this pointer.

Removed from "What it is": the old seeds sentence ("checks seven of them against `torch.optim` step for step"), the old process sentence ("tunes each seed's learning rate on the meta-training tasks ... (paired Wilcoxon signed-rank test):"), the old command, the old `--selection-objective` sentence (replaced by L269) and the 8f18dad sentence (replaced by L265-L276).

## 3. "Results on the first benchmark (commit 57d8c65)"

Unchanged: the heading, L287 (the description of 57d8c65), L288 and the table (L292-L299).

L290 (changed: the clip is added to the caption). "... with each ratio clipped to [1/1000, 1000] and a diverged run counted as 1000:"
Source: `git show 57d8c65:evolve_update_rules.py` (saved as /tmp/claude-0/s/053510900313/scratchpad/lead/claims/work/evolve_update_rules_57d8c65.py): `LOG_RATIO_CAP = math.log(1.0e3)` (line 66); `_capped_log_ratio` returns `max(-LOG_RATIO_CAP, min(LOG_RATIO_CAP, math.log(value / reference)))` (lines 157-160); `run_rule_on_problem` returns `LOG_RATIO_CAP, LOG_RATIO_CAP` when the loss or the parameters are not finite (lines 177, 185). tasks-5 finding (audit_tasks.json, evidence): "_capped_log_ratio clips at both ends (157-160)".

L301 (changed). Run 0: faster than every tuned seed; faster than AdaBelief on 32 of 40 at 30 steps and 40 of 40 at 150 steps; two-sided p <= 1.1e-4 against each of the ten.
Source: C7. method-4 verdict (verify_method.json, checked_how): "all ten 150-step area p-values equal 1.82e-12 = 2/2^40; the largest 30-step area p over seeds in run 0 is 1.1e-4".
Removed: "30 of 40", "39 of 40", "two-sided p <= 0.0011", "against every other seed p <= 0.039" and "faster than AdaBelief on 16 of 40, p = 0.044", numbers of runs 1 and 2 that no file or command here can check. method-4 verdict (correction): "(5) p <= 0.039 is not from run 0, so it must come from run 2 and cannot be checked without that summary"; method-7 verdict (correction): "Runs 1 and 2 evolved columns were regenerated by nobody."

L302 (changed). Run 2 shows the same order at both horizons; run 1 is slower than tuned AdaBelief at both (0.715 against 0.695, 0.602 against 0.356).
Source: the table. method-1 verdict (correction): "run 1, which had no 30-step win (README evolved 0.715 against 0.695 for grid-tuned AdaBelief)".

L303 (added). The evolutions of runs 1 and 2 were not rerun and their summary files are not in the repository, so for their evolved rules this section gives only the table.
Source: method-7 verdict (correction): "Runs 1 and 2 evolved columns were regenerated by nobody"; method-7 finding (audit_method.json): artifacts/ is ignored (".gitignore:8"); C9.

L304-L305 (changed). Higher validation loss; in run 0 at 30 steps lower than SGD on 2 of 40 and than each other tuned seed on at most 6 of 40, two-sided p <= 1.9e-6 in each of the ten tests.
Source: C7 (2/40 against SGD, at most 6/40 against sign_sgd; largest p 1.86e-06, momentum). method-4 verdict (correction): "all 16 significant ones go against the evolved rule".
Removed: "38 of 40" (the same fact as 2 lower, but the summary stores "evolved_better_on_problems") and "35 of 40" (run 2, not checkable).

L306 (changed). At 150 steps the geometric-mean validation ratio is above 1 (1.302, 1.117), as are those of tuned Adam, AdamW and AdaBelief in run 0 (1.324, 1.306, 1.363); p >= 0.29 against them.
Source: the table; C7 (adam 1.3243, p 0.879; adamw 1.3057, p 0.973; adabelief 1.3631, p 0.295). method-2 verdict (checked_how): "ratio 0.7531 at 30 steps and 1.3631 at 150".

L307-L308 (changed; the old line held three sentences). The search optimizes the training-loss area; on this benchmark a faster fall of the training loss goes with a higher validation loss.
Source: C7 (the run used selection_objective training_area); method-2 verdict (checked_how): "Spearman(area, validation) over the 10 tuned seeds at 30 steps: -0.20, -0.61, -0.25 (runs 0-2)".
Removed: "that is fitting noise faster", which method-2 qualifies (correction): "(4) 'memorising label noise' is measured at 150 steps; at the 30-step horizon used for selection the training loss is below the noise variance on 2/40 problems, although validation already peaks at step 9."

L309 (added). Spearman -0.20, -0.61 and -0.25 in runs 0, 1 and 2.
Source: method-2 verdict (quoted above); run 0 recomputed: C7 gives -0.20.

L310 (added). Tuned AdaBelief: lowest validation at step 9 (median); training loss below the label-noise variance (pi/10)^2 = 0.0987 on 30 of 40 at 150 steps (2 of 40 at 30).
Source: method-2 verdict (checked_how): "validation best at step 9 (median), ratio 0.7531 at 30 steps and 1.3631 at 150, training loss below 0.0987 on 30/40 at 150 steps"; correction (4) above; method-2 finding (evidence): "Targets carry noise of variance (pi/10)^2 = 0.0987 (data.py:18, :26)"; C6; C11.

L311 (added). Run 0: the meta-training validation log ratio of the best genome goes from -0.178 (generation 0) to -0.032 (generation 39), close to 0, the validity bound.
Source: method-2 verdict (checked_how): "-0.1776 (generation 0), -0.0537 (12), -0.0316 (39)"; correction: "Run 0 drifts towards it (-0.178 to -0.032)"; 57d8c65 `score_rule`: `RuleScore(mean_final < 0.0, ...)` (a rule is valid when it lowers validation loss on average).

L312 (changed: "three runs" moved to the new list). "Limits: seeds are tuned over one learning-rate factor at 30 steps and are not retuned for 150 steps."
Source: base README; method-1 verdict (checked_how): "evolve_update_rules.py:62 (10 factors) and :242-265 tune one multiplier per seed".

L313 (added). The best tuned seed of each cell is the lowest on the held-out problems themselves.
Source: method-4 finding (audit_method.json, evidence): "The 'best tuned seed' columns of the README table are picked on the held-out problems themselves"; it adds that this is "conservative for the evolved rule"; verdict (checked_how): "the named best validation seeds of the README are the held-out minima in 5 of 6 cells" (the sixth, run 0, is labelled Nesterov in the merged README already).

L314-L316 (added). The table's AdaBelief adds epsilon only to the root; with 1e-16 in both places it scores the same (0.6511; 0.3257 against 0.3256); with 1e-8 in both places 0.6605 and 0.3797, which would make Adam (0.6572 and 0.3425) the best tuned seed.
Source: core-8 verdict (checked_how): "Pipeline, each variant tuned on the same ten factors (all choose 30), held-out area at 30 and 150 steps: seed 0.6511 and 0.3256; Algorithm 2 form 0.6605 and 0.3797; epsilon 1e-16 form 0.6511 and 0.3257; Adam seed 0.6572 and 0.3425. ... Adam also beats the Algorithm 2 form on the meta-training problems (log ratio -0.2759 against -0.2679), so the best tuned seed would be Adam." "Both places" follows from C13: the verifier's "Algorithm 2: eps 1e-8 in s_t and on root": (1e-8, 1e-8), and the auditor's `build_paper_adabelief(1e-8)` with `epsilon_outside=1e-8`.

L317 (changed). No multiplicity correction; in run 0, 36 of the 40 tests have p < 0.05 and all 36 stay below 0.05 after Holm over the 40.
Source: method-4 verdict (checked_how): "40 tests, 36 with p < 0.05, the same 36 survive Holm and Bonferroni"; C7.

L319 (added). "What these results do not show:"

### Item 1, the weights-only control (core-1): L321-L328 (added)
Source: core-1 finding (audit_core.json, evidence): "a config copy in which every operator except weight mutation is off (8 rates set to 0 ...). Held-out training area at 30 steps after 5 generations (300 rule evaluations), evolution seeds 0, 1, 2: 0.6079, 0.6226, 0.6326"; "Every control rule is AdaBelief with other coefficients"; "(3) Mechanism (...; the longest control run of each seed)". core-1 verdict (verify_core.json, checked_how): "faster than tuned AdaBelief on 30, 39, 40 of 40 problems (p = 8.9e-6, 2e-10, 1.8e-12)"; "every returned control rule has AdaBelief's structure"; "Control faster than it on 33, 34, 29 of 40 (p <= 2.9e-6)" with the repository config at 0.6419, 0.6405, 0.6553; the update size "goes from 1.56, 0.61, 0.63 at step 1 to 14.6, 8.7, 3.0 at step 30"; setting next_state_1 back "removes the growth (slope -0.13) and moves its held-out area from 0.6079 to 0.6444"; "5 x 60 = 300 against 40 x 60 = 2,400 evaluations"; "Not run: any 40-generation run". Correction: "(evolution seed 0: 0.069 of the README's 0.090, 76%)"; "50% and 32%"; "the mean over the three is 0.047, 53%".

### Item 2, the tuning budget and the random-search controls (method-1): L329-L335 (added)
Source: method-1 finding (audit_method.json, evidence): "give each seed 10 evaluations over one multiplier"; "evolve() (:318-364) spends 60 x 40 = 2400 evaluations"; "Control A: standard AdaBelief, graph unchanged, (lr, beta1, beta2) chosen by a 60-trial random search ... run 0: 0.6143"; "Run 0 with 240 evaluations (epsilon added, 10% of the evolution budget): 0.6095 at 30 steps and 0.2578 at 150 steps, which closes 74% and 70% of the gap". method-1 verdict (verify_method.json, checked_how): "Their 240-evaluation setting: 0.6095 / 0.2578, 74% / 70% of the gap; evolved minus control -0.0233 [-0.0479, +0.0002], p = 0.032 at 30 steps and -0.1009 [-0.1369, -0.0674], p = 7.3e-8 at 150"; "60 random trials: run 0 0.6385 (36/40 faster than grid-tuned, p = 1.6e-7, 22% of the gap), run 1 0.6756 (39/40), run 2 0.5867 (40/40). Run 0, four disjoint 60-trial blocks with epsilon: 31%, 48%, 10%, 50% of the gap; 240 random trials: 0.6225 (50%) at 30 steps and 0.2909 (34%) at 150; 60 random + 180 local-refinement trials: 0.6117 (70%) and 0.2651 (61%). Against every one of these controls the run-0 evolved rule stays faster (30 steps: 28-31/40, p <= 0.027; 150 steps: 35-39/40, p <= 1.2e-7)"; Control A scored by the verifier: "run 1 0.6681 (40/40, ...), run 2 0.5816 (40/40, ...)". Correction (1): "Plain random search recovers 10-50% of the run-0 gap with 60 trials and 50% (30 steps) / 34% (150 steps) with 240; 65-78% needs local refinement or the auditor's particular draw, and the evolved rule remains significantly faster than every control in run 0 at both horizons"; correction (2): "README evolved 0.579 is still 0.4% ahead of the control's 0.5816, and that genome is not available for a paired test".
Derived: 65% (upper end of L331) is the auditor's 60-trial draw (C6: 0.651); L332 gives both 240-evaluation searches (verifier 50%/34%, auditor 74%/70%); "p <= 0.032" in L333 is the largest p over the verifier's controls (0.027) and the auditor's 240-evaluation control (0.032), "p <= 1.2e-7" likewise (1.2e-7 and 7.3e-8); "with which it was compared pairwise" because no paired test of the auditor's 60-trial run-0 control is reported. L334: 0.668 to 0.676 and 0.582 to 0.587 are the auditor's and the verifier's searches of runs 1 and 2, with 39 or 40 of 40.

### Item 3, the capped baseline (tasks-5, method-4): L336-L340 (added)
Source: tasks-5 verdict (verify_tasks.json, checked_how): "Momentum tuned by area gets factor 30 (lr 0.3). 0 of 8 tuning problems are at the cap; held-out problems 27 and 38 are. Geometric-mean area ratio 1.059 with them and 0.738 without"; "At 150 steps 5 problems are at the cap (6, 12, 22, 27, 38)"; "Its median log ratio at 30 steps is -0.162, so only the mean is affected"; "The arithmetic 0.18 and 0.91 is right"; correction: "The two momentum runs never become non-finite". tasks-5 finding (audit_tasks.json, evidence): "typical log ratio on this benchmark is -0.38"; "One diverging problem in 40 moves a mean by 0.18"; "statements of the form 'faster than every tuned seed' include it". method-4 verdict (checked_how): "capped on 2/40, reported 1.0590, 0.7384 without those two problems"; "log(1e3)/40 = 0.173"; correction: "the mean difference is -0.203 only because momentum is capped on 2 problems; the evolved rule is lower on 3/40, the median difference is +0.174". C6 (0.1822; the gap 0.0899); C7 (momentum area 1.0590, validation mean difference -0.2033, 3/40). Because the momentum runs never became non-finite, the item says "at the cap", not "diverges".

### Item 4, the 3-generation run (method-7, method-2): L341-L345 (added; replaces the old sentence "With `--selection-objective final_validation` a 3-generation run (6 held-out problems) returned plain SGD with a retuned step size and no significant difference from the tuned seeds.")
Source: method-2 finding (audit_method.json, evidence): "that run regenerates with --selection-objective final_validation --generations 3 --held-out-tasks 6 --random-seed 0: it returns -0.3907*gradient"; method-7 verdict (checked_how): "the guessed command regenerates it ...: -0.3907*gradient, structurally new False"; correction: "'all p >= 0.31' for the 3-generation run is true only for the validation tests at 30 steps. Validation at 150 steps goes down to p = 0.156, and two training-area tests have p = 0.031 (faster than AdaBelief on 6/6 at 30 steps, slower than momentum on 6/6 at 150)"; method-2 verdict: "2/2^6 = 0.031". C6.

### Item 5, what the benchmark can separate (method-2, tasks-1, tasks-2): L346-L351 (added; replaces "`RegressionTask` with the current models does not separate optimizers by generalization, so a claim that evolution finds a better optimizer needs other tasks.")
- L347. method-2 finding (evidence; the paragraph is headed "Measured on the 40 held-out problems of run 0"): "With 40 problems it does: for validation-tuned seeds Friedman p = 8.9e-6, 20 of 45 pairs p < 0.05, 6 after Bonferroni, SGD best (0.6975), Lion worst (0.7160). The spread is only 2.6%." C6 (1.0265).
- L348. tasks-1 finding (audit_tasks.json, evidence, item 4): "Ten seeds tuned for final validation on the 8 meta-training problems (seed 1000), scored on 12 held-out problems at 30 steps ... 1 of 45 seed pairs differs at p < 0.05, where about 2 are expected by chance"; verdict (checked_how): "Item (4) reproduced exactly ...: validation-tuned seeds 0.010 (range 0.030) / 0.518 / 0.031 / 1 of 45". C10 and C13 (v12_topk.py and v6_families.py defaults 1000 and 2_000_000): these are the meta-training problems and the first 12 held-out problems of run 0.
- L349. tasks-1 finding (evidence): "Measured on evolve_update_rules.make_problems(20, 2_000_000), the first 20 held-out problems of README run 0"; "RBF kernel ridge regression tuned by 3-fold cross-validation on the problem's own training split"; "Tuned SGD (one learning rate for the 20 problems, chosen on them for final validation)". Verdict (correction 1): "SGD is 1.5% above kernel ridge (1.8%) and 12.2% above the floor (11.4%)"; correction 3: "'No rule could show a validation gain' is inferred, not shown" (so the draft does not claim it).
- L350. tasks-2 verdict (verify_tasks.json, checked_how): "All valid seed x factor variants: overall 0.81 (regression, 78 rules) and 0.88 (mixture, 90 rules); among the 10 best by training area -0.72 and -0.71". C13 places both on the 8 meta-training problems of run 0 (v12_regression_fixed.out: "Spearman(area, final validation) on meta-training 0.81"; "best 10 by training area: Spearman(area, final validation) -0.72").
- L351. tasks-2 verdict (checked_how): "Best learning rate for final validation: SGD 0.3, 0.1, 0.01 and Adam 0.01, 0.001, 0.0001"; correction 2: "'Proportional to 1/horizon' is exact for SGD (slope -1.00)". tasks-2 finding (evidence, item 4): "Learning rate times steps is 9, 15, 10 and 0.3, 0.15, 0.1"; "an implicit early stop". C13 (v3_curves.py ran on the first 20 held-out problems of run 0).

### Item 6, the limits of three runs (method-4, method-7, hygiene-6): L352-L359 (added; replaces "Limits: three runs")
Source: method-4 finding (audit_method.json, evidence): "--random-seed sets both the problems (:432-433) and the search RNG (:419-421), so task-sampling and search variance cannot be separated"; "compare_on_held_out (:367-401) stores means, win counts and p-values; summary.json has no per-problem values (:456-467)"; "Recomputed for run 0 from the lead's genome: evolved minus grid-tuned AdaBelief = -0.0895 log units at 30 steps, 95% bootstrap interval [-0.125, -0.055]"; verdict (checked_how): "evolved minus grid-tuned AdaBelief -0.0895 [-0.1253, -0.0551]"; correction: "intervals and per-problem values are what is missing". C5 (sign test: 6 runs 0.031, 5 runs 0.0625, 3 runs 0.25; 2 of 3 gives 1.0); C10 (lines 432-433). The table: runs 0 and 2 faster than AdaBelief, run 1 slower, at both horizons. hygiene-6 finding (audit_hygiene.json, evidence): "The results table at lines 235-246 is transcribed by hand"; verdict (checked_how): "my own re-run of tuning and the held-out comparison for seed 0 gives Nesterov 0.696898 and SGD 0.697471". method-7 verdict (checked_how): "the lead's run 0 (945.2 s) gives 0.5954 / 0.2331 and 0.8945 / 1.3016"; "All agree with the README table to its 3 digits"; correction: "Runs 1 and 2 evolved columns were regenerated by nobody."

## 4. "Why it exists": unchanged
It describes commit 15d6546, and no audit verdict or merged code makes one of its sentences false.
legacy-1 finding (audit_legacy.json, evidence, item 2): "The README's cause is right; its clause 'mutate() clears serialized_module' (genome.py:205) is true but not operative, because children never get one."
legacy-1 verdict (verify_legacy.json): partially_confirmed, "Core confirmed: no child executes"; its corrections concern other files and counts of other runs (0 of 111 and 0 of 135 guided children), not the sentences of this subsection.
hygiene-6 verdict (verify_hygiene.json): "26/26, 0/26, 0/26" with 1 mutation per seed.
The merged code still has `OptimizerGenome.mutate` (genome.py line 201) with `self.serialized_module = None` (line 204), `class DynamicOptimizerModule` (graph_builder.py line 321), `def rebuild_and_script` (line 471) and scripts/diagnose_offspring_validity.py.

## 5. Left out (could not be checked)
- The run 1 and run 2 counts and p-values of the base README ("30 of 40", "39 of 40", "two-sided p <= 0.0011", "against every other seed p <= 0.039", "16 of 40, p = 0.044", "35 of 40"): no summary of these runs exists here, and method-4 says p <= 0.039 "cannot be checked without that summary".
- The evolved columns of runs 1 and 2 (0.715, 0.602, 0.749, 0.848, 0.579, 0.253, 0.743, 1.117) stay in the table because the brief keeps the table; the draft says they were not rerun.
- The run time of a full run of the current code: no long run was started (task rule), and method-7 times only 57d8c65.
- A weights-only or constants-only control at the 2400-evaluation budget: nobody ran one (core-1 "Not run: any 40-generation run"; method-1 correction (3)).

## 6. Not done
- No long run, no full test suite, no lint (the draft is Markdown; black, isort and ruff do not read it).
- No web request (the AdaBelief citation and the adabelief_pytorch default come from the code docstring and the core-8 verdict).
- No git command that changes anything; no change to the worktree. The `--help` runs early in this task created /home/user/wt-claims/__pycache__/ (bytecode of the imported modules); I removed that directory and from then on ran with PYTHONDONTWRITEBYTECODE=1 from a copy. `git status --short --ignored` in the worktree prints nothing now.
