"""Evolve optimizer update rules (``update_rule_graph.py``) and compare them with tuned seed rules.

    python evolve_update_rules.py --task-seed 10 --search-seed 10 --workers 2

Problems are described in ``update_rule_problems.py``, scores in ``update_rule_evaluation.py``, the
statistics in ``update_rule_statistics.py`` and the JSON records of genomes, scores and problems in
``update_rule_records.py``. The three sets of problems a search sees are what the literature calls meta-training,
meta-validation and meta-test sets; here they are called meta-training, selection and held-out problems.

What a run does
---------------

1. Draws four disjoint sets of problems from ``--task-seed``: meta-training problems
   (``--meta-training-problems`` per training family), selection problems (``--selection-problems`` per
   training family), held-out problems (``--held-out-problems`` per family, for the training families and for
   ``--held-out-families``) and, for each held-out family, ``--retuning-problems`` problems on which update
   scales are retuned. Then it writes ``protocol.json``, with a descriptor of every drawn problem, before any rule
   is scored.
2. Tunes the learning rate of every seed rule on the meta-training problems over ``LEARNING_RATE_FACTORS``,
   extending the grid while a family's best factor is its first or last entry. The scores of the seed rules
   also give the fixed weighting of the families (``FamilyStandardization``): for each family and score field,
   the mean and the standard deviation over the seed rules of the best family mean that each seed rule reaches
   over its factors, on the meta-training problems at ``--steps``. The fixed weighting turns the family means
   of a rule into the one number that fitness and selection need. No test uses it.
3. Searches in three ways on the meta-training problems. Each search may run ``--rules-per-search`` rules
   (default: population size times ``--generations``). A rule run is a genome whose content key
   (``rule_content_key``) the search has not scored before. The searches share one evaluator, so a rule that
   another search ran is not run again, but it still counts for this search: the count is the one an
   evaluator of the search's own would give.

   random search
       The budget is divided equally over the seed rules. For each seed rule: its grid-tuned version and then
       random draws of its learning rate (log-uniform within ``RANDOM_SEARCH_LEARNING_RATE_DECADES`` decades
       of the grid-tuned value) and of its own hyperparameters (``update_rule_graph.SEED_HYPERPARAMETER_RANGES``)
       until its share is used. This is ordinary tuning of a standard optimizer.
   ``constants_only`` evolution
       NEAT from the tuned seed rules with every structural mutation switched off: each genome keeps the graph
       of one seed rule and only connection weights and node biases change.
   ``structure_and_constants`` evolution
       NEAT as configured: a mutation may also make one structural change (``UpdateRuleGenome.mutate``), and
       crossover can change the structure of a child too (below).

   In every later generation the ``elitism`` best genomes of a species are kept unchanged, and every other
   genome is made by neat-python's ``DefaultReproduction``: two parents are crossed
   (``DefaultGenome.configure_crossover``) and the result is mutated once. The child has the genes of the
   fitter parent (on equal fitness, of the second parent drawn), and a gene that both parents have takes each
   attribute from either parent with probability 1/2 (the weight and the enabled flag of a connection; the
   bias, response, activation and aggregation of a node). At most one change besides weight changes is
   therefore a property of ``mutate``, not of a child: in the ``structure_and_constants`` evolution crossover
   can disable a connection that has no node on it, enable a split connection again next to the path that
   replaced it and give a node the activation or the aggregation of the other parent. In the ``constants_only``
   evolution every genome keeps the graph of its seed rule with every connection enabled, and the seed rules
   share no connection and no hidden node (the output nodes that they share are all the identity of a sum with
   response 1), so crossover there mixes only weights and biases.

   The first two are controls for the claim "evolution found a new rule": a gain that they also reach comes
   from tuning constants, not from a new structure. The first generation holds every tuned seed rule once
   without a change; the rest of it are children one mutation away from them. An evolution runs generation
   after generation until its budget is used; in the last generation the genomes are scored in order while
   the budget lasts and the others get the fitness of an invalid rule. An evolution that finds too few new
   rules stops after ``GENERATION_LIMIT_FACTOR`` times as many generations as the budget would fill with new
   rules only, and says so (``budget_reached`` is false). The search is one population
   (``compatibility_threshold = inf`` in the NEAT config); the history holds the species sizes of every
   generation, so that this can be checked.
   Fitness is the Pareto front index (``pareto.nondominated_sort``) over three objectives to minimize: final
   validation loss, a loss area (validation loss when ``--selection-objective`` is ``validation_area``,
   training loss otherwise) and rule complexity. Ties within a front are broken by ``--selection-objective``.
4. Selection, by the same procedure for every method. The grid of a seed rule, the random search of a seed
   rule and each evolution hand over up to ``--selection-candidates`` of their rules on the meta-training
   problems, the best first by selection value and taken in rounds over structures (``structure_signature``),
   that is, the best rule of every structure, then the second best of every structure and so on. The grid and
   the random search of a seed rule take them from their valid rules, or from all their rules when none is
   valid; an evolution takes them from its valid rules only, so an evolution without a valid rule hands over
   none and its method has no rule. Rules with equal per-problem scores count once (``CandidatePool``): within
   one structure the one of lowest complexity is kept, across structures the one taken first in the rounds.
   The grid and the random search of a seed rule have a single structure, so they hand over their best rules.
   Of the candidates, the one with the lowest selection value on the selection problems among those valid there
   is the method's rule; when none is valid there, the first candidate is, and the record says so. With
   ``--selection-problems 0`` the meta-training problems take the place of the selection problems. The best
   tuned seed rule of the primary analysis is resolved here (``resolve_best_tuned_seed``).
   Every selected rule is then checked at ``--long-horizon-steps`` (``check_rules_at_horizon``, family by
   family): on the selection problems for the training families and, as it is, on the retuning problems for
   the held-out families. ``selection.json``, ``rules.pkl`` and ``candidates.json.gz`` (every handed-over
   candidate with its scores on the meta-training and the selection problems) are written before any held-out
   problem is scored.
5. Scores every selected rule on the held-out problems at ``--steps`` and at ``--long-horizon-steps`` and
   compares each evolved rule with every other rule within each family. On a held-out family the rules are
   compared twice: as they are and after an update scale is retuned for each rule on that family's retuning
   problems (``retune_update_scales``). The retuned rules are also checked at ``--long-horizon-steps`` on the
   retuning problems before their long-horizon comparison. At ``--long-horizon-steps``, a rule that failed the
   check in a family is reported separately there: its tests in that family are kept apart
   from the others (``tests_reported_separately``), enter no claim and form Holm families of their own. A
   candidate that failed in a claim family makes no claim. A family that no check covered (a held-out family
   without retuning problems) is marked as not checked. At ``--steps`` the rules whose selection or retuning
   failed are only marked, so that the primary analysis keeps both of its comparators.

Validity: a rule is valid on a set of problems when it diverges on none of them, ends on none of them with a
final validation loss above the initial one and lowers the validation loss on average in every family
(``update_rule_evaluation.score_rule``).

Comparisons (``compare_on_held_out``) are paired over the problems of one family. A test is the exact Wilcoxon
signed-rank test with Pratt's treatment of zero differences; its estimate is the Hodges-Lehmann estimate with
the two-sided interval that inverts the two-sided test and the one-sided upper bound that inverts the one-sided
test. The share of problems on which the candidate is lower is given with them
(``update_rule_statistics.compare_candidate_with_baseline``). The mean difference is kept as a description
that depends on the cap and never stands next to a p-value. Failures are counted: for every rule and family
the problems that diverged and the problems that end above their initial validation loss (a diverged problem
counts as both), and for every pair of rules the two discordant counts of the latter.

The null hypothesis of one test is that the differences (candidate minus other rule) in that family are
independent and symmetric about zero, as when the two rules are exchangeable on each problem; for continuous
differences, a centre of symmetry above zero only lowers the rejection rate. A rejection therefore says that
the differences tend to be negative in the sense of their pseudo-median (the median of the mean of two
independent differences, which the Hodges-Lehmann estimate estimates), not that the candidate is lower on most
problems: with skewed differences a test can reject while the candidate is lower on fewer than half of the
problems, which is why the share of problems on which it is lower is reported next to every test. A claim over
several families or several rules is an intersection-union claim: it holds when every one-sided test in the
candidate's favour rejects, and its p-value is the largest of their p-values (Berger 1982). Its null hypothesis
is the union of the null hypotheses of its tests, and it keeps the level of the single tests whatever the
dependence between them. For one comparison, one candidate, one family and one score field, the one-sided
p-values against all other rules form one family for Holm's adjustment (Holm 1979).

Primary analysis, fixed in ``protocol.json`` before anything is scored: the rule of the structure search
(``evolved``) is compared at ``--steps`` on the held-out problems of the training families, in the score field
of ``--selection-objective``, with (a) the best tuned seed rule and (b) the ``constants_only`` rule. Each of
the two is an intersection-union claim over the training families at one-sided level ``PRIMARY_LEVEL``; the two
p-values are adjusted for each other by Holm's method. Everything else (other rules, the long horizon, the
held-out families, the other score fields) is secondary. One run gives one evolved rule; a claim about the
method needs runs with several task seeds (``scripts/summarize_update_rule_runs.py``), combined by the rule
that ``protocol.json`` states.

"New structure" (``is_structurally_new``) is decided on ``structure_signature``, which ignores node keys,
constants and the parts of a rule that cannot reach the parameter update. It compares graphs, not functions,
so it cannot be complete: a maximum over one input, a clamp of a value that stays inside [-1, 1] or two paths
that together give one coefficient still count as new. Deciding by function (no seed structure with refitted
constants reproduces the rule's updates on probe inputs) would be more robust.

Files written to ``--output-dir``
---------------------------------

A run refuses a directory that holds one of these files, or a ``best_genome.pkl`` or ``best_genome_<rule>.pkl``
of an earlier version of this script, unless ``--overwrite-output-dir`` is given, which removes them first and
logs their names (``files_of_an_earlier_run``). All JSON files write a missing number (NaN, infinity) as null.

``protocol.json``, written after the problems are drawn and before any rule is scored:
    ``arguments``: every command-line argument after defaults are resolved, under its name in the namespace of
    ``build_argument_parser`` (``population_size``, ``generations``, ``rules_per_search`` and so on;
    ``scoring_path`` says how every rule of the run was trained on its problems, see
    ``update_rule_evaluation.score_rule``); ``output_dir`` and ``config_file`` are left out and replaced by
    ``output_directory_name`` and ``config_file_name`` (base names).
    ``task_seed``, ``search_seed`` and ``largest_generation_count`` (``largest_generation_count_for``).
    ``problem_sets``: for ``meta_training``, ``selection``, ``held_out`` and ``retuning``, the ``seed`` passed
    to ``make_problem_suite``, ``families``, ``problems_per_family``, ``seed_by_family`` (seed plus the
    family's offset) and ``problem_digests`` (``problem_digest``: SHA-256 of every field of each problem that
    enters a score, from the family, the loss, the batch size and the structure of the model to the initial
    parameters and the training and validation data).
    ``problem_descriptors`` (``update_rule_records.problem_descriptors``): for each of the four sets, one entry per
    problem in the order of ``problem_digests``, with ``family``, ``index_in_family`` (the place of the problem
    among the problems of its family in the set), ``initial_validation_loss`` and ``input_dimension`` (where the
    problem's ``details`` hold one); a teacher_student_streaming problem adds
    ``initial_validation_hessian_largest_eigenvalue`` (the largest eigenvalue of the Hessian of the validation loss
    at the initial parameters) and a least_squares problem ``dimension`` and
    ``training_loss_largest_hessian_eigenvalue`` (from its ``details``). They are computed from the drawn problems
    alone, before any rule is scored; they draw no random number and change no problem.
    ``problem_descriptors_error``: null, or the type and the message of the error that describing the problems
    raised, with every absolute path in the message replaced by its last component or, when that component holds
    the user name, by "~" (``_error_text``); ``problem_descriptors`` is then null. The run does not stop for this
    error.
    ``steps_without_sample_reuse``: the largest number of steps in which no streaming problem uses a training
    sample twice (null without streaming problems); ``largest_horizon_steps``.
    ``code``: ``git_commit``, ``git_changed_tracked_files``, ``git_untracked_files`` (empty outside a git
    checkout), ``source_file_sha256`` (the repository files of the Python modules this process has loaded,
    tests left out), ``config_file_sha256`` and ``config_text``. The record is read before the problems are
    drawn, when the run has loaded every repository module that it loads, and the run expects it until it ends
    (``update_rule_evaluation.expecting_code``). The run stops with
    ``update_rule_evaluation.CodeChangedDuringRun``, which names the file, when one of these files has another
    SHA-256 as a pool of worker processes is to start and when a ``load_neat_config`` finds another SHA-256 of
    the config. It also stops in a task of a worker process that has loaded a repository file with another
    SHA-256, one written after its pool started or one that the record does not list. Not covered are the
    installed libraries and a file or the config changed after this process read it and before the record was
    read; a file that cannot be imported, written while the workers of a pool start, holds the run until it can
    be imported again (``update_rule_evaluation``).
    ``environment`` (``environment_description``): the versions ``python``, ``torch``, ``numpy``, ``scipy`` and
    ``neat_python``, the ``platform``, ``neat_python_commit`` (``vcs_info.commit_id`` of the direct_url.json of
    the installed neat-python), ``torch_cpu_capability`` (``torch.backends.cpu.get_cpu_capability``),
    ``torch_blas_info``, ``torch_lapack_info``, ``torch_mkl_version`` and ``torch_mkldnn_version`` (lines of
    ``torch.__config__.show``), ``numpy_blas_name`` and ``numpy_blas_version`` (``numpy.show_config``),
    ``instruction_set_variables`` (the values of the environment variables ``ATEN_CPU_CAPABILITY``,
    ``MKL_CBWR``, ``MKL_ENABLE_INSTRUCTIONS``, ``ONEDNN_MAX_CPU_ISA``, ``NPY_DISABLE_CPU_FEATURES``,
    ``NPY_ENABLE_CPU_FEATURES`` and ``OPENBLAS_CORETYPE``),
    ``thread_count_variables`` (the values of ``OMP_NUM_THREADS``, ``MKL_NUM_THREADS`` and
    ``OPENBLAS_NUM_THREADS``), ``cpu_model`` and ``cpu_instruction_set_flags`` (the flags of the families of
    ``CPU_FLAG_PREFIXES``, from /proc/cpuinfo). An entry that is missing, unset or would hold a path is null, so
    that no path of this machine enters it.
    ``validity``, ``budget``, ``selection``: the rules of steps 3 and 4 in words.
    ``primary_analysis``: ``candidate``, ``candidate_search_mode``, ``candidate_is_run`` and
    ``reason_without_candidate`` (null when the candidate is run), ``comparison`` (the key of
    ``summary.json["comparison"]``), ``horizon_steps``, ``problems``, ``families``, ``score_field``,
    ``difference``, ``test``, ``null_hypothesis``, ``direction``, ``estimate``, ``combination_over_families``,
    ``level``,
    ``claims`` (for each: ``name``, ``comparator``, ``comparator_resolution``, ``comparator_is_run``) and
    ``multiplicity``.
    ``secondary_analyses``: what the other tests are and how Holm's adjustment is applied to them.
    ``combining_runs``: the rule by which the summary script combines runs, in words: ``unit``,
    ``per_run_number``, ``per_family_report``, ``claim_over_families`` and ``differing_protocols``.

``selection.json``, written after selection and before any held-out problem is scored:
    ``selection_problem_set`` (``selection``, or ``meta_training`` with ``--selection-problems 0``),
    ``selection_objective``, ``score_field``, ``fixed_weighting`` (``center`` and ``scale`` by family and
    score field).
    ``methods``: for every rule name (the seed rule names, the same names with ``_random_search`` and the
    names of the evolutions that handed over a rule; an evolution without a valid rule has no entry):
    ``method`` (``learning_rate_grid``, ``random_search`` or
    ``evolution``), ``seed_rule``, ``search_mode``, ``candidate_count``, ``distinct_structure_count``,
    ``distinct_score_count_on_selection_problems``, ``selection_values``, ``valid_on_selection_problems``,
    ``valid_candidate_count``, ``no_candidate_valid``, ``selected_candidate_index``, ``selected_selection_value``,
    ``rule`` (``describe_update_rule``), ``complexity``, ``is_structurally_new``, ``hyperparameters`` (all
    hyperparameters of the selected rule, defaults included; null for an evolved rule),
    ``learning_rate_log10_offset_from_grid_tuning`` and ``hyperparameter_positions_in_ranges`` (0 at the
    lower end of the range a random search draws from, 1 at the upper end, on the scale of the draw; null
    where they do not apply).
    ``best_tuned_seed``: ``rule``, ``selection_value``, ``valid_on_selection_problems``, ``rules_considered``,
    ``valid_rules``.
    ``primary_candidate``: ``rule``, ``available``, ``valid_on_selection_problems``.
    ``long_horizon_check``: the selected rules at ``--long-horizon-steps`` on the selection problems
    (``check_rules_at_horizon``): ``steps``, ``problem_set``, ``families``, ``rules`` (for each: ``valid``,
    ``valid_by_family`` and ``by_family`` with ``problem_count``, ``diverged_problem_count`` and
    ``problem_count_ending_above_initial_validation_loss``), ``rules_not_valid`` and
    ``rules_not_valid_by_family``; null when ``--long-horizon-steps`` equals ``--steps``.
    ``long_horizon_check_on_retuning_problems``: the same on the retuning problems of the held-out families,
    with the update scales as selected; null also without retuning problems.

``rules.pkl``, written with ``selection.json``: a dict from rule name to the selected genome. ``candidates.json.gz``
and ``summary.json`` hold its SHA-256.

``candidates.json.gz``, written after ``rules.pkl`` and before any held-out problem is scored, as gzipped JSON
(``write_gzipped_json``: the same content gives the same bytes):
    ``protocol_json_sha256``, ``selection_json_sha256`` and ``rules_pkl_sha256``: the SHA-256 of the three files
    as the run wrote them; each is computed on its own and is null for a file that could not be read. A committed
    copy of a file whose strings scripts/copy_run_files.py replaced has other bytes; the link from these SHA-256 to
    that copy is the ``original_sha256`` of the file's entry in the manifest.json of the copy.
    ``recording_error``: null, or the type and the message of the first error that computing a SHA-256 or building
    or writing the record raised, written as ``problem_descriptors_error`` is. The run does not stop for this error:
    the file then holds an empty ``methods`` and the other keys as far as they were computed (null otherwise). When
    even this file cannot be written, the run goes on without it.
    ``selection_problem_set`` (as in ``selection.json``) and ``problem_families_by_set``: the family of every
    problem of ``meta_training`` and of the selection problem set, in the order of ``problem_digests``, which is
    the order of every per-problem list below.
    ``methods``: the methods of ``selection.json["methods"]``, in its order, each with ``method``, ``seed_rule``,
    ``search_mode``, ``selected_candidate_index`` and ``candidates``. A method that handed over no candidate has
    no entry, as in ``selection.json``: an evolution without a valid rule (``summary.json["evolutions"]`` gives it
    ``candidate_count_handed_to_selection`` 0) and the random search of a seed rule that ran no trial
    (``summary.json["random_search"]["by_seed_rule"]`` gives it ``rules_run`` 0).
    ``candidates``: every candidate that the method handed over, in hand-over order (the order of
    ``selection_values``), each with ``index``, ``order_of_appearance``, ``genome``, ``rule``
    (``describe_update_rule``), ``complexity``, ``is_structurally_new``, ``structure_signature`` and
    ``structure_signature_sha256``, ``content_key`` (``rule_content_key``) and ``content_key_sha256`` (each of the
    two the SHA-256 of the ``repr`` of the value before it), ``meta_training`` and ``selection``.
    ``order_of_appearance`` decides between equal selection values on the meta-training problems, the lower first:
    the place of the factor in the sorted grid of a seed rule, the place of the trial in the random search of a
    seed rule or, in an evolution, the number of valid genomes that the evolution gave to its ``CandidatePool``
    before this one. A rule that took the place of a kept rule with the same per-problem scores, since it has a
    lower complexity, keeps the order of the rule that it replaced.
    ``genome`` (``update_rule_records.genome_record``; ``genome_from_record`` builds the genome again): ``key``,
    ``fitness``, ``nodes`` (each [key, bias, response, activation, aggregation]), ``connections`` (each [input key,
    output key, weight, enabled]) and ``attributes`` (``seed_name``, ``hyperparameters``, ``learning_rate_factor``
    and ``update_scale``, where the genome has them). The nodes and the connections are in their order in the genome.
    ``meta_training`` and ``selection`` (``update_rule_records.score_record``): the score on the meta-training
    problems with which the search ranked the candidate and the score on the selection problems with which
    selection chose among the candidates, each with ``selection_value``, ``valid``, ``mean_log_ratios`` (by score
    field), ``family_means`` (by family and score field), ``per_problem_log_ratios`` (by score field, one value per
    problem), ``per_problem_diverged`` and ``per_problem_ends_above_initial_validation_loss``. The lists are empty
    for a rule that could not be run.

``summary.json``, written at the end:
    ``protocol`` and ``selection``: the contents of ``protocol.json`` and ``selection.json``.
    ``file_sha256_before_the_held_out_problems``: by file name, the SHA-256 of ``protocol.json``,
    ``selection.json``, ``rules.pkl`` and ``candidates.json.gz``, the files that the run wrote before it scored any
    held-out problem, read when ``summary.json`` is written; null for a file that does not exist or cannot be read.
    ``code_at_end``: ``code`` read again; ``code_changed_during_run`` and ``code_differences`` say whether
    and where it differs from ``protocol["code"]`` in the commit, the changed tracked files or a SHA-256; the
    untracked files are not compared, since the run's own files can be among them. A change that the start of
    a pool, a task of a worker process or ``load_neat_config`` meets stops the run before (``code`` above), so
    these entries hold the changes that the run met nowhere else: of the commit and the changed tracked files,
    of a file changed after the last pool of the run started (at any time with ``--workers 1``) and of the
    config changed after its last load.
    ``seed_rule_tuning``: by seed rule, ``default_learning_rate``, ``best_factor``,
    ``best_factor_is_at_grid_edge``, ``has_valid_factor``, ``candidate_count_handed_to_selection``,
    ``selection_value_by_factor``, ``family_mean_by_factor`` and ``diverged_problem_count_by_factor``;
    ``seed_rule_tuning_rules_run``.
    ``random_search``: ``rule_budget``, ``rules_run``, ``rules_run_on_the_shared_evaluator``, ``seconds`` and
    ``by_seed_rule`` with ``rules_run``, ``draw_count``, ``valid_trial_count``, ``grid_tuned_selection_value``,
    ``best_selection_value_on_meta_training``, ``best_trial_is_the_grid_tuned_seed_rule``,
    ``best_hyperparameters_on_meta_training``, ``best_learning_rate_log10_offset_from_grid_tuning``,
    ``best_hyperparameter_positions_in_ranges`` and ``candidate_count_handed_to_selection``.
    ``evolutions``: by rule name (``evolved``, ``constants_only``), ``search_mode``, ``rule_budget``,
    ``rules_run``, ``rules_run_on_the_shared_evaluator``, ``budget_reached``, ``scoring_request_count``
    (genomes scored, repeats included), ``generation_count``, ``candidate_count_handed_to_selection``,
    ``seconds``, ``rule``, ``rule_is_structurally_new`` and ``rule_complexity`` (the selected rule; missing
    when the evolution found no valid rule) and ``history``: one entry per generation with ``generation``,
    ``population_size``, ``scored_genome_count``, ``unscored_genome_count``, ``new_rule_count``,
    ``rules_run_so_far``, ``valid_genome_count``, ``structurally_new_valid_genome_count``, ``species_sizes``
    (largest first), ``best_selection_value``,
    ``best_final_validation_log_ratio``, ``best_training_area_log_ratio``, ``best_validation_area_log_ratio``
    and ``best_complexity`` (of the valid genome with the lowest selection value).
    ``comparison``: by ``held_out_<steps>_steps``, the result of ``compare_on_held_out`` without its
    per-problem values:
    ``steps``, ``families`` and ``claim_families`` (the training families);
    ``rules``: by rule, ``complexity``, ``update_scale``, ``valid_before_held_out_scoring`` and ``by_family``
    with ``problem_count``, ``diverged_problem_count``, ``problem_count_ending_above_initial_validation_loss``
    (a diverged problem counts as both), ``valid_before_held_out_scoring`` (null in a family that the check
    did not cover) and, by score field, ``median`` and ``mean_depends_on_cap`` (null where the field is not
    defined); ``could_not_be_scored`` in place of ``by_family`` for a rule whose graph could not be run;
    ``tests``: by candidate, family, score field and other rule, ``problems``, ``candidate_lower_on_problems``,
    ``candidate_higher_on_problems``, ``candidate_equal_on_problems``, ``share_of_problems_candidate_lower``,
    ``signed_rank_test`` (``rank_sum_candidate_lower``, ``rank_sum_candidate_higher``,
    ``one_sided_p_candidate_lower``, ``one_sided_p_candidate_higher`` and ``two_sided_p``), ``hodges_lehmann``
    (``estimate``, ``interval`` (two-sided), ``achieved_confidence``, ``requested_confidence``,
    ``one_sided_upper_bound`` (the bound that goes with ``one_sided_p_candidate_lower``) and
    ``one_sided_upper_bound_achieved_confidence``; interval and bound are null when the family has too few
    problems for the requested confidence) and
    ``descriptive_mean_difference_depends_on_cap`` (``mean``, ``bootstrap_interval`` and
    ``bootstrap_nominal_confidence``), all from ``update_rule_statistics.compare_candidate_with_baseline``;
    ``discordant_count_candidate_ends_above_initial``,
    ``discordant_count_other_ends_above_initial``, ``holm_adjusted_one_sided_p_candidate_lower`` and
    ``holm_family_size``; a field that is not defined on every problem of a family is not tested there;
    ``tests_reported_separately``: the same, at ``--long-horizon-steps``, for the tests in a family where the
    candidate or the other rule failed the check before held-out scoring; they are in no claim, and each
    candidate, family and score field is a Holm family of its own; ``claims_not_made``: by candidate, why it
    makes no claim (it failed that check in a claim family);
    ``claims_over_families``: by candidate, score field and other rule, ``one_sided_p_candidate_lower_by_family``,
    ``intersection_union_p_value`` and ``hodges_lehmann_estimate_below_zero_in_every_family`` (the
    Hodges-Lehmann estimate is below zero in every family of ``claim_families``);
    ``every_tuned_seed``: by candidate and score field, ``tuned_seeds``, ``families``,
    ``intersection_union_p_value`` and ``hodges_lehmann_estimate_below_zero_against_every_tuned_seed_in_every_family``
    (a Hodges-Lehmann estimate below zero says that the pseudo-median of the differences is below zero, not
    that the candidate is lower on most problems; ``share_of_problems_candidate_lower`` says that);
    ``check_before_held_out_scoring``, ``families_not_checked_before_held_out_scoring`` and
    ``rules_not_valid_before_held_out_scoring`` (``mark_rules_not_valid_before_held_out_scoring``): at
    ``--steps`` the rules whose selection found no candidate valid on the selection problems, in the training
    families; at ``--long-horizon-steps`` the rules that failed ``long_horizon_check`` (training families) or
    ``long_horizon_check_on_retuning_problems`` (held-out families).
    ``update_scale_retuning``: by held-out family, ``rules`` (by rule: ``best_update_scale_factor``,
    ``best_factor_is_at_grid_edge``, ``grid_was_extended``, ``has_valid_factor``, ``selection_value`` and
    ``selection_value_by_factor``), ``rules_with_best_factor_at_grid_edge`` and ``long_horizon_check`` (as in
    ``selection.json``, on the retuning problems of the family, for the retuned rules).
    ``comparison_update_scale_retuned``: by held-out family, then as ``comparison`` with the family itself as
    ``claim_families``; at ``--steps`` the marked rules are those without a valid update scale.
    ``primary_analysis`` (``primary_analysis_result``): ``candidate``, ``comparison``, ``families``,
    ``score_field``, ``level``, ``available`` and ``reason`` (why not, when not available),
    ``candidate_valid_on_selection_problems`` and ``claims``: by claim name (``lower_than_the_best_tuned_seed``
    and ``lower_than_constants_only``, the ``name`` entries of ``protocol["primary_analysis"]["claims"]``),
    ``comparator`` (the resolved rule),
    ``available``, ``reason``, ``comparator_valid_on_selection_problems``, ``by_family`` (``problem_count``,
    ``one_sided_p_candidate_lower``, ``hodges_lehmann``, ``share_of_problems_candidate_lower``,
    ``candidate_lower_on_problems``, ``candidate_higher_on_problems``, ``candidate_equal_on_problems``,
    ``discordant_count_candidate_ends_above_initial`` and
    ``discordant_count_comparator_ends_above_initial``), ``intersection_union_p_value``,
    ``hodges_lehmann_estimate_below_zero_in_every_family``, ``holm_adjusted_p_value``, ``holds_at_level``
    (false also in a run whose structure search had no candidate valid on the selection problems) and
    ``reason_it_does_not_hold`` (null when it holds).
    ``largest_holm_family_size`` and ``seconds``: wall-clock seconds by stage (``seed_rule_tuning``,
    ``random_search``, ``evolution_evolved`` and ``evolution_constants_only`` for the evolutions that ran,
    ``selection``, ``held_out_comparison``, ``retuned_comparison`` and ``total``).

``per_problem_log_ratios.json.gz``: ``comparison`` and ``comparison_update_scale_retuned`` with the same keys
as in ``summary.json``, each comparison with ``problem_families``, ``per_problem_log_ratios`` (by rule and score
field, in the order of ``problem_families``) and ``per_problem_diverged``.

References
----------

Berger, R. L. (1982). Multiparameter Hypothesis Testing and Acceptance Sampling. Technometrics 24(4), 295-300.

Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. Scandinavian Journal of Statistics
6, 65-70.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import io
import itertools
import json
import logging
import math
import os
import pickle
import platform
import random
import re
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

import neat
import numpy as np
import scipy
import torch

from metrics import Metric
from pareto import nondominated_sort
from update_rule_evaluation import score_rule  # noqa: F401  (re-exported for tests)
from update_rule_evaluation import (
    DEFAULT_SCORING_PATH,
    LOG_RATIO_CAP,
    SCORE_FIELDS,
    SCORING_PATHS,
    ExpectedCode,
    FamilyStandardization,
    RuleEvaluator,
    RuleScore,
    check_config_file,
    expecting_code,
    file_sha256,
    repository_source_file,
    rule_content_key,
)
from update_rule_graph import (
    SEED_HYPERPARAMETER_RANGES,
    SEED_RULES,
    UpdateRuleGenome,
    build_seed_genomes,
    describe_update_rule,
    rule_complexity,
    sample_seed_hyperparameters,
    scale_learning_rate,
    scale_update,
    structure_signature,
    update_scale_of,
)
from update_rule_problems import make_problems  # noqa: F401  (re-exported for tests)
from update_rule_problems import (
    FAMILY_SEED_OFFSETS,
    PROBLEM_FAMILIES,
    EvaluationProblem,
    make_problem_suite,
    problem_indices_by_family,
    steps_without_sample_reuse,
)
from update_rule_records import (
    content_key_sha256,
    genome_record,
    problem_descriptors,
    score_record,
    structure_signature_sha256,
)
from update_rule_statistics import (
    LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION,
    compare_candidate_with_baseline,
    holm_adjusted_p_values,
    intersection_union_p_value,
)
from utility import repository_file

logger = logging.getLogger(__name__)

REPOSITORY_DIRECTORY = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_FILE = os.path.join(REPOSITORY_DIRECTORY, "neat-config-update-rules")

LEARNING_RATE_FACTORS: Tuple[float, ...] = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
# Factors added, one at a time, while the best factor of a seed rule in some family is at the end of its grid.
LARGER_LEARNING_RATE_FACTORS: Tuple[float, ...] = (1000.0, 3000.0, 10000.0, 30000.0)
SMALLER_LEARNING_RATE_FACTORS: Tuple[float, ...] = (0.003, 0.001, 0.0003, 0.0001)
# Factors tried when the update of a selected rule is rescaled for a held-out family, and the factors added,
# one at a time, while a rule's best factor is at the end of its grid.
UPDATE_SCALE_FACTORS: Tuple[float, ...] = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
LARGER_UPDATE_SCALE_FACTORS: Tuple[float, ...] = (300.0, 1000.0, 3000.0, 10000.0)
SMALLER_UPDATE_SCALE_FACTORS: Tuple[float, ...] = (0.003, 0.001, 0.0003, 0.0001)
# A random search draws a seed rule's learning rate within this many decades of its grid-tuned value.
RANDOM_SEARCH_LEARNING_RATE_DECADES = 1.0
# A child of the first generation that a mutation left equal to its seed rule is mutated again, at most this many
# times; a search whose mutation rates are all zero cannot change a rule, so the loop must end.
FIRST_GENERATION_MUTATION_ATTEMPTS = 100
# A random search gives up on a seed rule after this many draws per rule of its share (draws that repeat a
# rule do not count towards the share; with continuous hyperparameters they do not occur).
RANDOM_SEARCH_DRAWS_PER_RULE_LIMIT = 100
INVALID_FITNESS = -1.0e6
# An evolution stops after this many times the number of generations that its budget fills with new rules only.
GENERATION_LIMIT_FACTOR = 10

DEFAULT_TRAINING_FAMILIES: Tuple[str, ...] = ("teacher_student_streaming", "least_squares")
DEFAULT_HELD_OUT_FAMILIES: Tuple[str, ...] = ("mixture_classification_streaming", "noisy_regression_full_batch")
# Seeds of the four problem sets of a run are these bases plus the task seed (plus a per-family offset).
META_TRAIN_SEED_BASE = 1_000
SELECTION_SEED_BASE = 500_000
HELD_OUT_SEED_BASE = 2_000_000
RETUNING_SEED_BASE = 3_000_000
SEED_BASE_BY_PROBLEM_SET = {
    "meta_training": META_TRAIN_SEED_BASE,
    "selection": SELECTION_SEED_BASE,
    "held_out": HELD_OUT_SEED_BASE,
    "retuning": RETUNING_SEED_BASE,
}
# Task seeds run from 0 to LARGEST_TASK_SEED; TASK_SEED_UPPER_BOUND, the first seed that is refused, would
# give the meta-training problems the seeds of the selection problems.
TASK_SEED_UPPER_BOUND = SELECTION_SEED_BASE - META_TRAIN_SEED_BASE
LARGEST_TASK_SEED = TASK_SEED_UPPER_BOUND - 1
# np.random.seed accepts seeds below 2^32.
SEARCH_SEED_UPPER_BOUND = 2**32
RANDOM_SEARCH_SUFFIX = "_random_search"


class FinalValidationLoss(Metric):
    name = "Final Validation Loss (mean log ratio)"
    objective = "min"


class TrainingLossArea(Metric):
    name = "Training Loss Area (mean log ratio)"
    objective = "min"


class ValidationLossArea(Metric):
    name = "Validation Loss Area (mean log ratio)"
    objective = "min"


class RuleComplexity(Metric):
    name = "Rule Complexity"
    objective = "min"


OBJECTIVES = (FinalValidationLoss, TrainingLossArea, RuleComplexity)

# What "best" means when a seed rule's learning rate is tuned, when Pareto ties are broken and when a rule is
# selected.
#   final_validation  the validation loss after the last step
#   training_area     how fast the loss on the training batches falls (on streaming problems every batch
#                     is unseen data; on full-batch problems with noisy targets this rewards fitting noise)
#   validation_area   how fast the loss on the validation set falls
SELECTION_OBJECTIVES = ("final_validation", "training_area", "validation_area")
DEFAULT_SELECTION_OBJECTIVE = "final_validation"
SCORE_FIELD_BY_SELECTION_OBJECTIVE = {
    "training_area": "training_area_log_ratio",
    "validation_area": "validation_area_log_ratio",
    "final_validation": "final_validation_log_ratio",
}

SEARCH_MODES = ("structure_and_constants", "constants_only")
# Name of each evolution's rule in the comparison tables.
RULE_NAME_BY_SEARCH_MODE = {"structure_and_constants": "evolved", "constants_only": "constants_only"}
STRUCTURAL_MUTATION_SETTINGS = (
    "conn_add_prob",
    "conn_delete_prob",
    "node_add_prob",
    "node_delete_prob",
    "activation_mutate_rate",
    "aggregation_mutate_rate",
    "enabled_mutate_rate",
)

# The primary analysis (see the module docstring).
PRIMARY_CANDIDATE_SEARCH_MODE = "structure_and_constants"
PRIMARY_CANDIDATE = RULE_NAME_BY_SEARCH_MODE[PRIMARY_CANDIDATE_SEARCH_MODE]
CONTROL_RULE = RULE_NAME_BY_SEARCH_MODE["constants_only"]
BEST_TUNED_SEED = "best_tuned_seed"
PRIMARY_LEVEL = 0.05
FAILED_SELECTION_REASON = (
    "no candidate of the structure search was valid on the selection problems (a failed selection, which the"
    " analysis over runs counts as a run without a rule)"
)

PROTOCOL_FILE_NAME = "protocol.json"
SELECTION_FILE_NAME = "selection.json"
RULES_FILE_NAME = "rules.pkl"
SUMMARY_FILE_NAME = "summary.json"
PER_PROBLEM_FILE_NAME = "per_problem_log_ratios.json.gz"
CANDIDATES_FILE_NAME = "candidates.json.gz"
RUN_FILE_NAMES = (
    PROTOCOL_FILE_NAME,
    SELECTION_FILE_NAME,
    RULES_FILE_NAME,
    CANDIDATES_FILE_NAME,
    SUMMARY_FILE_NAME,
    PER_PROBLEM_FILE_NAME,
)
# The files written before any held-out problem is scored, whose SHA-256 summary.json repeats.
FILE_NAMES_BEFORE_THE_HELD_OUT_PROBLEMS = (
    PROTOCOL_FILE_NAME,
    SELECTION_FILE_NAME,
    RULES_FILE_NAME,
    CANDIDATES_FILE_NAME,
)
# Top-level keys of the JSON files; the module docstring describes each of them.
PROTOCOL_KEYS = (
    "arguments",
    "task_seed",
    "search_seed",
    "largest_generation_count",
    "problem_sets",
    "problem_descriptors",
    "problem_descriptors_error",
    "steps_without_sample_reuse",
    "largest_horizon_steps",
    "code",
    "environment",
    "validity",
    "budget",
    "selection",
    "primary_analysis",
    "secondary_analyses",
    "combining_runs",
)
SELECTION_KEYS = (
    "selection_problem_set",
    "selection_objective",
    "score_field",
    "fixed_weighting",
    "methods",
    "best_tuned_seed",
    "primary_candidate",
    "long_horizon_check",
    "long_horizon_check_on_retuning_problems",
)
SUMMARY_KEYS = (
    "protocol",
    "selection",
    "file_sha256_before_the_held_out_problems",
    "code_at_end",
    "code_changed_during_run",
    "code_differences",
    "seed_rule_tuning",
    "seed_rule_tuning_rules_run",
    "random_search",
    "evolutions",
    "comparison",
    "update_scale_retuning",
    "comparison_update_scale_retuned",
    "primary_analysis",
    "largest_holm_family_size",
    "seconds",
)
PER_PROBLEM_KEYS = ("problem_families", "per_problem_log_ratios", "per_problem_diverged")
CANDIDATES_KEYS = (
    "protocol_json_sha256",
    "selection_json_sha256",
    "rules_pkl_sha256",
    "recording_error",
    "selection_problem_set",
    "problem_families_by_set",
    "methods",
)
# The file whose SHA-256 each of the first three keys of CANDIDATES_KEYS holds.
FILE_NAME_BY_CANDIDATES_SHA256_KEY = {
    "protocol_json_sha256": PROTOCOL_FILE_NAME,
    "selection_json_sha256": SELECTION_FILE_NAME,
    "rules_pkl_sha256": RULES_FILE_NAME,
}
# The keys of a method of candidates.json.gz and of one of its candidates.
CANDIDATE_METHOD_KEYS = ("method", "seed_rule", "search_mode", "selected_candidate_index", "candidates")
CANDIDATE_KEYS = (
    "index",
    "order_of_appearance",
    "genome",
    "rule",
    "complexity",
    "is_structurally_new",
    "structure_signature",
    "structure_signature_sha256",
    "content_key",
    "content_key_sha256",
    "meta_training",
    "selection",
)


def selection_value(
    score: RuleScore, selection_objective: str, standardization: Optional[FamilyStandardization] = None
) -> float:
    """Return the quantity to minimize under ``selection_objective``.

    Without ``standardization`` this is the mean log ratio over all problems; with it (the fixed weighting of
    the families), the mean over the families of the standardized family means, which lets no single family
    decide the order.
    """
    if selection_objective not in SCORE_FIELD_BY_SELECTION_OBJECTIVE:
        raise ValueError(f"unknown selection objective {selection_objective!r}")
    field_name = SCORE_FIELD_BY_SELECTION_OBJECTIVE[selection_objective]
    if standardization is None:
        return getattr(score, field_name)
    return standardization.standardized_value(score, field_name)


def apply_search_mode(genome_config, search_mode: str) -> None:
    """Switch off, in place, every mutation that ``search_mode`` does not allow."""
    if search_mode not in SEARCH_MODES:
        raise ValueError(f"unknown search mode {search_mode!r}")
    if search_mode == "constants_only":
        for setting_name in STRUCTURAL_MUTATION_SETTINGS:
            setattr(genome_config, setting_name, 0.0)


def assign_pareto_fitness(
    genomes: Sequence,
    scores: Dict[int, RuleScore],
    selection_objective: str = DEFAULT_SELECTION_OBJECTIVE,
    standardization: Optional[FamilyStandardization] = None,
) -> None:
    """Set ``genome.fitness`` to minus the Pareto front index, with ties broken by the selection objective.

    The objectives are the final validation loss, a loss area (validation loss under ``validation_area``,
    training loss otherwise) and the rule's complexity, all minimized. Within a front the rule with the lowest
    selection value gets the highest fitness. An invalid rule gets ``INVALID_FITNESS``.
    """
    area_metric, area_objective = (
        (ValidationLossArea, "validation_area")
        if selection_objective == "validation_area"
        else (TrainingLossArea, "training_area")
    )
    objective_values = {}
    for genome in genomes:
        score = scores[genome.key]
        if not score.valid:
            genome.fitness = INVALID_FITNESS
            continue
        objective_values[genome.key] = {
            FinalValidationLoss: selection_value(score, "final_validation", standardization),
            area_metric: selection_value(score, area_objective, standardization),
            RuleComplexity: float(rule_complexity(genome)),
        }
    if not objective_values:
        return
    fronts = nondominated_sort(objective_values)
    ranked_by_selection = sorted(
        objective_values, key=lambda key: selection_value(scores[key], selection_objective, standardization)
    )
    selection_rank = {key: rank for rank, key in enumerate(ranked_by_selection)}
    genome_by_key = {genome.key: genome for genome in genomes}
    for front_index, front in enumerate(fronts):
        for key in front:
            tie_break = 1.0 - selection_rank[key] / max(1, len(selection_rank))  # in (0, 1]
            genome_by_key[key].fitness = -float(front_index) + 0.99 * tie_break


def is_structurally_new(genome, seed_signatures: Iterable[Tuple]) -> bool:
    """Whether the structure of ``genome`` differs from that of every seed rule (``structure_signature``).

    The signature ignores node keys, constants, nodes that only pass one value on, inputs that are zero at
    every step and every part of the rule that cannot reach the parameter update. It compares graphs, not
    functions, so it cannot be complete: a maximum or minimum over one input, a clamp of a value that never
    leaves [-1, 1] or two paths that together give one coefficient make a rule "new" although it computes what
    a seed rule computes. Deciding by function (no seed structure with refitted constants reproduces the
    rule's updates on probe inputs) would be more robust.
    """
    return structure_signature(genome) not in set(seed_signatures)


# --------------------------------------------------------------------------------------------------
# Budgets
# --------------------------------------------------------------------------------------------------
class SearchBudget:
    """Scores the genomes of one search on a shared evaluator and counts the rules that the search has run.

    A rule run is a genome whose content key (``rule_content_key``) this search has not scored before, whether
    or not another search on the same evaluator scored it already: ``rules_run`` is the count that an
    evaluator of the search's own would give, so it does not depend on the order of the searches.
    ``rules_run_on_the_shared_evaluator`` counts the rules that the evaluator actually ran for this search.
    """

    def __init__(self, evaluator, rule_budget: int) -> None:
        if rule_budget < 0:
            raise ValueError(f"a budget is a number of rules, at least 0, not {rule_budget}")
        self.evaluator = evaluator
        self.rule_budget = int(rule_budget)
        self.scored_content_keys: set = set()
        self.scoring_requests = 0
        self.rules_run_on_the_shared_evaluator = 0

    @property
    def rules_run(self) -> int:
        return len(self.scored_content_keys)

    @property
    def remaining_rules(self) -> int:
        return self.rule_budget - self.rules_run

    def score_within_budget(self, genomes: Sequence) -> List[Optional[RuleScore]]:
        """Score the genomes in order while the budget lasts; a genome that would need a rule beyond the budget
        gets None. A genome whose rule the search has run before costs nothing, even after the budget is used."""
        content_keys = [rule_content_key(genome) for genome in genomes]
        new_content_keys: set = set()
        affordable_positions: List[int] = []
        for position, content_key in enumerate(content_keys):
            if content_key in self.scored_content_keys or content_key in new_content_keys:
                affordable_positions.append(position)
            elif self.rules_run + len(new_content_keys) < self.rule_budget:
                new_content_keys.add(content_key)
                affordable_positions.append(position)
        evaluator_rules_run_before = self.evaluator.rules_run
        affordable_scores = self.evaluator.score_many([genomes[position] for position in affordable_positions])
        self.rules_run_on_the_shared_evaluator += self.evaluator.rules_run - evaluator_rules_run_before
        self.scored_content_keys |= new_content_keys
        self.scoring_requests += len(affordable_positions)
        scores: List[Optional[RuleScore]] = [None] * len(genomes)
        for position, score in zip(affordable_positions, affordable_scores):
            scores[position] = score
        return scores


def rule_quota_by_seed_rule(rules_per_search: int) -> Dict[str, int]:
    """The share of a random search's budget that each seed rule gets: equal shares, the remainder going to
    the first seed rules of ``SEED_RULES``."""
    base_quota, remainder = divmod(int(rules_per_search), len(SEED_RULES))
    return {name: base_quota + (1 if index < remainder else 0) for index, name in enumerate(SEED_RULES)}


# --------------------------------------------------------------------------------------------------
# Candidates for selection
# --------------------------------------------------------------------------------------------------
class ScoredRule(NamedTuple):
    """A rule with its score on the problems of the search that produced it and its place in that search."""

    selection_value: float
    order_of_appearance: int
    genome: object
    score: RuleScore

    def ranking_key(self) -> Tuple[float, int]:
        """Lower selection value first; of two equal values, the rule that appeared first."""
        return self.selection_value, self.order_of_appearance


def per_problem_score_vector(score: RuleScore) -> Tuple:
    """The per-problem values of all score fields, with None for an undefined value, as a hashable tuple."""
    return tuple(
        tuple(None if math.isnan(value) else float(value) for value in getattr(score, f"per_problem_{field_name}"))
        for field_name in SCORE_FIELDS
    )


@dataclass
class _PoolEntry:
    scored_rule: ScoredRule
    complexity: int
    score_vector: Tuple


class CandidatePool:
    """The rules that a method hands over to selection.

    ``add`` keeps, for every structure (``structure_signature``), the best ``candidate_count`` rules by
    selection value (ties: the rule that appeared first); a rule whose per-problem scores equal those of a
    rule kept for its structure is not kept twice, and of the two the one of lower complexity stays. ``best``
    returns up to ``candidate_count`` rules taken in rounds: the best rule of every structure in the order of
    the structures' best values, then the second best of every structure and so on, leaving out a rule whose
    per-problem scores equal those of a rule taken before. A method with a single structure therefore hands
    over its best rules, and a method with many structures one rule per structure. ``prune`` keeps the
    ``2 * candidate_count`` structures with the best values, to bound the memory of a long search; it can
    change what ``best`` returns only when more than ``candidate_count`` of the kept structures have a best
    rule whose per-problem scores equal those of the best rule of a better structure.
    """

    def __init__(self, candidate_count: int) -> None:
        if candidate_count < 1:
            raise ValueError(f"a method hands over at least 1 candidate, not {candidate_count}")
        self.candidate_count = int(candidate_count)
        self._entries_by_structure: Dict[Tuple, List[_PoolEntry]] = {}
        self._appearance_counter = itertools.count()

    def add(self, genome, score: RuleScore, value: float, order_of_appearance: Optional[int] = None) -> None:
        order = next(self._appearance_counter) if order_of_appearance is None else order_of_appearance
        entry = _PoolEntry(
            ScoredRule(float(value), order, copy.deepcopy(genome), score),
            rule_complexity(genome),
            per_problem_score_vector(score),
        )
        entries_of_structure = self._entries_by_structure.setdefault(structure_signature(genome), [])
        for index, kept_entry in enumerate(entries_of_structure):
            if kept_entry.score_vector == entry.score_vector:
                if entry.complexity < kept_entry.complexity:
                    entries_of_structure[index] = _PoolEntry(
                        kept_entry.scored_rule._replace(genome=entry.scored_rule.genome, score=score),
                        entry.complexity,
                        entry.score_vector,
                    )
                return
        entries_of_structure.append(entry)
        entries_of_structure.sort(key=lambda kept_entry: kept_entry.scored_rule.ranking_key())
        del entries_of_structure[self.candidate_count :]

    @property
    def structure_count(self) -> int:
        """The number of structures of which the pool holds rules."""
        return len(self._entries_by_structure)

    def _structures_best_first(self) -> List[Tuple]:
        return sorted(
            self._entries_by_structure,
            key=lambda structure: self._entries_by_structure[structure][0].scored_rule.ranking_key(),
        )

    def prune(self) -> None:
        kept_structures = self._structures_best_first()[: 2 * self.candidate_count]
        self._entries_by_structure = {structure: self._entries_by_structure[structure] for structure in kept_structures}

    def best(self) -> List[ScoredRule]:
        structures = self._structures_best_first()
        taken: List[ScoredRule] = []
        taken_score_vectors: set = set()
        for round_index in range(self.candidate_count):
            for structure in structures:
                entries_of_structure = self._entries_by_structure[structure]
                if (
                    round_index >= len(entries_of_structure)
                    or entries_of_structure[round_index].score_vector in taken_score_vectors
                ):
                    continue
                taken.append(entries_of_structure[round_index].scored_rule)
                taken_score_vectors.add(entries_of_structure[round_index].score_vector)
                if len(taken) == self.candidate_count:
                    return taken
        return taken


def hand_over_candidates(scored_rules: Sequence[ScoredRule], candidate_count: int) -> List[ScoredRule]:
    """The candidates that a grid or a random search hands over: ``CandidatePool.best`` over its valid rules,
    or over all its rules when none is valid (a seed rule always has a rule to compare)."""
    valid_rules = [scored_rule for scored_rule in scored_rules if scored_rule.score.valid]
    pool = CandidatePool(candidate_count)
    for scored_rule in valid_rules or scored_rules:
        pool.add(scored_rule.genome, scored_rule.score, scored_rule.selection_value, scored_rule.order_of_appearance)
    return pool.best()


def best_valid_or_best(scored_rules: Sequence[ScoredRule]) -> ScoredRule:
    """The rule with the lowest selection value among the valid ones, or among all when none is valid; ties go
    to the rule that appeared first."""
    if not scored_rules:
        raise ValueError("no rule to choose from")
    valid_rules = [scored_rule for scored_rule in scored_rules if scored_rule.score.valid]
    return min(valid_rules or scored_rules, key=ScoredRule.ranking_key)


# --------------------------------------------------------------------------------------------------
# Tuning the seed rules
# --------------------------------------------------------------------------------------------------
@dataclass
class SeedTuning:
    """Result of ``tune_seeds``."""

    # name -> the seed rule at its best learning-rate factor on the tuning problems
    tuned_seeds: Dict[str, UpdateRuleGenome]
    # name -> the candidates that the seed rule's grid hands over to selection, best first
    candidates: Dict[str, List[UpdateRuleGenome]]
    # name -> the tuning record of the seed rule
    tuning_record_by_seed_rule: Dict[str, Dict]
    standardization: FamilyStandardization
    rules_run: int = 0
    # name -> the scored rules whose genomes are the candidates, in their order (hand_over_candidates)
    handed_over: Dict[str, List[ScoredRule]] = field(default_factory=dict)


def _family_mean(score: RuleScore, family: str, field_name: str) -> float:
    if family not in score.family_means:
        return LOG_RATIO_CAP
    return score.family_means[family][field_name]


def _grid_ends_holding_a_family_optimum(
    score_by_factor: Dict[float, RuleScore], families: Sequence[str], field_name: str
) -> set:
    """Which ends ("smallest", "largest") of a seed rule's factor grid are the best factor of some family."""
    ends = set()
    smallest_factor, largest_factor = min(score_by_factor), max(score_by_factor)
    for family in families:
        best_factor = min(
            sorted(score_by_factor), key=lambda factor: _family_mean(score_by_factor[factor], family, field_name)
        )
        if best_factor == smallest_factor:
            ends.add("smallest")
        if best_factor == largest_factor:
            ends.add("largest")
    return ends


def _standardization_from_seed_scores(
    score_by_seed_and_factor: Dict[str, Dict[float, RuleScore]], families: Sequence[str]
) -> FamilyStandardization:
    """Center and scale per family and score field: mean and standard deviation (ddof 1), over the seed rules,
    of the family mean each seed rule reaches at the factor that is best for that family and field."""
    center: Dict[str, Dict[str, float]] = {family: {} for family in families}
    scale: Dict[str, Dict[str, float]] = {family: {} for family in families}
    for family in families:
        for field_name in SCORE_FIELDS:
            best_value_per_seed = [
                min(_family_mean(score, family, field_name) for score in score_by_factor.values())
                for score_by_factor in score_by_seed_and_factor.values()
            ]
            if any(math.isnan(value) for value in best_value_per_seed):  # the field is not defined here
                center[family][field_name], scale[family][field_name] = float("nan"), float("nan")
            elif len(best_value_per_seed) == 1:
                center[family][field_name], scale[family][field_name] = best_value_per_seed[0], 1.0
            else:
                center[family][field_name] = float(np.mean(best_value_per_seed))
                scale[family][field_name] = float(np.std(best_value_per_seed, ddof=1))
    return FamilyStandardization(center=center, scale=scale)


def tune_seeds(
    genome_config,
    evaluator: RuleEvaluator,
    selection_objective: str = DEFAULT_SELECTION_OBJECTIVE,
    extend_grid: bool = True,
    candidate_count: int = 3,
) -> SeedTuning:
    """Tune the learning rate of every seed rule on the evaluator's problems.

    Every seed rule is scored at every factor of ``LEARNING_RATE_FACTORS``; while the best factor of some
    family is the smallest or the largest factor scored, the next factor of ``SMALLER_LEARNING_RATE_FACTORS``
    or ``LARGER_LEARNING_RATE_FACTORS`` is added. The tuned seed rule is the factor with the lowest selection
    value among the valid ones (among all when none is valid), on the fixed weighting that the same scores
    give. Up to ``candidate_count`` factors are handed over to selection (``hand_over_candidates``).
    """
    seeds = build_seed_genomes(genome_config)
    families = list(problem_indices_by_family(evaluator.problems))
    field_name = SCORE_FIELD_BY_SELECTION_OBJECTIVE[selection_objective]
    score_by_seed_and_factor: Dict[str, Dict[float, RuleScore]] = {name: {} for name in seeds}
    rules_run_before = evaluator.rules_run

    def score_factors(seed_factor_pairs: List[Tuple[str, float]]) -> None:
        genomes = [scale_learning_rate(seeds[name], factor) for name, factor in seed_factor_pairs]
        for (name, factor), score in zip(seed_factor_pairs, evaluator.score_many(genomes)):
            score_by_seed_and_factor[name][factor] = score

    score_factors([(name, factor) for name in seeds for factor in LEARNING_RATE_FACTORS])
    if extend_grid:
        unused_larger_factors = {name: list(LARGER_LEARNING_RATE_FACTORS) for name in seeds}
        unused_smaller_factors = {name: list(SMALLER_LEARNING_RATE_FACTORS) for name in seeds}
        while True:
            requested_pairs: List[Tuple[str, float]] = []
            for name in seeds:
                ends = _grid_ends_holding_a_family_optimum(score_by_seed_and_factor[name], families, field_name)
                if "largest" in ends and unused_larger_factors[name]:
                    requested_pairs.append((name, unused_larger_factors[name].pop(0)))
                if "smallest" in ends and unused_smaller_factors[name]:
                    requested_pairs.append((name, unused_smaller_factors[name].pop(0)))
            if not requested_pairs:
                break
            score_factors(requested_pairs)

    standardization = _standardization_from_seed_scores(score_by_seed_and_factor, families)
    tuned_seeds: Dict[str, UpdateRuleGenome] = {}
    candidates: Dict[str, List[UpdateRuleGenome]] = {}
    handed_over: Dict[str, List[ScoredRule]] = {}
    tuning_record_by_seed_rule: Dict[str, Dict] = {}
    for name, seed in seeds.items():
        score_by_factor = score_by_seed_and_factor[name]
        factors = sorted(score_by_factor)
        value_by_factor = {
            factor: selection_value(score_by_factor[factor], selection_objective, standardization) for factor in factors
        }
        scored_factors = []
        for order, factor in enumerate(factors):
            genome = scale_learning_rate(seed, factor)
            genome.seed_name = name
            genome.learning_rate_factor = factor
            scored_factors.append(ScoredRule(value_by_factor[factor], order, genome, score_by_factor[factor]))
        best_factor = best_valid_or_best(scored_factors).genome.learning_rate_factor
        handed_over[name] = hand_over_candidates(scored_factors, candidate_count)
        candidates[name] = [scored_rule.genome for scored_rule in handed_over[name]]
        tuned_seeds[name] = next(
            scored_rule.genome
            for scored_rule in scored_factors
            if scored_rule.genome.learning_rate_factor == best_factor
        )
        tuning_record_by_seed_rule[name] = {
            "default_learning_rate": SEED_RULES[name][1],
            "best_factor": best_factor,
            "best_factor_is_at_grid_edge": best_factor in (factors[0], factors[-1]),
            "has_valid_factor": any(score.valid for score in score_by_factor.values()),
            "candidate_count_handed_to_selection": len(candidates[name]),
            "selection_value_by_factor": {str(factor): value_by_factor[factor] for factor in factors},
            "family_mean_by_factor": {
                family: {str(factor): _family_mean(score_by_factor[factor], family, field_name) for factor in factors}
                for family in families
            },
            "diverged_problem_count_by_factor": {
                str(factor): score_by_factor[factor].diverged_problem_count for factor in factors
            },
        }
    return SeedTuning(
        tuned_seeds=tuned_seeds,
        candidates=candidates,
        tuning_record_by_seed_rule=tuning_record_by_seed_rule,
        standardization=standardization,
        rules_run=evaluator.rules_run - rules_run_before,
        handed_over=handed_over,
    )


def tune_seed_learning_rates(
    genome_config, problems, steps: int, selection_objective: str = DEFAULT_SELECTION_OBJECTIVE
) -> Tuple[Dict[str, UpdateRuleGenome], Dict]:
    """Return every seed rule at its best learning-rate factor on ``problems`` and the tuning records."""
    with RuleEvaluator(problems, steps) as evaluator:
        seed_tuning = tune_seeds(genome_config, evaluator, selection_objective)
    return seed_tuning.tuned_seeds, seed_tuning.tuning_record_by_seed_rule


# --------------------------------------------------------------------------------------------------
# Random search
# --------------------------------------------------------------------------------------------------
def hyperparameter_positions_in_ranges(seed_name: str, hyperparameters: Dict[str, float]) -> Dict[str, float]:
    """Where each hyperparameter of ``seed_name`` lies in the range a random search draws it from: 0 at the
    lower end, 1 at the upper end, on the logarithmic scale of the draw (of 1 - value for a decay rate)."""
    positions: Dict[str, float] = {}
    for hyperparameter_name, (scale, low, high) in SEED_HYPERPARAMETER_RANGES.get(seed_name, {}).items():
        if hyperparameter_name not in hyperparameters:
            continue
        value = float(hyperparameters[hyperparameter_name])
        drawn_value = 1.0 - value if scale == "one_minus_log" else value
        if drawn_value <= 0.0:
            positions[hyperparameter_name] = float("nan")
            continue
        positions[hyperparameter_name] = (math.log(drawn_value) - math.log(low)) / (math.log(high) - math.log(low))
    return positions


def learning_rate_log10_offset(genome, seed_name: str, grid_tuned_factor: float) -> Optional[float]:
    """log10 of a seed-rule genome's learning rate over the grid-tuned learning rate; None without a record."""
    learning_rate = getattr(genome, "hyperparameters", {}).get("learning_rate")
    if learning_rate is None:
        return None
    return math.log10(float(learning_rate) / (SEED_RULES[seed_name][1] * grid_tuned_factor))


@dataclass
class RandomSearchResult:
    """Result of ``random_search_over_seed_hyperparameters``."""

    # name -> the candidates that the seed rule's random search hands over to selection, best first
    candidates: Dict[str, List[UpdateRuleGenome]]
    # name -> the record of the seed rule's random search
    record_by_seed_rule: Dict[str, Dict]
    budget: int
    rules_run: int
    rules_run_on_the_shared_evaluator: int
    # name -> the scored trials whose genomes are the candidates, in their order (hand_over_candidates)
    handed_over: Dict[str, List[ScoredRule]] = field(default_factory=dict)


def random_search_over_seed_hyperparameters(
    genome_config,
    evaluator: RuleEvaluator,
    seed_tuning: SeedTuning,
    selection_objective: str,
    rules_per_search: int,
    random_seed: int,
    candidate_count: int = 10,
) -> RandomSearchResult:
    """Random search over the learning rate and the other hyperparameters of every seed rule.

    The budget of ``rules_per_search`` rules is divided over the seed rules (``rule_quota_by_seed_rule``). The
    first trial of a seed rule is its grid-tuned version, so the search result is never worse than it on the
    evaluator's problems. In the other trials the learning rate is drawn log-uniformly within
    ``RANDOM_SEARCH_LEARNING_RATE_DECADES`` decades of the grid-tuned value and every other hyperparameter from
    ``SEED_HYPERPARAMETER_RANGES``; a draw that repeats a rule is left out. Each seed rule hands over up to
    ``candidate_count`` trials (``hand_over_candidates``: valid trials, all trials when none is valid).
    """
    random_generator = random.Random(random_seed)
    quota_by_seed_rule = rule_quota_by_seed_rule(rules_per_search)
    trials_by_seed_rule: Dict[str, List[UpdateRuleGenome]] = {}
    draws_by_seed_rule: Dict[str, int] = {}
    for name in SEED_RULES:
        trials: List[UpdateRuleGenome] = []
        seen_content_keys: set = set()
        quota = quota_by_seed_rule[name]
        if quota >= 1:
            grid_tuned = copy.deepcopy(seed_tuning.tuned_seeds[name])
            trials.append(grid_tuned)
            seen_content_keys.add(rule_content_key(grid_tuned))
        grid_tuned_learning_rate = SEED_RULES[name][1] * seed_tuning.tuning_record_by_seed_rule[name]["best_factor"]
        draw_count = 0
        while len(trials) < quota and draw_count < RANDOM_SEARCH_DRAWS_PER_RULE_LIMIT * quota:
            draw_count += 1
            learning_rate = grid_tuned_learning_rate * 10.0 ** random_generator.uniform(
                -RANDOM_SEARCH_LEARNING_RATE_DECADES, RANDOM_SEARCH_LEARNING_RATE_DECADES
            )
            hyperparameters = sample_seed_hyperparameters(name, random_generator)
            trial_genome = build_seed_genomes(
                genome_config, learning_rates={name: learning_rate}, hyperparameters={name: hyperparameters}
            )[name]
            content_key = rule_content_key(trial_genome)
            if content_key in seen_content_keys:
                continue
            seen_content_keys.add(content_key)
            trials.append(trial_genome)
        trials_by_seed_rule[name] = trials
        draws_by_seed_rule[name] = draw_count
    budget = SearchBudget(evaluator, rules_per_search)
    all_trials = [trial for trials in trials_by_seed_rule.values() for trial in trials]
    all_scores = iter(budget.score_within_budget(all_trials))
    candidates: Dict[str, List[UpdateRuleGenome]] = {}
    handed_over: Dict[str, List[ScoredRule]] = {}
    record_by_seed_rule: Dict[str, Dict] = {}
    for name, trials in trials_by_seed_rule.items():
        scored_trials = []
        for trial_index, trial in enumerate(trials):
            score = next(all_scores)
            trial.seed_name = name
            value = selection_value(score, selection_objective, seed_tuning.standardization)
            scored_trials.append(ScoredRule(value, trial_index, trial, score))
        if not scored_trials:
            candidates[name] = []
            handed_over[name] = []
            record_by_seed_rule[name] = {"rules_run": 0, "draw_count": draws_by_seed_rule[name]}
            continue
        best_trial = best_valid_or_best(scored_trials)
        handed_over[name] = hand_over_candidates(scored_trials, candidate_count)
        candidates[name] = [scored_rule.genome for scored_rule in handed_over[name]]
        best_factor = seed_tuning.tuning_record_by_seed_rule[name]["best_factor"]
        record_by_seed_rule[name] = {
            "rules_run": len(scored_trials),
            "draw_count": draws_by_seed_rule[name],
            "valid_trial_count": sum(1 for scored_trial in scored_trials if scored_trial.score.valid),
            "grid_tuned_selection_value": scored_trials[0].selection_value,
            "best_selection_value_on_meta_training": best_trial.selection_value,
            "best_trial_is_the_grid_tuned_seed_rule": best_trial.order_of_appearance == 0,
            "best_hyperparameters_on_meta_training": dict(getattr(best_trial.genome, "hyperparameters", {})),
            "best_learning_rate_log10_offset_from_grid_tuning": learning_rate_log10_offset(
                best_trial.genome, name, best_factor
            ),
            "best_hyperparameter_positions_in_ranges": hyperparameter_positions_in_ranges(
                name, getattr(best_trial.genome, "hyperparameters", {})
            ),
            "candidate_count_handed_to_selection": len(candidates[name]),
        }
    return RandomSearchResult(
        candidates=candidates,
        record_by_seed_rule=record_by_seed_rule,
        budget=int(rules_per_search),
        rules_run=budget.rules_run,
        rules_run_on_the_shared_evaluator=budget.rules_run_on_the_shared_evaluator,
        handed_over=handed_over,
    )


# --------------------------------------------------------------------------------------------------
# Evolution
# --------------------------------------------------------------------------------------------------
class GenerationRecorder:
    """Keeps a record of every generation: the genomes scored and the rules run, how many genomes are valid
    and how many of those have a structure that is not a seed rule's, the species sizes and the scores of the
    rule with the lowest selection value."""

    def __init__(
        self,
        seed_signatures: set,
        selection_objective: str = DEFAULT_SELECTION_OBJECTIVE,
        standardization: Optional[FamilyStandardization] = None,
    ):
        self.history: List[Dict] = []
        self.seed_signatures = seed_signatures
        self.selection_objective = selection_objective
        self.standardization = standardization

    def record(
        self,
        generation: int,
        genomes: Sequence,
        scores: Sequence[Optional[RuleScore]],
        species_sizes: Sequence[int],
        new_rules_run: int,
        rules_run_so_far: int,
    ) -> None:
        scored = [(genome, score) for genome, score in zip(genomes, scores) if score is not None]
        valid_genomes = [(genome, score) for genome, score in scored if score.valid]
        best_valid_genome, best_score = (
            min(
                valid_genomes,
                key=lambda pair: selection_value(pair[1], self.selection_objective, self.standardization),
            )
            if valid_genomes
            else (None, None)
        )
        self.history.append(
            {
                "generation": generation,
                "population_size": len(genomes),
                "scored_genome_count": len(scored),
                "unscored_genome_count": len(genomes) - len(scored),
                "new_rule_count": new_rules_run,
                "rules_run_so_far": rules_run_so_far,
                "valid_genome_count": len(valid_genomes),
                "structurally_new_valid_genome_count": sum(
                    1 for genome, _ in valid_genomes if is_structurally_new(genome, self.seed_signatures)
                ),
                "species_sizes": sorted((int(size) for size in species_sizes), reverse=True),
                "best_selection_value": (
                    selection_value(best_score, self.selection_objective, self.standardization)
                    if best_score is not None
                    else None
                ),
                "best_final_validation_log_ratio": (
                    best_score.final_validation_log_ratio if best_score is not None else None
                ),
                "best_training_area_log_ratio": best_score.training_area_log_ratio if best_score is not None else None,
                "best_validation_area_log_ratio": (
                    best_score.validation_area_log_ratio if best_score is not None else None
                ),
                "best_complexity": rule_complexity(best_valid_genome) if best_valid_genome is not None else None,
            }
        )


@dataclass
class EvolutionResult:
    """Result of ``evolve``. ``candidates`` are the rules handed over to selection, best first, as (genome,
    score on the evolution's problems) (``CandidatePool.best``); ``best_genome`` is the first of them.
    ``handed_over`` holds the scored rules of ``CandidatePool.best`` that give these pairs, in their order."""

    best_genome: Optional[UpdateRuleGenome]
    best_score: Optional[RuleScore]
    history: List[Dict]
    candidates: List[Tuple[UpdateRuleGenome, RuleScore]]
    budget: int = 0
    rules_run: int = 0
    rules_run_on_the_shared_evaluator: int = 0
    scoring_requests: int = 0
    budget_reached: bool = False
    generations: int = 0
    handed_over: List[ScoredRule] = field(default_factory=list)


def largest_generation_count_for(rules_per_search: int, population_size: int) -> int:
    """The generation after which an evolution stops even when its budget is not used up."""
    return GENERATION_LIMIT_FACTOR * max(1, math.ceil(rules_per_search / population_size))


def evolve(
    config,
    tuned_seeds: Dict[str, UpdateRuleGenome],
    evaluator,
    rules_per_search: int,
    selection_objective: str = DEFAULT_SELECTION_OBJECTIVE,
    standardization: Optional[FamilyStandardization] = None,
    candidate_count: int = 10,
    largest_generation_count: Optional[int] = None,
) -> EvolutionResult:
    """Run NEAT from the tuned seed rules until ``rules_per_search`` rules are run (``SearchBudget``).

    The first generation holds every tuned seed rule once without a change and fills the rest of the population
    with children one change away from them: a child that a mutation leaves equal to its seed rule is mutated
    again, up to ``FIRST_GENERATION_MUTATION_ATTEMPTS`` times (one call of ``UpdateRuleGenome.mutate`` leaves
    a rule of one connection unchanged with probability of about 0.6 at the configured rates, and of about 0.8
    in a search over constants). In the generation in which the budget runs out, genomes are
    scored in order while it lasts and the others get ``INVALID_FITNESS``. The evolution also stops after
    ``largest_generation_count`` generations (default ``largest_generation_count_for``). The valid rules of all
    generations go into a ``CandidatePool``, whose ``best`` rules are handed over to selection.
    """
    seed_list = list(tuned_seeds.values())
    if config.pop_size < len(seed_list):
        raise ValueError(
            f"the population of {config.pop_size} genomes cannot hold each of the {len(seed_list)} seed rules once"
        )
    if largest_generation_count is None:
        largest_generation_count = largest_generation_count_for(rules_per_search, config.pop_size)
    # New hidden nodes must not reuse a key of any seed rule, whichever config object built the seed rules.
    largest_seed_node_key = max(max(genome.nodes) for genome in seed_list)
    config.genome_config.node_indexer = itertools.count(largest_seed_node_key + 1)

    population = neat.Population(config)
    next_key = max(population.population) + 1
    initial_population = {}
    for index in range(config.pop_size):
        genome = copy.deepcopy(seed_list[index % len(seed_list)])
        genome.key = next_key + index
        genome.fitness = None
        if index >= len(seed_list):  # every seed rule is present once unchanged; the rest start one change away
            seed_content_key = rule_content_key(genome)
            for _ in range(FIRST_GENERATION_MUTATION_ATTEMPTS):
                genome.mutate(config.genome_config)
                if rule_content_key(genome) != seed_content_key:
                    break
        initial_population[genome.key] = genome
    population.population = initial_population
    population.reproduction.genome_indexer = iter(range(next_key + config.pop_size, 10**9))
    population.species.speciate(config, population.population, population.generation)

    budget = SearchBudget(evaluator, rules_per_search)
    recorder = GenerationRecorder(
        {structure_signature(seed) for seed in seed_list}, selection_objective, standardization
    )
    pool = CandidatePool(candidate_count)

    def evaluate_population(genome_pairs, neat_config):
        genomes = [genome for _, genome in genome_pairs]
        rules_run_before = budget.rules_run
        scores = budget.score_within_budget(genomes)
        scored_genomes = [genome for genome, score in zip(genomes, scores) if score is not None]
        score_by_key = {genome.key: score for genome, score in zip(genomes, scores) if score is not None}
        for genome, score in zip(genomes, scores):
            if score is None:
                genome.fitness = INVALID_FITNESS
        assign_pareto_fitness(scored_genomes, score_by_key, selection_objective, standardization)
        for genome in scored_genomes:
            score = score_by_key[genome.key]
            if score.valid:
                pool.add(genome, score, selection_value(score, selection_objective, standardization))
        pool.prune()
        species_sizes = [len(species.members) for species in population.species.species.values()]
        recorder.record(
            population.generation,
            genomes,
            scores,
            species_sizes,
            budget.rules_run - rules_run_before,
            budget.rules_run,
        )
        latest_generation_record = recorder.history[-1]
        logger.info(
            "generation %d: %d new rules (%d of %d), valid %d/%d, structurally new %d, species %s, best %s %s",
            latest_generation_record["generation"],
            latest_generation_record["new_rule_count"],
            budget.rules_run,
            budget.rule_budget,
            latest_generation_record["valid_genome_count"],
            latest_generation_record["scored_genome_count"],
            latest_generation_record["structurally_new_valid_genome_count"],
            latest_generation_record["species_sizes"],
            selection_objective,
            (
                f"{latest_generation_record['best_selection_value']:.4f}"
                if latest_generation_record["best_selection_value"] is not None
                else "none"
            ),
        )

    while budget.remaining_rules > 0 and len(recorder.history) < largest_generation_count:
        population.run(evaluate_population, 1)
    handed_over = pool.best()
    candidates = [(scored_rule.genome, scored_rule.score) for scored_rule in handed_over]
    best_genome, best_score = candidates[0] if candidates else (None, None)
    return EvolutionResult(
        best_genome=best_genome,
        best_score=best_score,
        history=recorder.history,
        candidates=candidates,
        budget=int(rules_per_search),
        rules_run=budget.rules_run,
        rules_run_on_the_shared_evaluator=budget.rules_run_on_the_shared_evaluator,
        scoring_requests=budget.scoring_requests,
        budget_reached=budget.remaining_rules == 0,
        generations=len(recorder.history),
        handed_over=handed_over,
    )


# --------------------------------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------------------------------
def select_on_problems(
    candidates: Sequence,
    evaluator,
    selection_objective: str = DEFAULT_SELECTION_OBJECTIVE,
    standardization: Optional[FamilyStandardization] = None,
) -> Tuple[object, Dict]:
    """Return the candidate with the lowest selection value on the evaluator's problems among those valid
    there, and a record of the selection.

    ``candidates`` are ordered best first by the method that handed them over. When no candidate is valid on
    the evaluator's problems the first candidate is returned, ``no_candidate_valid`` is true and a warning is
    logged. Ties go to the earlier candidate.
    """
    selected, record, _ = select_on_problems_with_scores(candidates, evaluator, selection_objective, standardization)
    return selected, record


def select_on_problems_with_scores(
    candidates: Sequence,
    evaluator,
    selection_objective: str = DEFAULT_SELECTION_OBJECTIVE,
    standardization: Optional[FamilyStandardization] = None,
) -> Tuple[object, Dict, List[RuleScore]]:
    """``select_on_problems``, which also returns the scores of the candidates on the evaluator's problems, in the
    order of the candidates: the scores of the one ``score_many`` call that the selection makes."""
    if not candidates:
        raise ValueError("no candidate to select from")
    scores = evaluator.score_many(list(candidates))
    values = [selection_value(score, selection_objective, standardization) for score in scores]
    valid_flags = [bool(score.valid) for score in scores]
    valid_indices = [index for index, valid in enumerate(valid_flags) if valid]
    selected_index = min(valid_indices, key=lambda index: (values[index], index)) if valid_indices else 0
    record = {
        "candidate_count": len(candidates),
        "distinct_structure_count": len({structure_signature(candidate) for candidate in candidates}),
        "distinct_score_count_on_selection_problems": len({per_problem_score_vector(score) for score in scores}),
        "selection_values": values,
        "valid_on_selection_problems": valid_flags,
        "valid_candidate_count": len(valid_indices),
        "no_candidate_valid": not valid_indices,
        "selected_candidate_index": selected_index,
        "selected_selection_value": values[selected_index],
    }
    if not valid_indices:
        logger.warning("no candidate of %d is valid on the selection problems; the first is kept", len(candidates))
    return candidates[selected_index], record, scores


def tuned_seed_rule_names() -> List[str]:
    """The names of the grid-tuned seed rules and of their random searches, in this order."""
    return list(SEED_RULES) + [name + RANDOM_SEARCH_SUFFIX for name in SEED_RULES]


def resolve_best_tuned_seed(selection_records: Dict[str, Dict]) -> Dict:
    """The comparator "best tuned seed rule" of the primary analysis.

    Among the grid-tuned seed rules and the results of their random searches (``tuned_seed_rule_names``), the
    rule whose selected candidate has the lowest selection value on the selection problems among those whose
    selected candidate is valid there, or among all when none is; ties go to the rule named first.
    """
    rule_names = [name for name in tuned_seed_rule_names() if name in selection_records]
    if not rule_names:
        raise ValueError("no tuned seed rule was selected")

    def selected_is_valid(name: str) -> bool:
        record = selection_records[name]
        return bool(record["valid_on_selection_problems"][record["selected_candidate_index"]])

    valid_rule_names = [name for name in rule_names if selected_is_valid(name)]
    best_rule_name = min(
        valid_rule_names or rule_names,
        key=lambda name: (selection_records[name]["selected_selection_value"], rule_names.index(name)),
    )
    return {
        "rule": best_rule_name,
        "selection_value": selection_records[best_rule_name]["selected_selection_value"],
        "valid_on_selection_problems": best_rule_name in valid_rule_names,
        "rules_considered": rule_names,
        "valid_rules": valid_rule_names,
    }


def _failure_counts(score: RuleScore, problem_indices: Sequence[int]) -> Dict[str, int]:
    """Problems that diverged and problems that end above their initial validation loss (a diverged problem
    counts as both)."""
    return {
        "problem_count": len(problem_indices),
        "diverged_problem_count": int(sum(bool(score.per_problem_diverged[index]) for index in problem_indices)),
        "problem_count_ending_above_initial_validation_loss": int(
            sum(score.per_problem_final_validation_log_ratio[index] > 0.0 for index in problem_indices)
        ),
    }


def check_rules_at_horizon(
    rules: Dict[str, object],
    problems: Sequence[EvaluationProblem],
    steps: int,
    worker_count: int = 1,
    scoring_path: str = DEFAULT_SCORING_PATH,
) -> Dict:
    """Score every rule on ``problems`` at ``steps`` steps and report in which families it is valid.

    Each family is scored on its own, so ``valid_by_family[family]`` is the validity of ``score_rule`` on the
    problems of that family; ``valid`` holds when the rule is valid in every family, which is its validity on
    all of ``problems``. ``by_family`` gives the failure counts (empty for a rule whose graph could not be
    run). ``rules_not_valid`` lists the rules not valid in some family and ``rules_not_valid_by_family`` the
    rules not valid in each family.
    """
    names = list(rules)
    problems_by_family: Dict[str, List[EvaluationProblem]] = {}
    for problem in problems:
        problems_by_family.setdefault(problem.family, []).append(problem)
    scores_by_family: Dict[str, Dict[str, RuleScore]] = {}
    for family, family_problems in problems_by_family.items():
        with RuleEvaluator(family_problems, steps, worker_count, scoring_path) as evaluator:
            scores_by_family[family] = dict(zip(names, evaluator.score_many([rules[name] for name in names])))
    record_by_rule: Dict[str, Dict] = {}
    for name in names:
        valid_by_family = {family: bool(scores[name].valid) for family, scores in scores_by_family.items()}
        by_family = {
            family: _failure_counts(scores[name], range(len(problems_by_family[family])))
            for family, scores in scores_by_family.items()
            if scores[name].per_problem_final_validation_log_ratio
        }
        record_by_rule[name] = {
            "valid": all(valid_by_family.values()),
            "valid_by_family": valid_by_family,
            "by_family": by_family,
        }
    return {
        "steps": steps,
        "families": list(problems_by_family),
        "rules": record_by_rule,
        "rules_not_valid": [name for name in names if not record_by_rule[name]["valid"]],
        "rules_not_valid_by_family": {
            family: [name for name in names if not record_by_rule[name]["valid_by_family"][family]]
            for family in problems_by_family
        },
    }


# --------------------------------------------------------------------------------------------------
# Comparison on held-out problems
# --------------------------------------------------------------------------------------------------
def _has_missing_value(values: Sequence[float]) -> bool:
    return any(math.isnan(value) for value in values)


def _ends_above_initial(values: Sequence[float]) -> List[bool]:
    return [value > 0.0 for value in values]


def compare_on_held_out(
    rules: Dict[str, object],
    problems: Sequence[EvaluationProblem],
    steps: int,
    candidate_names: Sequence[str] = (PRIMARY_CANDIDATE,),
    tuned_seed_names: Optional[Sequence[str]] = None,
    claim_families: Optional[Sequence[str]] = None,
    worker_count: int = 1,
    rules_reported_separately_by_family: Optional[Dict[str, Sequence[str]]] = None,
    scoring_path: str = DEFAULT_SCORING_PATH,
) -> Dict:
    """Score every named rule on ``problems`` and compare each candidate with every other rule, family by family.

    ``rules_reported_separately_by_family`` maps a family to the rules that were not valid in a check made
    before any held-out problem was scored at this horizon. In that family a test of such a rule, as
    candidate or as other rule, goes to ``tests_reported_separately`` instead of ``tests``: it enters no claim
    and no Holm family of ``tests``. A candidate that is reported separately in a family of ``claim_families``
    makes no claim; ``claims_not_made[candidate]`` says why.

    The result has these parts.

    ``rules[name]``: ``complexity``, ``update_scale`` and, per family, ``problem_count``,
    ``diverged_problem_count``, ``problem_count_ending_above_initial_validation_loss`` (a diverged problem
    counts as both), ``median`` and
    ``mean_depends_on_cap`` by score field (None where a field is not defined); a rule whose graph could not
    be run has ``could_not_be_scored``.

    ``tests[candidate][family][score field][other rule]``: ``compare_candidate_with_baseline`` of the candidate
    and the other rule on the problems of the family, with the discordant counts
    ``discordant_count_candidate_ends_above_initial`` and ``discordant_count_other_ends_above_initial``.
    A field that is not defined on every problem of the family (the final training loss of a streaming
    family) is not tested there. ``add_holm_adjustment`` adds the Holm-adjusted p-values.

    ``tests_reported_separately[candidate][family][score field][other rule]``: the same, for the tests in
    which the candidate or the other rule is reported separately in the family; levels without a test are left
    out. ``claims_not_made[candidate]``: why a candidate makes no claim over families, for the candidates that
    are reported separately in a claim family.

    ``claims_over_families[candidate][score field][other rule]``: the intersection-union claim that the
    candidate is lower than the other rule in every family of ``claim_families`` (default: every family of
    ``problems``): ``one_sided_p_candidate_lower_by_family``, ``intersection_union_p_value`` and
    ``hodges_lehmann_estimate_below_zero_in_every_family`` (the Hodges-Lehmann estimate is below zero in
    every family). A claim is made only where the field is tested in every family of ``claim_families``.

    ``every_tuned_seed[candidate][score field]``: the intersection-union claim that the candidate is lower than
    every rule of ``tuned_seed_names`` (default: every rule that is not a candidate) in every family of
    ``claim_families``: ``tuned_seeds``, ``families``, ``intersection_union_p_value`` (the largest one-sided p
    over those rules and families) and ``hodges_lehmann_estimate_below_zero_against_every_tuned_seed_in_every_family``
    (the Hodges-Lehmann estimate is below zero against each of those rules in every family).

    A Hodges-Lehmann estimate below zero says that the pseudo-median of the differences is below zero, not that
    the candidate is lower on most problems; ``share_of_problems_candidate_lower`` of each test says that.

    ``per_problem_log_ratios[name][score field]`` and ``per_problem_diverged[name]``: the values behind every
    test, in the order of ``problem_families``; ``families`` lists the families in order of first appearance.
    """
    names = list(rules)
    with RuleEvaluator(problems, steps, worker_count, scoring_path) as evaluator:
        scores = dict(zip(names, evaluator.score_many([rules[name] for name in names])))
    indices_by_family = problem_indices_by_family(problems)
    families = list(indices_by_family)
    claim_families = list(families if claim_families is None else claim_families)
    unknown_claim_families = sorted(set(claim_families) - set(families))
    if unknown_claim_families:
        raise ValueError(f"claims over families without problems here: {unknown_claim_families}")
    scored_names = [name for name in names if scores[name].per_problem_final_validation_log_ratio]
    present_candidates = [name for name in candidate_names if name in scored_names]
    if tuned_seed_names is None:
        tuned_seed_names = [name for name in scored_names if name not in candidate_names]
    tuned_seed_names = [name for name in tuned_seed_names if name in scored_names]

    rule_table: Dict[str, Dict] = {}
    for name in names:
        score = scores[name]
        rule_row: Dict = {"complexity": rule_complexity(rules[name]), "update_scale": update_scale_of(rules[name])}
        if name not in scored_names:  # the graph could not be run
            rule_row["could_not_be_scored"] = True
            rule_table[name] = rule_row
            continue
        rule_row["by_family"] = {}
        for family, problem_indices in indices_by_family.items():
            family_row: Dict = _failure_counts(score, problem_indices)
            family_row["median"], family_row["mean_depends_on_cap"] = {}, {}
            for field_name in SCORE_FIELDS:
                values = [getattr(score, f"per_problem_{field_name}")[index] for index in problem_indices]
                defined_values = [value for value in values if not math.isnan(value)]
                family_row["median"][field_name] = float(np.median(defined_values)) if defined_values else None
                family_row["mean_depends_on_cap"][field_name] = (
                    float(np.mean(defined_values)) if defined_values else None
                )
            rule_row["by_family"][family] = family_row
        rule_table[name] = rule_row

    def family_values(name: str, field_name: str, family: str) -> List[float]:
        all_values = getattr(scores[name], f"per_problem_{field_name}")
        return [all_values[index] for index in indices_by_family[family]]

    reported_separately_by_family = {
        family: set(rule_names) for family, rule_names in (rules_reported_separately_by_family or {}).items()
    }
    tests: Dict[str, Dict] = {}
    tests_reported_separately: Dict[str, Dict] = {}
    claims_not_made: Dict[str, str] = {}
    claims_over_families: Dict[str, Dict] = {}
    every_tuned_seed: Dict[str, Dict] = {}
    for candidate_name in present_candidates:
        tests[candidate_name] = {family: {} for family in families}
        for family in families:
            reported_separately = reported_separately_by_family.get(family, set())
            for field_name in SCORE_FIELDS:
                candidate_values = family_values(candidate_name, field_name, family)
                if _has_missing_value(candidate_values):
                    continue
                candidate_final_values = family_values(candidate_name, "final_validation_log_ratio", family)
                tests_of_field: Dict[str, Dict] = {}
                separate_tests_of_field: Dict[str, Dict] = {}
                for other_name in scored_names:
                    if other_name == candidate_name:
                        continue
                    other_values = family_values(other_name, field_name, family)
                    if _has_missing_value(other_values):
                        continue
                    test = compare_candidate_with_baseline(candidate_values, other_values)
                    candidate_above = _ends_above_initial(candidate_final_values)
                    other_above = _ends_above_initial(family_values(other_name, "final_validation_log_ratio", family))
                    test["discordant_count_candidate_ends_above_initial"] = sum(
                        1 for first, second in zip(candidate_above, other_above) if first and not second
                    )
                    test["discordant_count_other_ends_above_initial"] = sum(
                        1 for first, second in zip(candidate_above, other_above) if second and not first
                    )
                    if candidate_name in reported_separately or other_name in reported_separately:
                        separate_tests_of_field[other_name] = test
                    else:
                        tests_of_field[other_name] = test
                if candidate_name not in reported_separately:
                    tests[candidate_name][family][field_name] = tests_of_field
                if separate_tests_of_field:
                    tests_reported_separately.setdefault(candidate_name, {}).setdefault(family, {})[
                        field_name
                    ] = separate_tests_of_field

        claims_over_families[candidate_name] = {}
        every_tuned_seed[candidate_name] = {}
        families_reported_separately = [
            family for family in claim_families if candidate_name in reported_separately_by_family.get(family, set())
        ]
        if families_reported_separately:
            claims_not_made[candidate_name] = (
                f"{candidate_name} was not valid in the check before held-out scoring in"
                f" {', '.join(families_reported_separately)}; its tests there are reported separately"
            )
            continue
        for field_name in SCORE_FIELDS:
            if not claim_families or any(field_name not in tests[candidate_name][family] for family in claim_families):
                continue
            claims_of_field: Dict[str, Dict] = {}
            for other_name in scored_names:
                if other_name == candidate_name or any(
                    other_name not in tests[candidate_name][family][field_name] for family in claim_families
                ):
                    continue
                family_tests = {
                    family: tests[candidate_name][family][field_name][other_name] for family in claim_families
                }
                p_value_by_family = {
                    family: test["signed_rank_test"]["one_sided_p_candidate_lower"]
                    for family, test in family_tests.items()
                }
                claims_of_field[other_name] = {
                    "one_sided_p_candidate_lower_by_family": p_value_by_family,
                    "intersection_union_p_value": intersection_union_p_value(list(p_value_by_family.values())),
                    "hodges_lehmann_estimate_below_zero_in_every_family": all(
                        test["hodges_lehmann"]["estimate"] is not None and test["hodges_lehmann"]["estimate"] < 0.0
                        for test in family_tests.values()
                    ),
                }
            claims_over_families[candidate_name][field_name] = claims_of_field
            baselines_of_claim = [name for name in tuned_seed_names if name in claims_of_field]
            if baselines_of_claim:
                every_tuned_seed[candidate_name][field_name] = {
                    "tuned_seeds": baselines_of_claim,
                    "families": claim_families,
                    "intersection_union_p_value": intersection_union_p_value(
                        [claims_of_field[name]["intersection_union_p_value"] for name in baselines_of_claim]
                    ),
                    "hodges_lehmann_estimate_below_zero_against_every_tuned_seed_in_every_family": all(
                        claims_of_field[name]["hodges_lehmann_estimate_below_zero_in_every_family"]
                        for name in baselines_of_claim
                    ),
                }
    return {
        "steps": steps,
        "families": families,
        "claim_families": claim_families,
        "problem_families": [problem.family for problem in problems],
        "rules": rule_table,
        "tests": tests,
        "tests_reported_separately": tests_reported_separately,
        "claims_not_made": claims_not_made,
        "claims_over_families": claims_over_families,
        "every_tuned_seed": every_tuned_seed,
        "per_problem_log_ratios": {
            name: {field_name: list(getattr(scores[name], f"per_problem_{field_name}")) for field_name in SCORE_FIELDS}
            for name in scored_names
        },
        "per_problem_diverged": {
            name: [bool(flag) for flag in scores[name].per_problem_diverged] for name in scored_names
        },
    }


def add_holm_adjustment(comparisons: Sequence[Dict]) -> int:
    """Add ``holm_adjusted_one_sided_p_candidate_lower`` and ``holm_family_size`` to every test of the given
    comparisons; return the largest family size.

    One family is ``tests[candidate][family][score field]`` of one comparison: the one-sided p-values (the
    candidate is lower) of one candidate against every other rule on the problems of one family in one score
    field. ``tests_reported_separately[candidate][family][score field]`` is a family of its own. These are
    secondary tests; the primary analysis has its own adjustment (``primary_analysis_result``).
    """
    largest_family_size = 0
    for comparison in comparisons:
        for key in ("tests", "tests_reported_separately"):
            for candidate_tests in comparison[key].values():
                for family_tests in candidate_tests.values():
                    for tests_of_field in family_tests.values():
                        tests_of_one_holm_family = list(tests_of_field.values())
                        adjusted_p_values = holm_adjusted_p_values(
                            [
                                test["signed_rank_test"]["one_sided_p_candidate_lower"]
                                for test in tests_of_one_holm_family
                            ]
                        )
                        for test, adjusted_p_value in zip(tests_of_one_holm_family, adjusted_p_values):
                            test["holm_adjusted_one_sided_p_candidate_lower"] = adjusted_p_value
                            test["holm_family_size"] = len(tests_of_one_holm_family)
                        largest_family_size = max(largest_family_size, len(tests_of_one_holm_family))
    return largest_family_size


def mark_rules_not_valid_before_held_out_scoring(
    comparison: Dict, rules_not_valid_by_family: Dict[str, Iterable[str]], check: str
) -> None:
    """Record in ``comparison`` which rules were not valid in the check made before any held-out problem was
    scored at its horizon.

    ``rules_not_valid_by_family`` maps every family that the check covered to the rules not valid there.
    ``check`` says which check. ``families_not_checked_before_held_out_scoring`` lists the families of the
    comparison that it did not cover, ``rules_not_valid_before_held_out_scoring`` the rules not valid in some
    family. ``rules[name]["by_family"][family]["valid_before_held_out_scoring"]`` is true or false in a
    covered family and null in the others; ``rules[name]["valid_before_held_out_scoring"]`` is false for a rule
    not valid in some family."""
    not_valid_by_family = {family: set(rule_names) for family, rule_names in rules_not_valid_by_family.items()}
    rules_not_valid = set().union(*not_valid_by_family.values())
    comparison["check_before_held_out_scoring"] = check
    comparison["families_not_checked_before_held_out_scoring"] = [
        family for family in comparison["families"] if family not in not_valid_by_family
    ]
    comparison["rules_not_valid_before_held_out_scoring"] = [
        name for name in comparison["rules"] if name in rules_not_valid
    ]
    for name, rule_row in comparison["rules"].items():
        rule_row["valid_before_held_out_scoring"] = name not in rules_not_valid
        for family, family_row in rule_row.get("by_family", {}).items():
            family_row["valid_before_held_out_scoring"] = (
                None if family not in not_valid_by_family else name not in not_valid_by_family[family]
            )


# --------------------------------------------------------------------------------------------------
# Primary analysis
# --------------------------------------------------------------------------------------------------
def primary_analysis_specification(
    training_families: Sequence[str], steps: int, selection_objective: str, search_modes: Sequence[str]
) -> Dict:
    """The primary analysis of one run, as written to ``protocol.json`` before anything is scored."""
    candidate_is_run = PRIMARY_CANDIDATE_SEARCH_MODE in search_modes
    return {
        "candidate": PRIMARY_CANDIDATE,
        "candidate_search_mode": PRIMARY_CANDIDATE_SEARCH_MODE,
        "candidate_is_run": candidate_is_run,
        "reason_without_candidate": (
            None
            if candidate_is_run
            else f"--search-modes does not include {PRIMARY_CANDIDATE_SEARCH_MODE}, so the run has no"
            f" {PRIMARY_CANDIDATE} rule and no primary analysis"
        ),
        "comparison": f"held_out_{steps}_steps",
        "horizon_steps": steps,
        "problems": "the held-out problems of the training families",
        "families": list(training_families),
        "score_field": SCORE_FIELD_BY_SELECTION_OBJECTIVE[selection_objective],
        "difference": "candidate minus comparator on each problem, in log loss ratio; lower is better",
        "test": (
            "exact Wilcoxon signed-rank test with Pratt's treatment of zero differences, mid-ranks for ties and"
            " the exact conditional null distribution (update_rule_statistics.exact_signed_rank_test), in each"
            " family on its own"
        ),
        "null_hypothesis": (
            "in each family on its own, the differences are independent and symmetric about zero, as when the two"
            " rules are exchangeable on each problem (for continuous differences, a centre of symmetry above zero"
            " only lowers the rejection rate); the null hypothesis of a claim is the union of these over the"
            " families. A rejection says that the differences tend to be negative in the sense of their"
            " pseudo-median (the median of the mean of two independent differences, which the Hodges-Lehmann"
            " estimate estimates), not that the candidate is lower on most problems: with skewed differences a"
            " claim can hold while the candidate is lower on fewer than half of the problems of a family"
        ),
        "direction": "one-sided: the candidate is lower (one_sided_p_candidate_lower)",
        "estimate": (
            "Hodges-Lehmann estimate of the difference with the two-sided interval that inverts the two-sided"
            " signed-rank test, the one-sided upper bound that inverts the one-sided test (below zero exactly when"
            " that test rejects at the level, for differences without zeros and ties) and the share of problems on"
            " which the candidate is lower"
        ),
        "combination_over_families": (
            "intersection-union: a claim holds when the one-sided test rejects in every family; its p-value is"
            " the largest per-family p-value (Berger 1982)"
        ),
        "level": PRIMARY_LEVEL,
        "claims": [
            {
                "name": "lower_than_the_best_tuned_seed",
                "comparator": BEST_TUNED_SEED,
                "comparator_resolution": (
                    "among the grid-tuned seed rules and the results of their random searches, the rule with the"
                    " lowest selection value on the selection problems among those valid there, or among all when"
                    " none is; resolved and written to selection.json before any held-out problem is scored"
                ),
                "comparator_is_run": True,
            },
            {
                "name": "lower_than_constants_only",
                "comparator": CONTROL_RULE,
                "comparator_resolution": "the rule that selection chose for the constants_only evolution",
                "comparator_is_run": "constants_only" in search_modes,
            },
        ],
        "multiplicity": (
            "Holm's step-down adjustment over the two claims (Holm 1979); a claim that cannot be made counts with"
            " p-value 1, so the family always has two members. A claim holds when its adjusted p-value is at"
            " most the level and some candidate of the structure search was valid on the selection problems; in a"
            " run where none was (a failed selection) no claim holds."
        ),
    }


def _primary_claim_result(
    comparison: Dict, candidate: str, comparator: Optional[str], families: Sequence[str], field_name: str
) -> Dict:
    candidate_tests = comparison["tests"].get(candidate, {})
    if comparator is None:
        return {"comparator": None, "available": False, "reason": "the comparator does not exist in this run"}
    if not candidate_tests:
        return {"comparator": comparator, "available": False, "reason": f"{candidate} was not scored"}
    missing_families = [
        family for family in families if comparator not in candidate_tests.get(family, {}).get(field_name, {})
    ]
    if missing_families:
        return {
            "comparator": comparator,
            "available": False,
            "reason": f"no test of {candidate} against {comparator} in {missing_families}",
        }
    by_family = {}
    for family in families:
        test = candidate_tests[family][field_name][comparator]
        by_family[family] = {
            "problem_count": test["problems"],
            "one_sided_p_candidate_lower": test["signed_rank_test"]["one_sided_p_candidate_lower"],
            "hodges_lehmann": test["hodges_lehmann"],
            "share_of_problems_candidate_lower": test["share_of_problems_candidate_lower"],
            "candidate_lower_on_problems": test["candidate_lower_on_problems"],
            "candidate_higher_on_problems": test["candidate_higher_on_problems"],
            "candidate_equal_on_problems": test["candidate_equal_on_problems"],
            "discordant_count_candidate_ends_above_initial": test["discordant_count_candidate_ends_above_initial"],
            "discordant_count_comparator_ends_above_initial": test["discordant_count_other_ends_above_initial"],
        }
    return {
        "comparator": comparator,
        "available": True,
        "reason": None,
        "by_family": by_family,
        "intersection_union_p_value": intersection_union_p_value(
            [family_result["one_sided_p_candidate_lower"] for family_result in by_family.values()]
        ),
        "hodges_lehmann_estimate_below_zero_in_every_family": all(
            family_result["hodges_lehmann"]["estimate"] is not None
            and family_result["hodges_lehmann"]["estimate"] < 0.0
            for family_result in by_family.values()
        ),
    }


def primary_analysis_result(
    specification: Dict, comparison: Optional[Dict], best_tuned_seed: Optional[str], selection_records: Dict
) -> Dict:
    """The primary analysis of ``specification`` on the comparison at its horizon.

    Each claim gets its per-family tests, its intersection-union p-value, the Holm-adjusted p-value over the
    two claims (an unavailable claim counts with p-value 1) and ``holds_at_level``.
    ``candidate_valid_on_selection_problems`` is false when no candidate of the structure search was valid on
    the selection problems; the analysis is then made with the first candidate and the flag says so. No claim
    holds then (``reason_it_does_not_hold``), as the analysis over runs counts such a run as without a rule.
    """
    candidate = specification["candidate"]
    result: Dict = {
        "candidate": candidate,
        "comparison": specification["comparison"],
        "families": specification["families"],
        "score_field": specification["score_field"],
        "level": specification["level"],
    }
    if not specification["candidate_is_run"] or candidate not in selection_records or comparison is None:
        result.update(
            available=False,
            reason=specification["reason_without_candidate"] or f"the search produced no valid {candidate} rule",
            claims={},
        )
        return result
    candidate_record = selection_records[candidate]
    result["available"] = True
    result["reason"] = None
    result["candidate_valid_on_selection_problems"] = not candidate_record["no_candidate_valid"]
    claims: Dict[str, Dict] = {}
    for claim in specification["claims"]:
        comparator = best_tuned_seed if claim["comparator"] == BEST_TUNED_SEED else claim["comparator"]
        if comparator is not None and comparator not in selection_records:
            comparator = None
        claim_result = _primary_claim_result(
            comparison, candidate, comparator, specification["families"], specification["score_field"]
        )
        if comparator is not None:
            comparator_record = selection_records[comparator]
            claim_result["comparator_valid_on_selection_problems"] = not comparator_record["no_candidate_valid"]
        claims[claim["name"]] = claim_result
    p_values = [claim_result.get("intersection_union_p_value", 1.0) for claim_result in claims.values()]
    for claim_result, adjusted_p_value in zip(claims.values(), holm_adjusted_p_values(p_values)):
        claim_result["holm_adjusted_p_value"] = adjusted_p_value
        if not claim_result["available"]:
            reason_it_does_not_hold = f"not available: {claim_result['reason']}"
        elif not result["candidate_valid_on_selection_problems"]:
            reason_it_does_not_hold = FAILED_SELECTION_REASON
        elif adjusted_p_value > specification["level"]:
            reason_it_does_not_hold = f"the Holm-adjusted p-value is above the level {specification['level']}"
        else:
            reason_it_does_not_hold = None
        claim_result["holds_at_level"] = reason_it_does_not_hold is None
        claim_result["reason_it_does_not_hold"] = reason_it_does_not_hold
    result["claims"] = claims
    return result


# --------------------------------------------------------------------------------------------------
# Update scales for held-out families
# --------------------------------------------------------------------------------------------------
def retune_update_scales(
    rules: Dict[str, object],
    evaluator,
    selection_objective: str = DEFAULT_SELECTION_OBJECTIVE,
    extend_grid: bool = True,
) -> Tuple[Dict[str, object], Dict[str, Dict]]:
    """Give every rule the update scale that is best on the evaluator's problems (``scale_update``).

    Every rule is scored at every factor of ``UPDATE_SCALE_FACTORS``; while its best factor is the smallest or
    the largest factor scored, the next factor of ``SMALLER_UPDATE_SCALE_FACTORS`` or
    ``LARGER_UPDATE_SCALE_FACTORS`` is added, by the same procedure for every rule, whichever search produced
    it. The best factor is the one with the lowest selection value among the valid ones, or among all when
    none is valid.
    """
    names = list(rules)
    score_by_rule_and_factor: Dict[str, Dict[float, RuleScore]] = {name: {} for name in names}

    def score_factors(rule_factor_pairs: List[Tuple[str, float]]) -> None:
        genomes = [scale_update(rules[name], factor) for name, factor in rule_factor_pairs]
        for (name, factor), score in zip(rule_factor_pairs, evaluator.score_many(genomes)):
            score_by_rule_and_factor[name][factor] = score

    def best_factor_of(name: str) -> float:
        scored_factors = [
            ScoredRule(selection_value(score, selection_objective), order, factor, score)
            for order, (factor, score) in enumerate(sorted(score_by_rule_and_factor[name].items()))
        ]
        return best_valid_or_best(scored_factors).genome

    score_factors([(name, factor) for name in names for factor in UPDATE_SCALE_FACTORS])
    if extend_grid:
        unused_larger_factors = {name: list(LARGER_UPDATE_SCALE_FACTORS) for name in names}
        unused_smaller_factors = {name: list(SMALLER_UPDATE_SCALE_FACTORS) for name in names}
        while True:
            requested_pairs: List[Tuple[str, float]] = []
            for name in names:
                best_factor = best_factor_of(name)
                scored_factors = score_by_rule_and_factor[name]
                if best_factor == max(scored_factors) and unused_larger_factors[name]:
                    requested_pairs.append((name, unused_larger_factors[name].pop(0)))
                if best_factor == min(scored_factors) and unused_smaller_factors[name]:
                    requested_pairs.append((name, unused_smaller_factors[name].pop(0)))
            if not requested_pairs:
                break
            score_factors(requested_pairs)

    retuned: Dict[str, object] = {}
    record_by_rule: Dict[str, Dict] = {}
    for name in names:
        score_by_factor = score_by_rule_and_factor[name]
        best_factor = best_factor_of(name)
        retuned[name] = scale_update(rules[name], best_factor)
        record_by_rule[name] = {
            "best_update_scale_factor": best_factor,
            "best_factor_is_at_grid_edge": best_factor in (min(score_by_factor), max(score_by_factor)),
            "grid_was_extended": len(score_by_factor) > len(UPDATE_SCALE_FACTORS),
            "has_valid_factor": any(score.valid for score in score_by_factor.values()),
            "selection_value": selection_value(score_by_factor[best_factor], selection_objective),
            "selection_value_by_factor": {
                str(factor): selection_value(score, selection_objective)
                for factor, score in sorted(score_by_factor.items())
            },
        }
    return retuned, record_by_rule


# --------------------------------------------------------------------------------------------------
# Problem sets
# --------------------------------------------------------------------------------------------------
def problem_digest(problem: EvaluationProblem) -> str:
    """SHA-256 of every field of a problem that enters a score, in a fixed order.

    First a JSON header: the family, the loss, the batch size, the type and the printed structure of the model,
    the names, shapes and dtypes of the parameters and the buffers of the model, the names and shapes of the
    parameters of the problem and the shapes and dtypes of the tensors below. Then the bytes of the initial
    parameters, of the training inputs and targets, of the validation inputs and targets and of the buffers of the
    model. The values of the parameters of the model do not enter a score (``EvaluationProblem.loss`` replaces
    them by the parameters it is given), and ``details`` and ``generating_parameters`` only describe how the
    problem was drawn.
    """
    model = problem.model
    tensors = [
        ("initial_flat_parameters", problem.initial_flat_parameters),
        ("train_inputs", problem.train_inputs),
        ("train_targets", problem.train_targets),
        ("validation_inputs", problem.validation_inputs),
        ("validation_targets", problem.validation_targets),
    ] + [(f"model buffer {name}", buffer) for name, buffer in model.named_buffers()]
    header = {
        "family": problem.family,
        "loss_name": problem.loss_name,
        "batch_size": problem.batch_size,
        "model_type": f"{type(model).__module__}.{type(model).__qualname__}",
        "model_structure": repr(model),
        "model_parameters": [
            [name, list(parameter.shape), str(parameter.dtype)] for name, parameter in model.named_parameters()
        ],
        "model_buffers": [[name, list(buffer.shape), str(buffer.dtype)] for name, buffer in model.named_buffers()],
        "problem_parameters": [
            [name, list(shape)] for name, shape in zip(problem.parameter_names, problem.parameter_shapes)
        ],
        "tensors": [[name, list(tensor.shape), str(tensor.dtype)] for name, tensor in tensors],
    }
    digest = hashlib.sha256(json.dumps(header, sort_keys=True).encode())
    for _, tensor in tensors:
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@dataclass
class ProblemSet:
    """One of the four problem sets of a run, with the seed it was drawn from."""

    name: str
    seed: int
    families: List[str]
    problems_per_family: int
    problems: List[EvaluationProblem] = field(repr=False)

    def record(self) -> Dict:
        return {
            "seed": self.seed,
            "families": list(self.families),
            "problems_per_family": self.problems_per_family,
            "seed_by_family": {family: self.seed + FAMILY_SEED_OFFSETS[family] for family in self.families},
            "problem_digests": [problem_digest(problem) for problem in self.problems],
        }

    def problems_of_family(self, family: str) -> List[EvaluationProblem]:
        return [problem for problem in self.problems if problem.family == family]


def draw_problem_sets(
    training_families: Sequence[str],
    held_out_families: Sequence[str],
    meta_training_problems: int,
    selection_problems: int,
    held_out_problems: int,
    retuning_problems: int,
    task_seed: int,
) -> Dict[str, ProblemSet]:
    """Draw the four problem sets of a run; set s is drawn from ``SEED_BASE_BY_PROBLEM_SET[s] + task_seed``.

    The meta-training and selection sets hold the training families, the held-out set the training and the
    held-out families and the retuning set the held-out families.
    """
    families_by_set = {
        "meta_training": list(training_families),
        "selection": list(training_families),
        "held_out": list(training_families) + list(held_out_families),
        "retuning": list(held_out_families),
    }
    count_by_set = {
        "meta_training": meta_training_problems,
        "selection": selection_problems,
        "held_out": held_out_problems,
        "retuning": retuning_problems,
    }
    problem_sets = {}
    for set_name, families in families_by_set.items():
        seed = SEED_BASE_BY_PROBLEM_SET[set_name] + task_seed
        problems = make_problem_suite(families, count_by_set[set_name], seed) if count_by_set[set_name] else []
        problem_sets[set_name] = ProblemSet(set_name, seed, families, count_by_set[set_name], problems)
    return problem_sets


# --------------------------------------------------------------------------------------------------
# Code version and environment
# --------------------------------------------------------------------------------------------------
def loaded_source_files(repository_directory: str = REPOSITORY_DIRECTORY) -> List[str]:
    """Paths, relative to ``repository_directory``, of the Python files of every module this process has loaded
    from it, the tests left out (``update_rule_evaluation.repository_source_file``)."""
    root = Path(repository_directory).resolve()
    relative_paths = {repository_source_file(module, root) for module in list(sys.modules.values())}
    return sorted(relative_path for relative_path in relative_paths if relative_path is not None)


def git_state(repository_directory: str = REPOSITORY_DIRECTORY) -> Dict[str, object]:
    """Commit, changed tracked files and untracked files of the checkout; empty values outside a git checkout."""

    def git_output(*git_arguments: str) -> Optional[str]:
        try:
            completed = subprocess.run(
                ["git", *git_arguments], cwd=repository_directory, capture_output=True, text=True, timeout=30
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return completed.stdout if completed.returncode == 0 else None

    commit = git_output("rev-parse", "HEAD")
    if commit is None:
        return {"git_commit": None, "git_changed_tracked_files": [], "git_untracked_files": []}
    tracked_status = git_output("status", "--porcelain", "--untracked-files=no") or ""
    untracked_files = git_output("ls-files", "--others", "--exclude-standard") or ""
    return {
        "git_commit": commit.strip(),
        "git_changed_tracked_files": sorted(line[3:] for line in tracked_status.splitlines() if line.strip()),
        "git_untracked_files": sorted(line for line in untracked_files.splitlines() if line.strip()),
    }


def code_state(config_file: str, source_files: Sequence[str], repository_directory: str = REPOSITORY_DIRECTORY) -> Dict:
    """What decides the code of a run: the git state, the SHA-256 of ``source_files`` and of the NEAT config
    and the config's text."""
    config_bytes = Path(config_file).read_bytes()
    source_file_sha256 = {}
    for relative_path in source_files:
        path = Path(repository_directory) / relative_path
        source_file_sha256[relative_path] = file_sha256(path) if path.exists() else None
    return {
        **git_state(repository_directory),
        "source_file_sha256": source_file_sha256,
        "config_file_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "config_text": config_bytes.decode("utf-8", errors="replace"),
    }


def code_differences(start: Dict, end: Dict) -> List[str]:
    """The entries of two ``code_state`` records that differ in what defines the code, as short descriptions.

    These are the commit, the changed tracked files, the SHA-256 of the config and the SHA-256 of every source
    file. The untracked files are recorded but not compared: the files of the run itself are among them when
    ``--output-dir`` lies inside the checkout, and an untracked source file that the run loaded is compared
    through its SHA-256."""
    differences = []
    for key in ("git_commit", "git_changed_tracked_files", "config_file_sha256"):
        if start.get(key) != end.get(key):
            differences.append(key)
    for relative_path in sorted(set(start.get("source_file_sha256", {})) | set(end.get("source_file_sha256", {}))):
        if start.get("source_file_sha256", {}).get(relative_path) != end.get("source_file_sha256", {}).get(
            relative_path
        ):
            differences.append(f"source_file_sha256: {relative_path}")
    return differences


def code_expectation(code: Dict) -> ExpectedCode:
    """What a run expects of its code until it ends (``update_rule_evaluation.expecting_code``): the SHA-256 of the
    source files and of the NEAT config of ``code``, a record of ``code_state``."""
    return ExpectedCode(
        repository_directory=REPOSITORY_DIRECTORY,
        source_file_sha256=dict(code["source_file_sha256"]),
        config_file_sha256=code["config_file_sha256"],
    )


# Environment variables that choose the instruction sets of torch, MKL, oneDNN, NumPy and the OpenBLAS of NumPy, so
# that they can change a score, and environment variables that set the thread counts of OpenMP, MKL and OpenBLAS.
INSTRUCTION_SET_VARIABLES = (
    "ATEN_CPU_CAPABILITY",
    "MKL_CBWR",
    "MKL_ENABLE_INSTRUCTIONS",
    "ONEDNN_MAX_CPU_ISA",
    "NPY_DISABLE_CPU_FEATURES",
    "NPY_ENABLE_CPU_FEATURES",
    "OPENBLAS_CORETYPE",
)
THREAD_COUNT_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
# The families of instruction-set flags of /proc/cpuinfo that the environment record holds.
CPU_FLAG_PREFIXES = ("avx", "fma", "sse", "ssse", "amx")


def _without_a_path(value: Optional[str]) -> Optional[str]:
    """``value``, or None when it is missing or holds a path."""
    if value is None or "/" in value or "\\" in value:
        return None
    return value


def torch_build_description(config_text: str) -> Dict[str, Optional[str]]:
    """The BLAS and MKL entries of ``torch.__config__.show()``: ``BLAS_INFO``, ``LAPACK_INFO`` and the lines that
    name the Math Kernel Library and MKL-DNN; None for an entry that the text lacks or that holds a path."""
    lines = [line.strip().removeprefix("- ") for line in config_text.splitlines()]

    def build_setting(name: str) -> Optional[str]:
        match = re.search(rf"\b{name}=([^,\s]*)", config_text)
        return _without_a_path(match.group(1)) if match else None

    def line_naming(*words: str) -> Optional[str]:
        return _without_a_path(next((line for line in lines if any(word in line for word in words)), None))

    return {
        "torch_blas_info": build_setting("BLAS_INFO"),
        "torch_lapack_info": build_setting("LAPACK_INFO"),
        "torch_mkl_version": line_naming("Math Kernel Library"),
        "torch_mkldnn_version": line_naming("MKL-DNN", "oneDNN"),
    }


def cpu_description(cpuinfo_text: Optional[str]) -> Dict[str, object]:
    """The model name and the instruction-set flags of ``CPU_FLAG_PREFIXES`` of the first processor of the text of
    /proc/cpuinfo; None for both without the text, and for an entry that the text lacks."""
    model_name = flags = None
    for line in (cpuinfo_text or "").splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "model name" and model_name is None:
            model_name = _without_a_path(value.strip())
        elif key.strip() == "flags" and flags is None:
            flags = sorted(flag for flag in value.split() if flag.startswith(CPU_FLAG_PREFIXES))
    return {"cpu_model": model_name, "cpu_instruction_set_flags": flags}


def numpy_blas_description() -> Dict[str, Optional[str]]:
    """The name and the version of the BLAS that NumPy reports; None for an entry that it does not report or that
    holds a path."""
    try:
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    except Exception:  # a NumPy without this report
        blas = {}
    return {
        "numpy_blas_name": _without_a_path(blas.get("name")),
        "numpy_blas_version": _without_a_path(blas.get("version")),
    }


def neat_python_commit() -> Optional[str]:
    """The git commit from which the installed neat-python was built (``vcs_info.commit_id`` of its
    direct_url.json); None without one."""
    try:
        from importlib.metadata import distribution

        direct_url_text = distribution("neat-python").read_text("direct_url.json")
        return _without_a_path(json.loads(direct_url_text)["vcs_info"]["commit_id"]) if direct_url_text else None
    except Exception:  # no package metadata, no direct_url.json or no vcs_info in it
        return None


def environment_description() -> Dict[str, object]:
    """The versions of the libraries a result depends on, the builds and the instruction sets of the numerical
    libraries, the processor and the platform, without a path of this machine."""
    try:
        from importlib.metadata import version

        neat_version = version("neat-python")
    except Exception:  # the package metadata is missing
        neat_version = "unknown"
    try:
        cpuinfo_text: Optional[str] = Path("/proc/cpuinfo").read_text()
    except OSError:
        cpuinfo_text = None
    try:
        cpu_capability = _without_a_path(torch.backends.cpu.get_cpu_capability())
    except AttributeError:  # a torch without it
        cpu_capability = None
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "neat_python": neat_version,
        "platform": platform.platform(),
        "neat_python_commit": neat_python_commit(),
        "torch_cpu_capability": cpu_capability,
        **torch_build_description(torch.__config__.show()),
        **numpy_blas_description(),
        "instruction_set_variables": {
            name: _without_a_path(os.environ.get(name)) for name in INSTRUCTION_SET_VARIABLES
        },
        "thread_count_variables": {name: _without_a_path(os.environ.get(name)) for name in THREAD_COUNT_VARIABLES},
        **cpu_description(cpuinfo_text),
    }


def json_ready(value):
    """Copy of ``value`` that ``json.dump`` writes as standard JSON: NaN and infinities become null."""
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(path, value) -> None:
    with open(path, "w") as handle:
        json.dump(json_ready(value), handle, indent=1, allow_nan=False)


def write_gzipped_json(path, value) -> None:
    """Write ``value`` as standard JSON (NaN and infinities as null) without spaces, gzipped with a fixed time stamp
    and no file name, so that the same content gives the same bytes. The text is made and compressed before the
    file is opened."""
    text = json.dumps(json_ready(value), allow_nan=False, separators=(",", ":"))
    compressed_text = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=compressed_text, mtime=0) as handle:
        handle.write(text.encode("utf-8"))
    with open(path, "wb") as raw_handle:
        raw_handle.write(compressed_text.getvalue())


# --------------------------------------------------------------------------------------------------
# The protocol in words
# --------------------------------------------------------------------------------------------------
VALIDITY_TEXT = (
    "A rule is valid on a set of problems when it diverges on none of them, ends on none of them with a final"
    " validation loss above the initial one and lowers the validation loss on average in every family"
    " (update_rule_evaluation.score_rule)."
)
BUDGET_TEXT = (
    "The random search and each evolution run rules_per_search rules on the meta-training problems. A rule run is"
    " a genome whose content key the search has not scored before, counted as by an evaluator of the search's"
    " own. The random search divides the budget equally over the seed rules; an evolution runs generations until"
    " the budget is used and scores the genomes of its last generation in order while the budget lasts."
)
SELECTION_TEXT = (
    "Every method hands over up to selection_candidates rules, best first by selection value on the"
    " meta-training problems and taken in rounds over structures. The grid and the random search of a seed rule"
    " take them from their valid rules, or from all their rules when none is valid; an evolution takes them from"
    " its valid rules only, so an evolution without a valid rule hands over none and its method has no rule."
    " Rules with equal per-problem scores count once: within one structure the simplest is kept, across structures"
    " the one taken first in the rounds. The candidate with the lowest selection value on the selection problems"
    " among those valid there is the method's rule; when none is valid, the first candidate is, and"
    " no_candidate_valid says so."
)
SECONDARY_ANALYSES_TEXT = (
    "Every comparison (both horizons, as selected and with update scales retuned on a held-out family) compares"
    " each evolved rule with every other rule in each family and score field. For one comparison, candidate,"
    " family and score field, the one-sided p-values (candidate lower) against all other rules are one family"
    " for Holm's adjustment (holm_adjusted_one_sided_p_candidate_lower). Claims over the training families and"
    " over every tuned seed rule are intersection-union claims with the largest one-sided p-value. At the long"
    " horizon the selected rules are checked before any held-out problem is scored, family by family: on the"
    " selection problems for the training families and on the retuning problems for the held-out families (the"
    " retuned rules on the retuning problems of their family). In a family where the candidate or the other"
    " rule failed that check, the test is reported separately (tests_reported_separately): it enters no claim"
    " and its own Holm family. A candidate that failed in a claim family makes no claim (claims_not_made)."
    " At the training horizon a rule whose selection or retuning failed is only marked. Every one of these is"
    " secondary."
)
COMBINING_RUNS = {
    "unit": (
        "the task seed; runs that share a task seed are averaged first and a task seed with a run that has no"
        " number is without a rule; exact duplicates of a run are refused; when the summary script is given"
        " --expected-task-seeds, a listed task seed without a run is without a rule and a run of a task seed that"
        " is not listed is refused"
    ),
    "per_run_number": (
        "for each claim and training family, the Hodges-Lehmann estimate of the primary comparison; a run has no"
        " number when it has no primary analysis, when the claim is not available or when no candidate of the"
        " structure search was valid on the selection problems (a failed selection)"
    ),
    "per_family_report": (
        "the median over the task seeds that have a value, with the distribution-free interval from order"
        " statistics (its achieved confidence level printed; no interval below 6 task seeds), the counts lower,"
        " higher, equal and without a rule out of the number of task seeds and the one-sided exact sign test that"
        " the candidate is lower, in which a task seed that is equal (a tie: its value exactly zero) or without a"
        " rule counts as higher: the exact binomial test over all task seeds that the value of a task seed is below"
        " zero with a probability above one half"
    ),
    "claim_over_families": (
        "the largest per-family p-value of the sign tests; the p-values of the two claims are adjusted for each"
        " other by Holm's method; a claim holds when its adjusted p-value is at most the level"
    ),
    "differing_protocols": (
        "runs whose primary analysis differs are refused; runs whose protocol arguments or code version differ are"
        " refused unless a flag allows it; the report lists the differences"
    ),
}


def protocol_arguments(args: argparse.Namespace) -> Dict:
    """The command-line arguments as recorded: every argument but the two paths, which become base names."""
    recorded = {name: value for name, value in vars(args).items() if name not in ("output_dir", "config_file")}
    recorded["output_directory_name"] = os.path.basename(os.path.normpath(args.output_dir))
    recorded["config_file_name"] = os.path.basename(args.config_file)
    return recorded


# --------------------------------------------------------------------------------------------------
# Printing
# --------------------------------------------------------------------------------------------------
def _format_p_value(p_value: Optional[float]) -> str:
    return "n/a" if p_value is None else f"{p_value:.3g}"


def _print_comparison(title: str, comparison: Dict, selection_objective: str, candidate_names: Sequence[str]) -> None:
    selection_field = SCORE_FIELD_BY_SELECTION_OBJECTIVE[selection_objective]
    families = comparison["families"]
    print(f"\n{title}: median log ratio of {selection_field.replace('_log_ratio', '')} per family (lower is better;")
    print("  in brackets: problems that diverged / problems that end above their initial validation loss)")
    if comparison.get("rules_not_valid_before_held_out_scoring"):
        print(
            f"  ! = not valid in the {comparison['check_before_held_out_scoring']}: before a rule, in some family;"
            " after the counts of a family, in that family"
        )
    if comparison.get("families_not_checked_before_held_out_scoring"):
        print("  not covered by that check: " + ", ".join(comparison["families_not_checked_before_held_out_scoring"]))
    print(f"  {'rule':28s}" + "".join(f" {family[:26]:>35s}" for family in families))

    def median_in_first_family(item) -> float:
        rule_row = item[1]
        if "by_family" not in rule_row:
            return float("inf")
        median = rule_row["by_family"][families[0]]["median"][selection_field]
        return float("inf") if median is None else median

    for name, rule_row in sorted(comparison["rules"].items(), key=median_in_first_family):
        if "by_family" not in rule_row:
            print(f"  {name:28s} could not be scored")
            continue
        marker = "!" if rule_row.get("valid_before_held_out_scoring") is False else " "
        line = f" {marker}{name:28s}"
        for family in families:
            family_row = rule_row["by_family"][family]
            median = family_row["median"][selection_field]
            median_text = "n/a" if median is None else f"{median:.4f}"
            diverged_count = family_row["diverged_problem_count"]
            above_initial_count = family_row["problem_count_ending_above_initial_validation_loss"]
            failures = f"({diverged_count}/{above_initial_count})"
            family_marker = "!" if family_row.get("valid_before_held_out_scoring") is False else " "
            line += f" {median_text:>24s} {failures:>9s}{family_marker}"
        print(line)
    for candidate_name in candidate_names:
        if candidate_name in comparison.get("claims_not_made", {}):
            print(f"  {candidate_name}: no claim over families; {comparison['claims_not_made'][candidate_name]}")
        separate_test_count = sum(
            len(tests_of_field)
            for family_tests in comparison.get("tests_reported_separately", {}).get(candidate_name, {}).values()
            for field_name, tests_of_field in family_tests.items()
            if field_name == selection_field
        )
        if separate_test_count:
            print(
                f"  {candidate_name}: {separate_test_count} tests in {selection_field} with a rule not valid in that"
                " check are reported separately (tests_reported_separately) and are in no claim"
            )
        claim = comparison["every_tuned_seed"].get(candidate_name, {}).get(selection_field)
        if claim is not None:
            below_zero_everywhere = claim["hodges_lehmann_estimate_below_zero_against_every_tuned_seed_in_every_family"]
            smallest_share_lower = min(
                comparison["tests"][candidate_name][family][selection_field][name]["share_of_problems_candidate_lower"]
                for name in claim["tuned_seeds"]
                for family in claim["families"]
            )
            print(
                f"  {candidate_name}: Hodges-Lehmann estimate (pseudo-median of the differences) below zero against"
                f" every tuned seed rule ({len(claim['tuned_seeds'])} rules) in every family of"
                f" {', '.join(claim['families'])}: {'yes' if below_zero_everywhere else 'no'}; smallest share of"
                f" problems on which it is lower {smallest_share_lower:.2f}; intersection-union one-sided p"
                f" {_format_p_value(claim['intersection_union_p_value'])}"
            )
        for family in families:
            tests_of_field = comparison["tests"].get(candidate_name, {}).get(family, {}).get(selection_field)
            if not tests_of_field:
                continue
            least_favorable_comparisons = sorted(
                tests_of_field.items(),
                key=lambda item: item[1]["signed_rank_test"]["one_sided_p_candidate_lower"],
                reverse=True,
            )[:3]
            for other_name, test in least_favorable_comparisons:
                estimate = test["hodges_lehmann"]["estimate"]
                upper_bound = test["hodges_lehmann"]["one_sided_upper_bound"]
                upper_bound_text = (
                    "no one-sided upper bound"
                    if upper_bound is None
                    else f"one-sided upper bound {upper_bound:+.4f} at"
                    f" {test['hodges_lehmann']['one_sided_upper_bound_achieved_confidence']:.3f}, unadjusted"
                )
                print(
                    f"      {family[:26]:26s} against {other_name:26s} Hodges-Lehmann"
                    f" {'n/a' if estimate is None else f'{estimate:+.4f}'}, {upper_bound_text},"
                    f" lower on {test['candidate_lower_on_problems']}, higher on"
                    f" {test['candidate_higher_on_problems']} of {test['problems']}; one-sided p"
                    f" {_format_p_value(test['signed_rank_test']['one_sided_p_candidate_lower'])}, Holm over"
                    f" {test.get('holm_family_size', 'n/a')} rules"
                    f" {_format_p_value(test.get('holm_adjusted_one_sided_p_candidate_lower'))}"
                )


def _print_primary_analysis(primary_analysis: Dict) -> None:
    print(
        f"\nPrimary analysis (fixed in {PROTOCOL_FILE_NAME}): {primary_analysis['candidate']},"
        f" {primary_analysis['comparison']}, families {', '.join(primary_analysis['families'])},"
        f" {primary_analysis['score_field']}, one-sided level {primary_analysis['level']}"
    )
    if not primary_analysis["available"]:
        print(f"  not available: {primary_analysis['reason']}")
        return
    if not primary_analysis["candidate_valid_on_selection_problems"]:
        print("  no candidate of the structure search was valid on the selection problems")
    for claim_name, claim in primary_analysis["claims"].items():
        if not claim["available"]:
            print(f"  {claim_name}: not available ({claim['reason']}); counts with p-value 1 in Holm's adjustment")
            continue
        per_family_text = "; ".join(
            f"{family}: Hodges-Lehmann {family_result['hodges_lehmann']['estimate']:+.4f}, lower on"
            f" {family_result['candidate_lower_on_problems']} of {family_result['problem_count']},"
            f" one-sided p {_format_p_value(family_result['one_sided_p_candidate_lower'])}"
            for family, family_result in claim["by_family"].items()
        )
        print(f"  {claim_name} ({claim['comparator']}): {per_family_text}")
        print(
            f"      intersection-union p {_format_p_value(claim['intersection_union_p_value'])}, Holm-adjusted over"
            f" the two claims {_format_p_value(claim['holm_adjusted_p_value'])}; holds:"
            f" {'yes' if claim['holds_at_level'] else 'no (' + claim['reason_it_does_not_hold'] + ')'}"
        )


# --------------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------------
def load_neat_config(config_file: str = DEFAULT_CONFIG_FILE, population_size: Optional[int] = None):
    """The NEAT config of the update-rule search, with ``pop_size`` replaced when ``population_size`` is given.

    Inside a run (``update_rule_evaluation.expecting_code``) a config whose SHA-256, before or after it is read, is
    not the one of the start record raises ``CodeChangedDuringRun``."""
    config_path = repository_file(config_file)
    check_config_file(config_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        config = neat.Config(
            UpdateRuleGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            config_path,
        )
    check_config_file(config_path)
    if population_size is not None:
        config.pop_size = int(population_size)
    return config


def _seed_everything(random_seed: int) -> None:
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-file", default=DEFAULT_CONFIG_FILE, help="NEAT config of the search.")
    parser.add_argument(
        "--population-size", type=int, default=None, help="Genomes per generation; default: pop_size of the config."
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=40,
        help="Sets the default of --rules-per-search: population size times this number.",
    )
    parser.add_argument(
        "--rules-per-search",
        type=int,
        default=None,
        help="Rules that the random search and each evolution run on the meta-training problems.",
    )
    parser.add_argument("--steps", type=int, default=30, help="Training steps per problem during the search.")
    parser.add_argument(
        "--long-horizon-steps", type=int, default=150, help="Training steps of the second held-out comparison."
    )
    parser.add_argument(
        "--training-families",
        "--task-families",
        dest="training_families",
        nargs="+",
        choices=sorted(PROBLEM_FAMILIES),
        default=list(DEFAULT_TRAINING_FAMILIES),
        help="Families used for tuning, search and selection.",
    )
    parser.add_argument(
        "--held-out-families",
        nargs="*",
        choices=sorted(PROBLEM_FAMILIES),
        default=list(DEFAULT_HELD_OUT_FAMILIES),
        help="Families that are only used in the final comparison.",
    )
    parser.add_argument(
        "--meta-training-problems",
        "--meta-train-tasks",
        dest="meta_training_problems",
        type=int,
        default=8,
        help="Meta-training problems per training family.",
    )
    parser.add_argument(
        "--selection-problems",
        "--selection-tasks",
        dest="selection_problems",
        type=int,
        default=16,
        help="Selection problems per training family; 0 selects on the meta-training problems.",
    )
    parser.add_argument(
        "--held-out-problems",
        "--held-out-tasks",
        dest="held_out_problems",
        type=int,
        default=40,
        help=f"Held-out problems per family, at most {LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION}. Every comparison"
        " on them is an exact signed-rank test, whose time grows about with the cube of this number (about a"
        " millisecond at 40 and half a minute at 1000, see update_rule_statistics.exact_signed_rank_test), and a"
        " run makes thousands of them.",
    )
    parser.add_argument(
        "--retuning-problems",
        "--retuning-tasks",
        dest="retuning_problems",
        type=int,
        default=8,
        help="Problems per held-out family on which update scales are retuned; 0 skips the retuned comparison.",
    )
    parser.add_argument("--random-seed", type=int, default=0, help="Default of --task-seed and --search-seed.")
    parser.add_argument("--task-seed", type=int, default=None, help="Seed of the problem sets.")
    parser.add_argument("--search-seed", type=int, default=None, help="Seed of the random search and of evolution.")
    parser.add_argument("--selection-objective", choices=SELECTION_OBJECTIVES, default=DEFAULT_SELECTION_OBJECTIVE)
    parser.add_argument(
        "--search-modes",
        nargs="*",
        choices=SEARCH_MODES,
        default=list(SEARCH_MODES),
        help="Evolutions to run; the primary analysis needs structure_and_constants.",
    )
    parser.add_argument(
        "--selection-candidates",
        type=int,
        default=10,
        help="Largest number of candidates that every method (the grid and the random search of each seed rule,"
        " each evolution) hands over to selection.",
    )
    parser.add_argument("--workers", type=int, default=1, help="Worker processes that score rules.")
    parser.add_argument(
        "--scoring-path",
        choices=SCORING_PATHS,
        default=DEFAULT_SCORING_PATH,
        help="How every rule is trained on the problems it is scored on: batched evaluates the rule's graph once per"
        " step for all problems together (update_rule_evaluation.run_rule_on_problems), per_problem trains on one"
        " problem after another (run_rule_on_problem, the reference; slower). The two paths gave bit-identical"
        " scores with torch 2.15.0 on a CPU with AVX512, but PyTorch does not promise that its scalar and vector"
        " kernels round alike; a difference in one step is carried into the later steps.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for the files of the run; default: artifacts/update_rules/task_seed_<t>_search_seed_<s>.",
    )
    parser.add_argument(
        "--overwrite-output-dir",
        action="store_true",
        help="Remove the files of an earlier run from --output-dir instead of refusing the directory.",
    )
    return parser


def resolve_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> argparse.Namespace:
    """Check the arguments and fill in the defaults that depend on others; ``parser.error`` on a bad argument.

    The checks that need the problems themselves (the horizons against the streaming pool) are made by
    ``check_horizons`` after the problems are drawn.
    """
    for option_name, families in (
        ("--training-families", args.training_families),
        ("--held-out-families", args.held_out_families),
    ):
        repeated_families = sorted({family for family in families if families.count(family) > 1})
        if repeated_families:
            parser.error(f"{option_name} names {repeated_families} more than once")
    repeated_search_modes = sorted({mode for mode in args.search_modes if args.search_modes.count(mode) > 1})
    if repeated_search_modes:
        parser.error(f"--search-modes names {repeated_search_modes} more than once")
    overlapping_families = sorted(set(args.training_families) & set(args.held_out_families))
    if overlapping_families:
        parser.error(f"families cannot be both training and held-out families: {overlapping_families}")
    for option_name, value, smallest in (
        ("--steps", args.steps, 1),
        ("--long-horizon-steps", args.long_horizon_steps, 1),
        ("--meta-training-problems", args.meta_training_problems, 1),
        ("--selection-problems", args.selection_problems, 0),
        ("--held-out-problems", args.held_out_problems, 1),
        ("--retuning-problems", args.retuning_problems, 0),
        ("--generations", args.generations, 1),
        ("--selection-candidates", args.selection_candidates, 1),
        ("--workers", args.workers, 1),
    ):
        if value < smallest:
            parser.error(f"{option_name} must be at least {smallest}, not {value}")
    if args.held_out_problems > LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION:
        parser.error(
            f"--held-out-problems must be at most {LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION}, the largest number of"
            f" differences for which the exact signed-rank test is computed, not {args.held_out_problems}"
        )
    args.task_seed = args.random_seed if args.task_seed is None else args.task_seed
    args.search_seed = args.random_seed if args.search_seed is None else args.search_seed
    if not 0 <= args.task_seed <= LARGEST_TASK_SEED:
        parser.error(
            f"--task-seed must be between 0 and {LARGEST_TASK_SEED}, so that the problem sets differ;"
            f" got {args.task_seed}"
        )
    if not 0 <= args.search_seed < SEARCH_SEED_UPPER_BOUND:
        parser.error(f"--search-seed must be at least 0 and below 2^32, not {args.search_seed}")
    if not os.path.exists(repository_file(args.config_file)):
        parser.error(f"--config-file {args.config_file} does not exist")
    args.config_file = os.path.abspath(repository_file(args.config_file))
    config = load_neat_config(args.config_file, args.population_size)
    args.population_size = int(config.pop_size)
    if args.population_size < len(SEED_RULES):
        parser.error(
            f"the population must hold each of the {len(SEED_RULES)} seed rules once; --population-size is"
            f" {args.population_size}"
        )
    if args.rules_per_search is None:
        args.rules_per_search = args.population_size * args.generations
    if args.rules_per_search < args.population_size:
        parser.error(
            f"--rules-per-search ({args.rules_per_search}) must be at least the population size"
            f" ({args.population_size}), so that the first generation is scored completely"
        )
    if args.output_dir is None:
        args.output_dir = os.path.join(
            "artifacts", "update_rules", f"task_seed_{args.task_seed}_search_seed_{args.search_seed}"
        )
    earlier_run_files = files_of_an_earlier_run(args.output_dir)
    if earlier_run_files and not args.overwrite_output_dir:
        parser.error(
            f"{args.output_dir} holds {', '.join(earlier_run_files)} of an earlier run; choose another"
            " --output-dir or pass --overwrite-output-dir"
        )
    return args


def check_horizons(parser: argparse.ArgumentParser, args: argparse.Namespace, problems: Sequence[EvaluationProblem]):
    """``parser.error`` when a horizon would use a training sample of a streaming problem twice."""
    longest_run_without_reuse = steps_without_sample_reuse(problems)
    if longest_run_without_reuse is None:
        return
    for option_name, steps in (("--steps", args.steps), ("--long-horizon-steps", args.long_horizon_steps)):
        if steps > longest_run_without_reuse:
            parser.error(
                f"{option_name} {steps} would use training samples of a streaming problem twice: the pool holds"
                f" samples for {longest_run_without_reuse} steps (update_rule_problems.STREAMING_POOL_STEPS)"
            )


def files_of_an_earlier_run(output_dir: str) -> List[str]:
    """The files in ``output_dir`` that a run of this script writes (``RUN_FILE_NAMES``) or that earlier versions
    of it wrote (``best_genome.pkl`` and ``best_genome_<rule>.pkl``), sorted; empty when the directory does not
    exist."""
    if not os.path.isdir(output_dir):
        return []
    return sorted(
        name
        for name in os.listdir(output_dir)
        if name in RUN_FILE_NAMES or (name.startswith("best_genome") and name.endswith(".pkl"))
    )


def prepare_output_directory(output_dir: str) -> None:
    """Create the directory and remove the files of an earlier run (``files_of_an_earlier_run``), saying which.

    ``resolve_arguments`` has refused a directory that holds such files unless ``--overwrite-output-dir`` was
    given."""
    os.makedirs(output_dir, exist_ok=True)
    earlier_run_files = files_of_an_earlier_run(output_dir)
    for name in earlier_run_files:
        os.remove(os.path.join(output_dir, name))
    if earlier_run_files:
        logger.warning("removed %s of an earlier run from %s", ", ".join(earlier_run_files), output_dir)


def _comparisons_at_both_horizons(
    args,
    rules,
    problems,
    candidate_names,
    tuned_seed_names,
    claim_families,
    rules_not_valid_by_family_at_each_horizon: Dict[int, Tuple[Dict[str, List[str]], str]],
) -> Dict:
    """``compare_on_held_out`` at ``--steps`` and at ``--long-horizon-steps``, each marked with the result of the
    check before held-out scoring at its horizon (the rules not valid by family and what the check was). At the
    long horizon the rules that failed the check are reported separately."""
    comparisons = {}
    for horizon_steps in dict.fromkeys((args.steps, args.long_horizon_steps)):
        rules_not_valid_by_family, check = rules_not_valid_by_family_at_each_horizon[horizon_steps]
        is_long_horizon = horizon_steps == args.long_horizon_steps != args.steps
        comparison = compare_on_held_out(
            rules,
            problems,
            horizon_steps,
            candidate_names,
            tuned_seed_names=tuned_seed_names,
            claim_families=claim_families,
            worker_count=args.workers,
            rules_reported_separately_by_family=rules_not_valid_by_family if is_long_horizon else None,
            scoring_path=args.scoring_path,
        )
        mark_rules_not_valid_before_held_out_scoring(
            comparison,
            {family: names for family, names in rules_not_valid_by_family.items() if family in comparison["families"]},
            check,
        )
        comparisons[f"held_out_{horizon_steps}_steps"] = comparison
    return comparisons


def _split_off_per_problem_values(comparisons_by_name: Dict[str, Dict]) -> Dict[str, Dict]:
    return {
        comparison_name: {key: comparison.pop(key) for key in PER_PROBLEM_KEYS}
        for comparison_name, comparison in comparisons_by_name.items()
    }


def _selected_rule_record(genome, method: str, seed_rule: Optional[str], seed_signatures, seed_tuning):
    hyperparameters = getattr(genome, "hyperparameters", None) if seed_rule is not None else None
    record = {
        "method": method,
        "seed_rule": seed_rule,
        "rule": describe_update_rule(genome),
        "complexity": rule_complexity(genome),
        "is_structurally_new": is_structurally_new(genome, seed_signatures),
        "hyperparameters": dict(hyperparameters) if hyperparameters is not None else None,
        "learning_rate_log10_offset_from_grid_tuning": None,
        "hyperparameter_positions_in_ranges": None,
    }
    if seed_rule is not None and hyperparameters is not None:
        record["learning_rate_log10_offset_from_grid_tuning"] = learning_rate_log10_offset(
            genome, seed_rule, seed_tuning.tuning_record_by_seed_rule[seed_rule]["best_factor"]
        )
        record["hyperparameter_positions_in_ranges"] = hyperparameter_positions_in_ranges(seed_rule, hyperparameters)
    return record


@dataclass
class MetaTrainingSearches:
    """What the tuning and the searches on the meta-training problems hand on (``_search_on_meta_training``)."""

    seed_tuning: SeedTuning
    random_search: RandomSearchResult
    # rule name of each evolution that ran -> its record in summary.json["evolutions"]
    evolution_records: Dict[str, Dict]
    # rule name -> the candidates that its method hands over to selection, best first
    candidates_by_rule_name: Dict[str, List]
    # rule name -> (method, seed rule or None)
    method_by_rule_name: Dict[str, Tuple[str, Optional[str]]]
    # rule name -> the scored rules of its method whose genomes are its candidates, in the order of
    # candidates_by_rule_name: the same genome objects, with the scores that the search ranked them by
    handed_over_by_rule_name: Dict[str, List[ScoredRule]]


# An absolute path that names a file or a directory in the text of an error: one "/" or more at the start of the text or
# after a character that is not a letter, a digit, ".", "_" or "-", then one of these characters or "~" and the rest up
# to the next whitespace character or quote. scripts/copy_run_files.py refuses to commit a text that holds a "/" in such
# a place followed by such a character (NAMED_ABSOLUTE_PATH there).
ABSOLUTE_PATH_IN_A_TEXT = re.compile(r"(?<![\w.-])/+[\w.~-][^\s\"']*")


def _error_text(error: Exception) -> str:
    """The type and the message of ``error``, as protocol.json and candidates.json.gz record an error. Every absolute
    path in it (``ABSOLUTE_PATH_IN_A_TEXT``) is replaced by its last component, or by "~" when that component holds
    the last component of the home directory (the user name) as a whole name. The text then holds no absolute path:
    it names no directory of the machine and holds the user name only where the message holds it outside a path."""
    user_name = os.path.basename(os.path.abspath(os.path.expanduser("~")))
    user_name_as_a_whole_name = re.compile(rf"(?<![\w.-]){re.escape(user_name)}(?![\w.-])") if user_name else None

    def replacement(path: re.Match) -> str:
        last_component = os.path.basename(path[0].rstrip("/"))
        if user_name_as_a_whole_name is not None and user_name_as_a_whole_name.search(last_component):
            return "~"
        return last_component

    return ABSOLUTE_PATH_IN_A_TEXT.sub(replacement, f"{type(error).__name__}: {error}")


def _sha256_by_file_name(output_dir: str, file_names: Sequence[str]) -> Dict[str, Optional[str]]:
    """File name -> the SHA-256 of that file of ``output_dir``; None for a file that does not exist or cannot be
    read."""
    sha256_by_file_name: Dict[str, Optional[str]] = {}
    for file_name in file_names:
        try:
            sha256_by_file_name[file_name] = file_sha256(os.path.join(output_dir, file_name))
        except OSError:
            sha256_by_file_name[file_name] = None
    return sha256_by_file_name


def _problem_descriptors_or_error(
    problem_sets: Dict[str, ProblemSet]
) -> Tuple[Optional[Dict[str, List[Dict]]], Optional[str]]:
    """``problem_descriptors`` and ``problem_descriptors_error`` of protocol.json: the descriptors of the problems of
    every set (``update_rule_records.problem_descriptors``) and None or, when describing the problems raises, None
    and the text of the error. No score depends on the descriptors, so the run goes on without them."""
    try:
        return {name: problem_descriptors(problem_set.problems) for name, problem_set in problem_sets.items()}, None
    except Exception as error:
        logger.warning("the problems could not be described; protocol.json records the error: %s", _error_text(error))
        return None, _error_text(error)


def _write_protocol(
    args: argparse.Namespace, problem_sets: Dict[str, ProblemSet], all_problems: List, code: Dict
) -> Dict:
    """Write protocol.json, the plan of the run with its code record ``code`` and the descriptors of its problems,
    before any rule is scored; return its contents."""
    descriptors_by_set, descriptors_error = _problem_descriptors_or_error(problem_sets)
    protocol = {
        "arguments": protocol_arguments(args),
        "task_seed": args.task_seed,
        "search_seed": args.search_seed,
        "largest_generation_count": largest_generation_count_for(args.rules_per_search, args.population_size),
        "problem_sets": {name: problem_set.record() for name, problem_set in problem_sets.items()},
        "problem_descriptors": descriptors_by_set,
        "problem_descriptors_error": descriptors_error,
        "steps_without_sample_reuse": steps_without_sample_reuse(all_problems),
        "largest_horizon_steps": max(args.steps, args.long_horizon_steps),
        "code": code,
        "environment": environment_description(),
        "validity": VALIDITY_TEXT,
        "budget": BUDGET_TEXT,
        "selection": SELECTION_TEXT,
        "primary_analysis": primary_analysis_specification(
            args.training_families, args.steps, args.selection_objective, args.search_modes
        ),
        "secondary_analyses": SECONDARY_ANALYSES_TEXT,
        "combining_runs": COMBINING_RUNS,
    }
    write_json(os.path.join(args.output_dir, PROTOCOL_FILE_NAME), protocol)
    if not protocol["primary_analysis"]["candidate_is_run"]:
        logger.warning("%s", protocol["primary_analysis"]["reason_without_candidate"])
    return protocol


def _search_on_meta_training(
    args: argparse.Namespace, problem_sets: Dict[str, ProblemSet], elapsed_seconds_by_stage: Dict[str, float]
) -> MetaTrainingSearches:
    """Steps 2 and 3 of the module docstring: tune the seed rules, then run the random search and the
    evolutions, all on one evaluator of the meta-training problems."""
    tuning_config = load_neat_config(args.config_file, args.population_size)
    candidates_by_rule_name: Dict[str, List] = {}
    handed_over_by_rule_name: Dict[str, List[ScoredRule]] = {}
    method_by_rule_name: Dict[str, Tuple[str, Optional[str]]] = {}
    evolution_records: Dict[str, Dict] = {}
    meta_training_problems = problem_sets["meta_training"].problems
    with RuleEvaluator(meta_training_problems, args.steps, args.workers, args.scoring_path) as meta_training_evaluator:
        stage_start_time = time.perf_counter()
        seed_tuning = tune_seeds(
            tuning_config.genome_config,
            meta_training_evaluator,
            args.selection_objective,
            candidate_count=args.selection_candidates,
        )
        elapsed_seconds_by_stage["seed_rule_tuning"] = time.perf_counter() - stage_start_time
        logger.info(
            "tuned %d seed rules (%d rules run) in %.1fs",
            len(seed_tuning.tuned_seeds),
            seed_tuning.rules_run,
            elapsed_seconds_by_stage["seed_rule_tuning"],
        )
        for name, seed_candidates in seed_tuning.candidates.items():
            candidates_by_rule_name[name] = seed_candidates
            handed_over_by_rule_name[name] = seed_tuning.handed_over.get(name, [])
            method_by_rule_name[name] = ("learning_rate_grid", name)

        stage_start_time = time.perf_counter()
        random_search = random_search_over_seed_hyperparameters(
            tuning_config.genome_config,
            meta_training_evaluator,
            seed_tuning,
            args.selection_objective,
            args.rules_per_search,
            random_seed=args.search_seed,
            candidate_count=args.selection_candidates,
        )
        elapsed_seconds_by_stage["random_search"] = time.perf_counter() - stage_start_time
        logger.info(
            "random search: %d rules run in %.1fs", random_search.rules_run, elapsed_seconds_by_stage["random_search"]
        )
        for name, seed_candidates in random_search.candidates.items():
            if seed_candidates:
                candidates_by_rule_name[name + RANDOM_SEARCH_SUFFIX] = seed_candidates
                handed_over_by_rule_name[name + RANDOM_SEARCH_SUFFIX] = random_search.handed_over.get(name, [])
                method_by_rule_name[name + RANDOM_SEARCH_SUFFIX] = ("random_search", name)

        for search_mode in args.search_modes:
            config = load_neat_config(args.config_file, args.population_size)
            apply_search_mode(config.genome_config, search_mode)
            _seed_everything(args.search_seed)
            rule_name = RULE_NAME_BY_SEARCH_MODE[search_mode]
            stage_start_time = time.perf_counter()
            evolution = evolve(
                config,
                seed_tuning.tuned_seeds,
                meta_training_evaluator,
                args.rules_per_search,
                args.selection_objective,
                seed_tuning.standardization,
                candidate_count=args.selection_candidates,
            )
            elapsed_seconds_by_stage[f"evolution_{rule_name}"] = time.perf_counter() - stage_start_time
            logger.info(
                "%s: %d rules run in %d generations in %.1fs",
                search_mode,
                evolution.rules_run,
                evolution.generations,
                elapsed_seconds_by_stage[f"evolution_{rule_name}"],
            )
            evolution_records[rule_name] = {
                "search_mode": search_mode,
                "rule_budget": evolution.budget,
                "rules_run": evolution.rules_run,
                "rules_run_on_the_shared_evaluator": evolution.rules_run_on_the_shared_evaluator,
                "budget_reached": evolution.budget_reached,
                "scoring_request_count": evolution.scoring_requests,
                "generation_count": evolution.generations,
                "candidate_count_handed_to_selection": len(evolution.candidates),
                "seconds": elapsed_seconds_by_stage[f"evolution_{rule_name}"],
                "history": evolution.history,
            }
            if not evolution.candidates:
                logger.warning("%s: no valid rule was found", search_mode)
                continue
            candidates_by_rule_name[rule_name] = [genome for genome, _ in evolution.candidates]
            handed_over_by_rule_name[rule_name] = evolution.handed_over
            method_by_rule_name[rule_name] = ("evolution", None)
    return MetaTrainingSearches(
        seed_tuning=seed_tuning,
        random_search=random_search,
        evolution_records=evolution_records,
        candidates_by_rule_name=candidates_by_rule_name,
        method_by_rule_name=method_by_rule_name,
        handed_over_by_rule_name=handed_over_by_rule_name,
    )


def problem_families_by_set(problem_sets: Dict[str, ProblemSet], selection_problem_set: str) -> Dict[str, List[str]]:
    """``problem_families_by_set`` of candidates.json.gz: the family of every problem of the meta-training set and of
    the selection problem set, in the order of the problems."""
    return {
        set_name: [problem.family for problem in problem_sets[set_name].problems]
        for set_name in dict.fromkeys(("meta_training", selection_problem_set))
    }


def candidate_record(
    index: int,
    scored_rule: ScoredRule,
    selection_score: RuleScore,
    value_on_selection_problems: float,
    seed_signatures: Iterable[Tuple],
) -> Dict:
    """One entry of ``candidates`` in candidates.json.gz: the candidate at place ``index`` of its method, with
    ``scored_rule`` as the method ranked it on the meta-training problems, ``selection_score`` its score on the
    selection problems and ``value_on_selection_problems`` the selection value that selection gave it. It reads the
    genome and the scores and changes neither."""
    genome = scored_rule.genome
    return {
        "index": index,
        "order_of_appearance": scored_rule.order_of_appearance,
        "genome": genome_record(genome),
        "rule": describe_update_rule(genome),
        "complexity": rule_complexity(genome),
        "is_structurally_new": is_structurally_new(genome, seed_signatures),
        "structure_signature": structure_signature(genome),
        "structure_signature_sha256": structure_signature_sha256(genome),
        "content_key": rule_content_key(genome),
        "content_key_sha256": content_key_sha256(genome),
        "meta_training": score_record(scored_rule.score, scored_rule.selection_value),
        "selection": score_record(selection_score, value_on_selection_problems),
    }


def candidate_records_by_method(
    searches: MetaTrainingSearches,
    selection_scores_by_rule_name: Dict[str, List[RuleScore]],
    method_records: Dict[str, Dict],
    seed_signatures: Iterable[Tuple],
) -> Dict[str, Dict]:
    """``methods`` of candidates.json.gz, in the order of selection.json["methods"]. Raises RuntimeError when the
    scored rules that a method kept are not its candidates in their order, or when their number is not the number of
    its selection scores and of its selection values."""
    methods = {}
    for rule_name, genomes in searches.candidates_by_rule_name.items():
        handed_over = searches.handed_over_by_rule_name[rule_name]
        selection_scores = selection_scores_by_rule_name[rule_name]
        method_record = method_records[rule_name]
        selection_values = method_record["selection_values"]
        if not len(handed_over) == len(genomes) == len(selection_scores) == len(selection_values):
            raise RuntimeError(
                f"{rule_name}: {len(handed_over)} kept scored rules, {len(genomes)} candidates,"
                f" {len(selection_scores)} selection scores and {len(selection_values)} selection values"
            )
        if any(scored_rule.genome is not genome for scored_rule, genome in zip(handed_over, genomes)):
            raise RuntimeError(f"{rule_name}: the kept scored rules are not the candidates in their order")
        methods[rule_name] = {
            "method": method_record["method"],
            "seed_rule": method_record["seed_rule"],
            "search_mode": method_record["search_mode"],
            "selected_candidate_index": method_record["selected_candidate_index"],
            "candidates": [
                candidate_record(index, scored_rule, selection_score, selection_values[index], seed_signatures)
                for index, (scored_rule, selection_score) in enumerate(zip(handed_over, selection_scores))
            ],
        }
    return methods


def _write_candidates_file(
    output_dir: str,
    problem_sets: Dict[str, ProblemSet],
    selection_problem_set: str,
    searches: MetaTrainingSearches,
    selection_scores_by_rule_name: Dict[str, List[RuleScore]],
    method_records: Dict[str, Dict],
    seed_signatures: Iterable[Tuple],
) -> None:
    """Write candidates.json.gz after selection.json and rules.pkl. Recording never stops the run. Each SHA-256 is
    computed on its own, so that a file that cannot be read leaves the other two. When a SHA-256 cannot be computed
    or building or writing the record raises, the file holds the text of the first error (``recording_error``), an
    empty ``methods`` and the other keys as far as they were computed (null otherwise), and a warning says so. When
    even that file cannot be written, a partly written file is removed and a warning names both errors and says that
    the run goes on without the file."""
    path = os.path.join(output_dir, CANDIDATES_FILE_NAME)
    record: Dict = dict.fromkeys(CANDIDATES_KEYS)
    error_texts: List[str] = []
    for key, file_name in FILE_NAME_BY_CANDIDATES_SHA256_KEY.items():
        try:
            record[key] = file_sha256(os.path.join(output_dir, file_name))
        except Exception as error:
            error_texts.append(_error_text(error))
    try:
        record["selection_problem_set"] = selection_problem_set
        record["problem_families_by_set"] = problem_families_by_set(problem_sets, selection_problem_set)
        if not error_texts:
            record["methods"] = candidate_records_by_method(
                searches, selection_scores_by_rule_name, method_records, seed_signatures
            )
            write_gzipped_json(path, record)
            return
    except Exception as error:
        error_texts.append(_error_text(error))
    record["recording_error"] = error_texts[0]
    record["methods"] = {}
    try:
        write_gzipped_json(path, record)
    except Exception as error:
        try:
            os.remove(path)
        except OSError:
            pass
        logger.warning(
            "the candidates could not be recorded (%s) and %s could not be written, the run goes on without it: %s",
            record["recording_error"],
            CANDIDATES_FILE_NAME,
            _error_text(error),
        )
        return
    logger.warning(
        "the candidates could not be recorded; %s holds the error: %s", CANDIDATES_FILE_NAME, record["recording_error"]
    )


def _select_rules(
    args: argparse.Namespace,
    problem_sets: Dict[str, ProblemSet],
    searches: MetaTrainingSearches,
    elapsed_seconds_by_stage: Dict[str, float],
) -> Tuple[Dict[str, object], Dict]:
    """Step 4 of the module docstring: select one rule per method by the same procedure for every method,
    check the selected rules at the long horizon and write selection.json, rules.pkl and candidates.json.gz.
    Return the rules and the contents of selection.json; the records of the evolutions get the description of
    their rule."""
    stage_start_time = time.perf_counter()
    seed_tuning = searches.seed_tuning
    seed_signatures = {structure_signature(seed) for seed in seed_tuning.tuned_seeds.values()}
    selection_problem_set = "selection" if problem_sets["selection"].problems else "meta_training"
    selection_problems = problem_sets[selection_problem_set].problems
    rules: Dict[str, object] = {}
    method_records: Dict[str, Dict] = {}
    selection_scores_by_rule_name: Dict[str, List[RuleScore]] = {}
    with RuleEvaluator(selection_problems, args.steps, args.workers, args.scoring_path) as selection_evaluator:
        for rule_name, rule_candidates in searches.candidates_by_rule_name.items():
            selected_rule, selection_record, selection_scores = select_on_problems_with_scores(
                rule_candidates, selection_evaluator, args.selection_objective, seed_tuning.standardization
            )
            rules[rule_name] = selected_rule
            selection_scores_by_rule_name[rule_name] = selection_scores
            method, seed_rule = searches.method_by_rule_name[rule_name]
            method_records[rule_name] = {
                **_selected_rule_record(rules[rule_name], method, seed_rule, seed_signatures, seed_tuning),
                "search_mode": searches.evolution_records.get(rule_name, {}).get("search_mode"),
                **selection_record,
            }
    best_tuned_seed = resolve_best_tuned_seed(method_records)
    long_horizon_check = None
    long_horizon_check_on_retuning_problems = None
    if args.long_horizon_steps != args.steps:
        long_horizon_check = {
            **check_rules_at_horizon(
                rules, selection_problems, args.long_horizon_steps, args.workers, args.scoring_path
            ),
            "problem_set": selection_problem_set,
        }
        retuning_problems = problem_sets["retuning"].problems
        if retuning_problems:
            long_horizon_check_on_retuning_problems = {
                **check_rules_at_horizon(
                    rules, retuning_problems, args.long_horizon_steps, args.workers, args.scoring_path
                ),
                "problem_set": "retuning",
            }
        for check in (long_horizon_check, long_horizon_check_on_retuning_problems):
            if check is not None and check["rules_not_valid"]:
                logger.warning(
                    "not valid at %d steps on the %s problems: %s",
                    args.long_horizon_steps,
                    check["problem_set"],
                    ", ".join(check["rules_not_valid"]),
                )
    elapsed_seconds_by_stage["selection"] = time.perf_counter() - stage_start_time
    selection = {
        "selection_problem_set": selection_problem_set,
        "selection_objective": args.selection_objective,
        "score_field": SCORE_FIELD_BY_SELECTION_OBJECTIVE[args.selection_objective],
        "fixed_weighting": {"center": seed_tuning.standardization.center, "scale": seed_tuning.standardization.scale},
        "methods": method_records,
        "best_tuned_seed": best_tuned_seed,
        "primary_candidate": {
            "rule": PRIMARY_CANDIDATE,
            "available": PRIMARY_CANDIDATE in rules,
            "valid_on_selection_problems": (
                not method_records[PRIMARY_CANDIDATE]["no_candidate_valid"] if PRIMARY_CANDIDATE in rules else None
            ),
        },
        "long_horizon_check": long_horizon_check,
        "long_horizon_check_on_retuning_problems": long_horizon_check_on_retuning_problems,
    }
    write_json(os.path.join(args.output_dir, SELECTION_FILE_NAME), selection)
    with open(os.path.join(args.output_dir, RULES_FILE_NAME), "wb") as handle:
        pickle.dump(rules, handle)
    _write_candidates_file(
        args.output_dir,
        problem_sets,
        selection_problem_set,
        searches,
        selection_scores_by_rule_name,
        method_records,
        seed_signatures,
    )
    for rule_name, evolution_record in searches.evolution_records.items():
        if rule_name in rules:
            evolution_record["rule"] = method_records[rule_name]["rule"]
            evolution_record["rule_is_structurally_new"] = method_records[rule_name]["is_structurally_new"]
            evolution_record["rule_complexity"] = method_records[rule_name]["complexity"]
    return rules, selection


def _compare_selected_rules(
    args: argparse.Namespace,
    problem_sets: Dict[str, ProblemSet],
    rules: Dict[str, object],
    selection: Dict,
    candidate_names: List[str],
    tuned_seed_names: List[str],
) -> Dict[str, Dict]:
    """The first comparison of step 5 of the module docstring: every selected rule as it is, on all held-out
    problems at both horizons, with the rules marked that failed a check before held-out scoring. At
    ``--steps`` the check is the selection, on the training families; at ``--long-horizon-steps`` it is
    ``long_horizon_check`` on the training families and ``long_horizon_check_on_retuning_problems`` on the
    held-out families."""
    selection_problem_set = selection["selection_problem_set"]
    failed_selections = [name for name, record in selection["methods"].items() if record["no_candidate_valid"]]
    check_at_each_horizon = {
        args.steps: (
            {family: failed_selections for family in args.training_families},
            f"selection at {args.steps} steps on the {selection_problem_set} problems",
        )
    }
    if args.long_horizon_steps != args.steps:
        rules_not_valid_by_family: Dict[str, List[str]] = {}
        problem_set_texts = []
        for check in (selection["long_horizon_check"], selection["long_horizon_check_on_retuning_problems"]):
            if check is not None:
                rules_not_valid_by_family.update(check["rules_not_valid_by_family"])
                problem_set_texts.append(f"the {check['problem_set']} problems ({', '.join(check['families'])})")
        check_at_each_horizon[args.long_horizon_steps] = (
            rules_not_valid_by_family,
            f"check at {args.long_horizon_steps} steps on {' and on '.join(problem_set_texts)}",
        )
    return _comparisons_at_both_horizons(
        args,
        rules,
        problem_sets["held_out"].problems,
        candidate_names,
        tuned_seed_names,
        args.training_families,
        check_at_each_horizon,
    )


def _compare_with_retuned_update_scales(
    args: argparse.Namespace,
    problem_sets: Dict[str, ProblemSet],
    rules: Dict[str, object],
    candidate_names: List[str],
    tuned_seed_names: List[str],
) -> Tuple[Dict[str, Dict], Dict[str, Dict]]:
    """The second comparison of step 5 of the module docstring: for every held-out family, retune the update
    scale of every rule on the retuning problems of the family, check the retuned rules at the long horizon and
    compare them on the held-out problems of the family. Return ``update_scale_retuning`` and
    ``comparison_update_scale_retuned``."""
    comparison_update_scale_retuned: Dict[str, Dict] = {}
    update_scale_retuning: Dict[str, Dict] = {}
    for family in args.held_out_families:
        retuning_problems = problem_sets["retuning"].problems_of_family(family)
        if not retuning_problems:
            continue
        with RuleEvaluator(retuning_problems, args.steps, args.workers, args.scoring_path) as retuning_evaluator:
            retuned_rules, retuning_record_by_rule = retune_update_scales(
                rules, retuning_evaluator, args.selection_objective
            )
        retuned_long_horizon_check = None
        if args.long_horizon_steps != args.steps:
            retuned_long_horizon_check = {
                **check_rules_at_horizon(
                    retuned_rules, retuning_problems, args.long_horizon_steps, args.workers, args.scoring_path
                ),
                "problem_set": "retuning",
            }
        update_scale_retuning[family] = {
            "rules": retuning_record_by_rule,
            "rules_with_best_factor_at_grid_edge": [
                name for name, record in retuning_record_by_rule.items() if record["best_factor_is_at_grid_edge"]
            ],
            "long_horizon_check": retuned_long_horizon_check,
        }
        check_at_each_horizon = {
            args.steps: (
                {family: [name for name, record in retuning_record_by_rule.items() if not record["has_valid_factor"]]},
                f"update-scale retuning at {args.steps} steps on the retuning problems of {family}",
            )
        }
        if retuned_long_horizon_check is not None:
            check_at_each_horizon[args.long_horizon_steps] = (
                retuned_long_horizon_check["rules_not_valid_by_family"],
                f"check at {args.long_horizon_steps} steps on the retuning problems of {family}",
            )
        comparison_update_scale_retuned[family] = _comparisons_at_both_horizons(
            args,
            retuned_rules,
            problem_sets["held_out"].problems_of_family(family),
            candidate_names,
            tuned_seed_names,
            [family],
            check_at_each_horizon,
        )
    return update_scale_retuning, comparison_update_scale_retuned


def _print_run_results(args: argparse.Namespace, summary: Dict, candidate_names: List[str]) -> None:
    """Print the selected evolved rules, the selection failures, the comparisons and the primary analysis."""
    selection = summary["selection"]
    selection_problem_set = selection["selection_problem_set"]
    for rule_name, evolution_record in summary["evolutions"].items():
        print(
            f"\n{rule_name} ({evolution_record['search_mode']}; {evolution_record['rules_run']} of"
            f" {evolution_record['rule_budget']} rules run in {evolution_record['generation_count']} generations;"
            f" structurally new: {evolution_record.get('rule_is_structurally_new', 'no rule')}):"
        )
        print(evolution_record.get("rule", "no valid rule was found"))
    print(
        f"\nbest tuned seed rule on the {selection_problem_set} problems: {selection['best_tuned_seed']['rule']}"
        f" (one of {len(selection['best_tuned_seed']['rules_considered'])} tuned seed rules)"
    )
    failed_selections = [name for name, record in selection["methods"].items() if record["no_candidate_valid"]]
    if failed_selections:
        print(f"no candidate valid on the {selection_problem_set} problems: {', '.join(failed_selections)}")
    for check in (selection["long_horizon_check"], selection["long_horizon_check_on_retuning_problems"]):
        for family, rules_not_valid in ({} if check is None else check["rules_not_valid_by_family"]).items():
            if rules_not_valid:
                print(
                    f"not valid at {args.long_horizon_steps} steps on the {check['problem_set']} problems of {family}:"
                    f" {', '.join(rules_not_valid)}"
                )
    for horizon_name, horizon_comparison in summary["comparison"].items():
        _print_comparison(horizon_name, horizon_comparison, args.selection_objective, candidate_names)
    for family, family_comparison in summary["comparison_update_scale_retuned"].items():
        rules_at_grid_edge = summary["update_scale_retuning"][family]["rules_with_best_factor_at_grid_edge"]
        if rules_at_grid_edge:
            print(
                f"\nupdate scale on {family} still at the end of the extended grid for: {', '.join(rules_at_grid_edge)}"
            )
        for horizon_name, horizon_comparison in family_comparison.items():
            _print_comparison(
                f"{horizon_name}, update scale retuned on {family}",
                horizon_comparison,
                args.selection_objective,
                candidate_names,
            )
    _print_primary_analysis(summary["primary_analysis"])
    print(f"\ntotal {summary['seconds']['total']:.0f}s; results in {args.output_dir}")


def run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> Dict:
    """Run the protocol of the module docstring with resolved arguments and return the summary.

    The code record of protocol.json is read first, before the problems are drawn: a run has then loaded every
    repository module that it loads. The run expects that code until it ends (``code_expectation`` and
    ``update_rule_evaluation.expecting_code``), also when it raises."""
    run_start = time.perf_counter()
    source_files = loaded_source_files()
    code = code_state(args.config_file, source_files)
    with expecting_code(code_expectation(code)):
        return _run_with_the_code_record(args, parser, run_start, source_files, code)


def _run_with_the_code_record(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    run_start: float,
    source_files: List[str],
    code: Dict,
) -> Dict:
    """``run`` after the code record ``code`` of ``source_files`` is read."""
    elapsed_seconds_by_stage: Dict[str, float] = {}

    problem_sets = draw_problem_sets(
        args.training_families,
        args.held_out_families,
        args.meta_training_problems,
        args.selection_problems,
        args.held_out_problems,
        args.retuning_problems,
        args.task_seed,
    )
    all_problems = [problem for problem_set in problem_sets.values() for problem in problem_set.problems]
    check_horizons(parser, args, all_problems)
    prepare_output_directory(args.output_dir)
    protocol = _write_protocol(args, problem_sets, all_problems, code)
    _seed_everything(args.search_seed)

    searches = _search_on_meta_training(args, problem_sets, elapsed_seconds_by_stage)
    rules, selection = _select_rules(args, problem_sets, searches, elapsed_seconds_by_stage)

    # Held-out problems: nothing above this line has seen them.
    candidate_names = [name for name in RULE_NAME_BY_SEARCH_MODE.values() if name in rules]
    tuned_seed_names = [name for name in tuned_seed_rule_names() if name in rules]
    stage_start_time = time.perf_counter()
    comparison = _compare_selected_rules(args, problem_sets, rules, selection, candidate_names, tuned_seed_names)
    elapsed_seconds_by_stage["held_out_comparison"] = time.perf_counter() - stage_start_time
    stage_start_time = time.perf_counter()
    update_scale_retuning, comparison_update_scale_retuned = _compare_with_retuned_update_scales(
        args, problem_sets, rules, candidate_names, tuned_seed_names
    )
    elapsed_seconds_by_stage["retuned_comparison"] = time.perf_counter() - stage_start_time

    all_comparisons = list(comparison.values()) + [
        horizon_comparison
        for family_comparison in comparison_update_scale_retuned.values()
        for horizon_comparison in family_comparison.values()
    ]
    largest_holm_family_size = add_holm_adjustment(all_comparisons)
    primary_analysis = primary_analysis_result(
        protocol["primary_analysis"],
        comparison.get(protocol["primary_analysis"]["comparison"]),
        selection["best_tuned_seed"]["rule"],
        selection["methods"],
    )
    code_at_end = code_state(args.config_file, source_files)
    differences = code_differences(protocol["code"], code_at_end)
    if differences:
        logger.warning("the code changed during the run: %s", ", ".join(differences))
    elapsed_seconds_by_stage["total"] = time.perf_counter() - run_start

    per_problem = {
        "comparison": _split_off_per_problem_values(comparison),
        "comparison_update_scale_retuned": {
            family: _split_off_per_problem_values(family_comparison)
            for family, family_comparison in comparison_update_scale_retuned.items()
        },
    }
    with gzip.open(os.path.join(args.output_dir, PER_PROBLEM_FILE_NAME), "wt") as handle:
        json.dump(json_ready(per_problem), handle, separators=(",", ":"), allow_nan=False)
    random_search = searches.random_search
    summary = {
        "protocol": protocol,
        "selection": selection,
        "file_sha256_before_the_held_out_problems": _sha256_by_file_name(
            args.output_dir, FILE_NAMES_BEFORE_THE_HELD_OUT_PROBLEMS
        ),
        "code_at_end": code_at_end,
        "code_changed_during_run": bool(differences),
        "code_differences": differences,
        "seed_rule_tuning": searches.seed_tuning.tuning_record_by_seed_rule,
        "seed_rule_tuning_rules_run": searches.seed_tuning.rules_run,
        "random_search": {
            "rule_budget": random_search.budget,
            "rules_run": random_search.rules_run,
            "rules_run_on_the_shared_evaluator": random_search.rules_run_on_the_shared_evaluator,
            "seconds": elapsed_seconds_by_stage["random_search"],
            "by_seed_rule": random_search.record_by_seed_rule,
        },
        "evolutions": searches.evolution_records,
        "comparison": comparison,
        "update_scale_retuning": update_scale_retuning,
        "comparison_update_scale_retuned": comparison_update_scale_retuned,
        "primary_analysis": primary_analysis,
        "largest_holm_family_size": largest_holm_family_size,
        "seconds": elapsed_seconds_by_stage,
    }
    # Every paired test is kept here: about 2.6 MB with the default families and search modes, a size set by the
    # number of rules, families and score fields, not by the problem counts. The per-problem values behind the
    # tests are in PER_PROBLEM_FILE_NAME.
    write_json(os.path.join(args.output_dir, SUMMARY_FILE_NAME), summary)
    _print_run_results(args, summary, candidate_names)
    return summary


def main(argument_list: Optional[Sequence[str]] = None) -> Dict:
    """Run from the command line, or from ``argument_list`` in place of ``sys.argv[1:]``; return the summary.

    The run seeds the global generators of Python, NumPy and torch; their states are restored when it ends,
    so a run inside another program leaves them as they were.
    """
    parser = build_argument_parser()
    args = resolve_arguments(parser, parser.parse_args(argument_list))
    python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        return run(args, parser)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    # The models have a few hundred parameters: more intra-op threads cannot make a step faster.
    torch.set_num_threads(1)
    main()
