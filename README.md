# Learning to Learn: Memory-Guided Evolution of Computation Graphs via Self-Compressing Fitness-Regularized Latent Space

## Contents
- [Setup and Tests](#setup-and-tests)
- [Existing Literature](#existing-literature)
  - [Neural Architecture Search](#neural-architecture-search)
- [Proposed Solution](#proposed-solution)
  - [Multi-Objective Fitness (Pareto Optimization)](#multi-objective-fitness-pareto-optimization)
  - [Canonicalized Metrics for Surrogate Guidance](#canonicalized-metrics-for-surrogate-guidance)
  - [Stabilizing Graph Decoding](#stabilizing-graph-decoding)
  - [Module Freeze Scheduling](#module-freeze-scheduling)
  - [Graph-VAE Offspring and Planned Cross-Species Crossover](#graph-vae-offspring-and-planned-cross-species-crossover)
  - [Other explanations to incorporate](#other-explanations-to-incorporate-todo)
- [Update-Rule Search](#update-rule-search-added-25-december-2026)
  - [Why it exists](#why-it-exists)
  - [What it is](#what-it-is)
  - [Results of the confirmatory runs (commit 35d7cab)](#results-of-the-confirmatory-runs-commit-35d7cab)
  - [Results on the first benchmark (commit 57d8c65)](#results-on-the-first-benchmark-commit-57d8c65)
  - [Graph VAE on update-rule graphs](#graph-vae-on-update-rule-graphs)
- [History](#history)
- [Other Papers that Might be Useful](#other-papers-that-might-be-useful)
- [Abbreviations](#abbreviations)
- [References](#references)

## Setup and Tests
The code is tested with Python 3.12.3 on Linux x86-64 with the CPU build of PyTorch 2.15.0. It does not use a GPU.
On 25 December 2026 the tests and a small update-rule search also passed under Python 3.13.18 with the newest versions that `requirements.txt` allowed (numpy 2.5.5, scipy 1.18.1), and the search gave the same numbers as under Python 3.12.

```
python3.12 -m venv .venv && source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt -c constraints-py312-cpu.txt
python -m pytest -q
```

- `constraints-py312-cpu.txt` lists the package versions with which the tests pass and with which the results in this README were produced. On another platform or Python version, install `requirements.txt` without it.
- Without the extra index, `pip` installs the CUDA build of PyTorch on Linux: about 3.2 GB of packages in place of 0.44 GB (resolver dry runs on 25 December 2026, when `requirements.txt` also held `mlflow`, which pulls in `pandas`).
- `requirements.txt` holds `torch<2.16`.
PyTorch 2.16.0 has no `torch.jit.script`, which `torch_geometric` 2.8.1 calls when it is imported, so `search_space_compression.py` (the graph VAE) and `update_rule_vae_bridge.py` cannot be imported under it.
- The tests need no generated files and write nothing into the repository.
- `.github/workflows/ci.yml` runs the formatters in check mode, a check for undefined names and star imports (`ruff check --select F821,F811,F823,F403,F405 .`), the tests, `--help` of every entry point and a small run of the update-rule search on every pull request and on every push to `main` or to a `claude/` branch.
A second job installs the newest package versions that `requirements.txt` allows, without the constraints file, and runs the tests under Python 3.12 and 3.13 every Monday.

## Existing Literature
### Neural Architecture Search
- Limitations of current methods
  - Limited adaptability: The final solution is static (even ones with continued online learning have a static learning paradigm)
  - Most focus only on topology and/or weights
     - “Such experimental trials convinced us that to solve the [Neural Architecture Search] dilemma, the connectionist paradigm alone is not adequate.” [1](#references)
  - Weight sharing speeds up the search by letting candidate architectures share weights, so that they are trained together, but "there is evidence that [weight sharing] inhibits the search for optimal architectures (Yu et al., 2020)" [5](#references); this may apply only under some circumstances ([5](#references) does not qualify the claim).
  - Can take a while to find solution
     - [5](#references) addresses this by scoring untrained networks: on one mini-batch it records which rectified linear units each input switches on, builds a kernel from the Hamming distances between these binary codes and uses the log-determinant of the kernel as the score (the first arXiv version compared Jacobians of the network output instead). The search samples N untrained networks and keeps the highest-scoring one without training any of them. Kendall’s Tau correlation coefficient, which measures the strength and direction of association between two variables, shows how well the score agrees with the accuracy after training.
     [5](#references) reports results up to ImageNet16-120 and one plot on ImageNet (scored on a mini-batch of ImageNette2, a 10-class subset of ImageNet) and limits its scope to convolutional image classifiers; it is uncertain whether the score works for harder tasks.
     It also remains to be seen whether it can be used for an unsupervised context.
     It might be adaptable to reinforcement learning but that has not been shown and could prove unstable due to the general sparsity of signal in the reinforcement context.
     Kim et al. adapt the score to spiking neural networks: they normalize the Hamming distance for the sparsity of the spike patterns ([61](#references)).

## Proposed Solution
### Multi-Objective Fitness (Pareto Optimization)

A central innovation is the use of **Pareto-based multi-objective optimization** for evaluating and selecting candidate networks.
Each network (or "individual") in the population is evaluated on multiple objectives rather than a single metric.
One set of objectives reflects task performance and another reflects cost: in the update-rule search (`evolve_update_rules.py`) the cost is rule complexity, the number of hidden nodes and enabled connections that affect the rule's outputs.
Instead of combining these objectives into a single weighted fitness score, the algorithm employs **Pareto ranking** via non-dominated sorting: an individual is considered fitter if it is *Pareto-superior*-that is, better in at least one objective without being worse in any other-compared to others in the population ([53](#references)).

Pareto-based selection identifies in each generation a **Pareto front**: the solutions that no other member of the population dominates, each a different balance of objectives (for example, one network might be small but less accurate, while another is larger but more accurate).
This approach is meant to bring several advantages for evolving learning systems:

* **Robust, Generalizable Solutions (hypothesis):**
The hypothesis is that multi-objective evolution produces more robust models than optimizing a single metric; this project has not tested it.
Non-dominated sorting ranks every genome of a better Pareto front above every genome of a worse one, so no single trade-off decides between fronts ([53](#references)); within a front, the update-rule search breaks ties by its selection objective rather than by NSGA-II's crowding distance.
The update-rule search does not save its fronts.
* **Favoring Minimal Architectures:**
By treating cost as an objective to minimize (rule complexity in the update-rule search), the evolution **favors cheaper networks among otherwise equal ones**; the hope is that the smallest networks that still perform well follow the spirit of the minimum description length (MDL) principle: choose the model that gives the shortest description of the data ([55](#references)).
The smallest networks that still perform well can be seen as what this README calls **minimum description estimates (MDEs)** of the task.
The hope is that MDEs are also easier to interpret, because they keep only the components that a given function or behavior needs.
* **No Manual Tuning of Trade-offs:**
Pareto ranking needs no weights to order the fronts (such as how much to penalize complexity); within a front, and for the reported genome, a fixed rule still decides (the selection objective).
Instead of a single "optimal" network according to a weighted sum, non-dominated sorting yields in each generation a set of networks that no other member of the population dominates, which captures different compromises ([53](#references)); each run still reports one best genome: among the candidates that were best on the meta-training problems, the one with the best selection objective on the separate selection problems.
This is especially useful in research contexts, where one might prefer simpler models for interpretation unless complexity is absolutely required for performance.

In summary, multi-objective evolutionary selection makes the project optimize not only for how well a network learns, but also for its cost: rule complexity in the update-rule search.
The aim is to keep solutions from bloating and to steer evolution toward networks that **perform well at low cost**; whether it does so has not been measured.

### Canonicalized Metrics for Surrogate Guidance

The Pareto sorter stays weight-free, but the surrogate (Graph-VAE + predictor) must predict metrics whose raw scales differ.
Two mechanisms of `OnlineTrainer` (in `search_space_compression.py`) keep the surrogate's fitness loss well-behaved:

- **Signed log-space distances:**
Each metric advertises a best value (typically 0).
Before computing the surrogate loss raw scores are converted to `sign(value - best_value) * log1p(|value - best_value|)` (`metrics.canonical_log_distance`), compressing large ranges so that the standardized objectives and the rule complexity that `scripts/evaluate_latent_guidance.py` predicts are on more similar scales.
- **Per-metric guidance weights:**
Metrics also expose a guidance weight that scales their contribution to the surrogate's fitness loss (at present every metric has weight 1).
Pareto ranking remains unbiased; the weights only affect how the surrogate is trained.

### Stabilizing Graph Decoding

The teacher-forced attribute pass is there because the attr-name GRU kept collapsing to immediate `<EOS>` tokens once the latent ARD mask pruned dimensions: nodes were still emitted, but their hyperparameter dictionaries were empty so the replay buffer of the TorchScript pipeline (see [History](#history)) could not rebuild optimizers.
Attribute values are only reconstructed after the GRU first names a field, so without positive supervision the sampler never leaves `<EOS>` and the reconstruction loss silently goes to zero.
Teacher forcing injects real attribute-name sequences so the decoder keeps emitting optimizer knobs while also keeping the node stop head synchronized with the enforced `min_pin_nodes`/required-IO quotas:

- The shared attribute vocabulary assigns explicit `<SOS>`/`<EOS>` tokens and exposes helpers that serialize the attributes of each node into deterministic name sequences.
  These targets supervise the attr-name GRU whenever ground-truth graphs exist.
- The graph decoder optionally consumes those targets, drives the GRU with embedded ground-truth tokens, and accumulates a per-step cross-entropy loss.
- The trainer groups batched node attributes, builds the token targets, passes them through the VAE and blends the decoder’s cross-entropy into the feature reconstruction term.
- During that same pass the node-loop stop head is clamped to the larger of the teacher-provided node count and the enforced `min_pin_nodes`/IO quota, ensuring the decoder still synthesizes enough input/output pins even when the teacher graph has fewer nodes than the quota (mirrors `test_graph_decoder_teacher_forcing_extends_minimum_nodes` in `tests/test_search_space_compression.py`).

### Module Freeze Scheduling

`OnlineTrainer` (in `search_space_compression.py`) can rotate which submodules receive gradients each epoch to keep the decoder from collapsing while the surrogate heads learn.
Set it with `OnlineTrainer.configure_module_freeze_cycle` and `OnlineTrainer.module_freeze_verbose` (no script of the repository sets them):

- `configure_module_freeze_cycle` accepts a comma-separated list of phases (or a sequence of phases).
Each phase is a `+`-delimited set of module aliases drawn from `{encoder, decoder, fitness}` (`all`/`*` expand to every available module).
Example: `configure_module_freeze_cycle("decoder,encoder+fitness,all")` spends one epoch on decoder-only updates, the next on encoder+fitness and the third on a full joint update before repeating.
- `module_freeze_verbose = True` logs the active phase at the start of every epoch so you can correlate empty-graph spikes with a specific training slice.
The active phase also reaches the progress callback (`active_modules`) and the epoch log line (`active=...`) that `OnlineTrainer.train` writes with `verbose=True`, its default.
- `attr_type_mismatch_skips` (in the progress callback, which gets `None` for 0, and in the epoch log line when it is above 0) tracks how many nodes in that epoch skipped teacher-forced attribute/name/value supervision because the decoder predicted the wrong node type compared to the teacher graph’s `node_types`.
When this value spikes, the attr-name RNN is being asked to learn for nodes whose type is already incorrect, so the trainer withholds the loss instead of teaching the RNN the attribute names of one node type for a node of another type; a falling value indicates that the decoder predicts node types correctly before it emits attributes.

Leaving the cycle unset (the default) trains every module in every epoch.
`OnlineTrainer.teacher_force_pass` unfreezes all modules, so that its rehearsal updates the entire stack regardless of the cycle; the next epoch of `OnlineTrainer.train` returns to the cycle (no script of the repository calls `teacher_force_pass`).
The rehearsal minimizes the two reconstruction losses alone, without the KL, fitness and Weisfeiler–Lehman alignment terms of `OnlineTrainer.train`.
It multiplies the teacher-forced losses of node types, attribute names, attribute values and attribute value lengths by `teacher_force_weight` (2.0 by default; `OnlineTrainer.train` uses 1).
It rehearses the graphs of `extra_graphs` (dictionaries with the keys `node_types`, `edge_index` and `node_attributes`, as the decoder returns them) together with the stored graphs.

### Graph-VAE Offspring and Planned Cross-Species Crossover

Another part of the project is a variational autoencoder (VAE) meant to allow structural recombination of network architectures without aligning their genes.
Traditional neuroevolution methods like NEAT ([62](#references)) use crossover within the same "species" of networks and rely on aligning connection genes by their historical markings (innovation numbers) to recombine two parents.
Those methods struggle to recombine vastly different topologies because the correspondence between parts of two very different networks is ambiguous.
The approach addresses this by **learning a continuous encoding of network graphs** with a variational autoencoder for directed acyclic graphs.
It follows D-VAE ([59](#references)) in decoding a graph node by node, but unlike the decoder of D-VAE it does not update the state of a node over the edges decoded into it.
Its stop, type and edge decisions depend on the states of a GRU that starts from a projection of the latent and, with `feed_node_types` (which `scripts/evaluate_latent_guidance.py` sets), reads at each node that projection and the type of the node before.
The decoded edges, or the target edges under teacher forcing, enter neither the GRU state nor the node embeddings of the node loop; after the last node, graph deconvolution layers (`gdn_layers`) refine the node embeddings along them, and only the attribute heads read the refined embeddings.
It is in the line of GraphVAE ([54](#references)), which encodes and generates small molecular graphs.
It has two encoders.
The default of `GraphEncoder` (`message_passing="attention"`) attends, like DAGNN's aggregator ([60](#references)), over each node's predecessors, but it also attends over the node itself and updates all nodes at once from the previous layer, as a graph attention layer ([65](#references)) does, rather than in topological order as DAGNN does; it then takes the mean of the node states.
The other (`"asynchronous"`, the default of `scripts/evaluate_latent_guidance.py`) follows the encoder of D-VAE (section 3.1 of [59](#references)): once the states of all predecessors of a node are known, a GRU cell computes the node's state from its features and the gated sum of their states, and the state of an added ending node, which the nodes without successors feed, is the state of the graph.
Networks of entirely different designs then share one latent space, in which they could **mate** by recombining their latent codes.
This is not implemented yet: `scripts/evaluate_latent_guidance.py` decodes each proposal from one latent (the latent of one of the best valid training rules, that latent plus Gaussian noise, that latent plus less noise moved downhill on the predicted value or a sample around the training latents).

The implemented module (called *SelfCompressingFitnessRegularizedDAGVAE*, in [`search_space_compression.py`](search_space_compression.py)) is meant to act as a **generative recombination mechanism** or a "cross-species mating system" for networks; at present only `scripts/evaluate_latent_guidance.py` uses it, to decode single latents:

* **Graph Encoding and Decoding:**
The VAE encodes computation graphs into a continuous latent vector space and decodes a latent vector back into a graph, one node at a time, up to a fixed maximum number of nodes (`GraphDecoder.max_nodes`, at least 250).
This gives networks of different topologies one common representation. Mapping graphs to a continuous latent space and back follows D-VAE ([59](#references)) and GraphVAE ([54](#references)); GraphVAE's decoder instead outputs a whole probabilistic graph (all nodes and edges, up to a predefined maximum number of nodes) in one pass.
* **Fitness-Regularized Compression:**
The VAE's training is not just a standard graph autoencoding.
It is **regularized with fitness prediction**: part of the VAE's objective is to predict the network's metrics from the latent encoding (in `scripts/evaluate_latent_guidance.py` the standardized final validation loss and training-loss area of a rule and its complexity).
This means the VAE is encouraged to organize the latent space such that important features (those that correlate with high fitness) are captured in the representation.
Dimensions of the latent vector that do not contribute to explaining variation in performance tend to be pruned out automatically (using techniques like Automatic Relevance Determination).
The intended result is a compressed, fitness-informed search space: a smooth landscape where distances reflect differences in network capability. At commit `57d8c65` the latent fitness head ranked held-out update rules no better than a ridge regression on six graph counts (see [Graph VAE on update-rule graphs](#graph-vae-on-update-rule-graphs)).
* **Convex ICNN Guidance:**
To keep latent descent smooth, the VAE’s fitness head itself is an Input Convex Neural Network (ICNN) ([63](#references)), inspired by the convexity-regularized latent space optimization (CR-LSO) paper ([56](#references)), and it learns one log variance per metric (see the weighting under [Other explanations to incorporate](#other-explanations-to-incorporate-todo)).
As in CR-LSO, the ICNN keeps the weights on each layer's input from the previous layer (between hidden layers and into the output) non-negative (here a softplus of the raw parameters) and uses convex, non-decreasing activations (here softplus), while the direct connections from the latent vector to each layer are unconstrained; each predicted metric is therefore a convex function of the latent vector.
`scripts/evaluate_latent_guidance.py` takes 20 normalized gradient steps on one predicted metric (that of the selection objective) before it decodes one kind of proposal.
The intent is to reduce empty or duplicate decodes after such a descent, assumed to come from a jagged surrogate landscape (not measured); the ICNN is the only fitness head, so no parallel MLP head is needed.
The ICNN predictor is jointly trained alongside the other signals (reconstruction from decoder, KL divergence, and learned L2 log-variance).
* **Cross-Species Mating via Latent Interpolation (not implemented yet):**
Once networks are encoded in this latent space, **any two networks** could be recombined by interpolating or randomly mixing their latent vectors and then decoding the result.
In other words, the VAE would enable **cross-species crossover**: two parent networks from entirely different niches or architectures could produce an offspring network.
Such a generative crossover would avoid NEAT's gene-matching problem, because it needs no alignment of nodes or connections between parents.
* **Sharing Innovations Across Lineages (not implemented yet):** This mechanism would let separate lineages exchange structure.
A useful structure that arises in one species could be transferred to very different architectures. If a portion of each generation's offspring were generated by latent-space recombination, **new architectures could combine traits of very different ancestors**, and the search could gain structural patterns that mutation or crossover between similar parents might not produce.
* **Expanded Exploration with Guided Search:** The VAE-decoded offspring are meant to **widen the exploration** of the search space while the fitness-informed latent space guides them toward promising regions.
The VAE would then serve as a **surrogate model** that directs evolution: sampling in latent space is meant to yield networks that the fitness head predicts to perform well.
In the TorchScript pipeline no decoded offspring was valid, but there no child, bred by NEAT or decoded, could compute a gradient step (see [Why it exists](#why-it-exists)). On update-rule graphs no decoded proposal was a valid optimizer at commit `57d8c65`; at commit `98ed5a2` a median of 143.5 (attention encoder) and 116.5 (asynchronous encoder) of 320 decoded proposals were, and at most 4 of 320 had a lower objective than the best of their parents (see [Graph VAE on update-rule graphs](#graph-vae-on-update-rule-graphs)).
The latent space is meant to compress the combinatorially large search space of all networks into a more tractable form.
The intended effect is **increased diversity** of candidate solutions and the ability to discover network motifs that conventional genetic operators might miss.
* **Weisfeiler–Lehman Structural Alignment (NASGEM-inspired):** During VAE training (when `OnlineTrainer.wl_loss_weight` is above 0), a Weisfeiler–Lehman colour histogram is computed for each graph in a minibatch (the relative frequencies of node colours after the last refinement round), and the mean squared difference between the Euclidean distances among these histograms and the Euclidean distances among latent codes (each scaled by its largest value in the batch) is penalized.
This WL alignment loss, set by the `OnlineTrainer` attributes `wl_loss_weight` (0, the default, turns it off) and `wl_kernel_iterations` (refinement rounds, 2 by default), is meant to keep structurally similar optimizers close in latent space and to push apart graphs with distinct WL fingerprints.
It adapts NASGEM’s kernel-guided encoder training ([58](#references)), which trains the encoder so that the cosine similarity of two graph embeddings matches the WL kernel value of the two graphs (NASGEM prefers cosine similarity to Euclidean distance because it is scale-invariant and bounded, so that it can be compared with the WL kernel value); here Euclidean distances between latent codes are compared with Euclidean distances between WL histograms instead.

### Other explanations to incorporate (!!TODO)

Adaptive metric scaling for the fitness predictor uses a learned log-variance per metric inside the [`FitnessPredictor`](search_space_compression.py).
Each metric’s squared canonical error is modulated by `exp(-s_i)` and regularized by `s_i`, where `s_i` is the head’s log variance parameter (initialized at 0).
This is meant to keep gradients for very different metrics (e.g., rule complexity against a standardized loss) closer to the same numeric range without per-generation normalization, while each metric's `guidance_weight` still expresses an explicit preference.
As in Kendall, Gal and Cipolla ([64](#references)), who weigh the losses of tasks by their homoscedastic uncertainty, `s_i` does not depend on the input, and the modulated error plus `s_i` is twice the term of one regression output in their loss (Eq. 7 with `s := log σ²` from section 3.2 of arXiv:1705.07115v3).

*Partial latent KL.* `OnlineTrainer` (in `search_space_compression.py`) has the attributes `kl_partial_slice_ratio` (or an explicit `kl_partial_slice_dims`) and `kl_partial_slice_start`, which clamp the KL divergence term to a contiguous slice of the latent bottleneck (no script of the repository sets them).
With `kl_partial_slice_dims` at `None` (the default) or below 0 the ratio decides; a non-negative integer overrides the ratio entirely—`0` disables the KL term outright.
Without a ratio or a number of dimensions (the default) the KL term covers every latent dimension.
The remaining coordinates float freely until ARD pruning catches up, which helps keep a subset of latents well-structured without forcing every dimension to collapse—useful when the decoder was drifting toward empty graphs under full-latent KL pressure.

*Invalid graphs.* `OnlineTrainer.add_data` keeps the graphs flagged in `invalid_flags` in a list of their own (`invalid_dataset`) and trains on them together with the valid ones; `scripts/evaluate_latent_guidance.py` flags the rules that are not valid optimizers.
`OnlineTrainer.configure_dataset_sampling` can cap the graphs of an epoch (`max_samples`) and set the share of valid graphs among them (`valid_ratio`); no script of the repository calls it.

*Node-count penalties.* Three `OnlineTrainer` arguments (0 by default) add penalties to the adjacency loss.
`decoder_missing_node_penalty` and `decoder_excess_node_penalty` add one for each node that a decoded graph lacks or has beyond the nodes of its target graph.
`decoder_empty_penalty` adds one for each pair of decoded graph and target graph of which at least one has no nodes, and one more when a batch holds no pair to compare.
The penalties of the pairs are averaged over the graphs of the batch, like the other comparison terms of the adjacency loss.
No script of the repository sets the three arguments.

## Update-Rule Search (added 25 December 2026)
### Why it exists
On commit `15d6546`, `python scripts/diagnose_offspring_validity.py --mutations-per-seed 20` reports that all 26 seed optimizers update parameters as loaded, that 0 of 26 still do after a crossover with themselves and no mutation and that 0 of 520 do after one `mutate()`.
The cause is in `graph_builder.rebuild_and_script`: a genome without `serialized_module` or `graph_ir` is rebuilt as `DynamicOptimizerModule`, which adds slot values along edges and ignores each node's operation, and `OptimizerGenome.mutate()` clears `serialized_module`.
So no child of the TorchScript search, bred by NEAT or decoded by the graph VAE, could compute a gradient step, and a 6-generation `main.py --test` run produced 0 valid guided offspring of 88.
Connection genes hold only (source, target), so the argument order of a TorchScript node cannot be recovered from a genome; repairing the rebuild needs a change of representation.
The scripts and modules named here were removed with the TorchScript pipeline after commit `2066118` (see [History](#history)).

### What it is
`update_rule_graph.py` defines a search space in which every acyclic graph executes.
A genome is a per-parameter update rule: a node computes `activation(bias + response * aggregation(weight_i * input_i))` on tensors, aggregations are commutative (sum, product, max, min) and the outer loop (autograd, the loop over parameters, three state slots) is fixed.
This is the kind of space searched by Bello et al. (2017, "Neural Optimizer Search with Reinforcement Learning", ICML, arXiv:1709.07417) and Chen et al. (2023, "Symbolic Discovery of Optimization Algorithms", NeurIPS, arXiv:2302.06675); it gives up the evolution of control flow (loops), which the TorchScript genomes of the earlier pipeline could hold (see [History](#history)).
Ten seed rules (SGD, sign-SGD, momentum, Nesterov, Adagrad, RMSProp, Adam, AdamW, AdaBelief, Lion) are built in the same format.
`tests/test_update_rule_graph.py` compares seven of them (SGD, momentum, Nesterov, Adagrad, RMSProp, Adam and AdamW) with `torch.optim` after each of 12 steps; `torch.optim` has no sign-SGD, AdaBelief or Lion.
`tests/test_update_rule_seeds.py` compares all ten with a reference after each of 60 steps in double precision: `torch.optim` for those seven and the update equations, written out in the test, for sign-SGD, AdaBelief and Lion.
The AdaBelief seed follows Algorithm 2 of Zhuang et al. (2020, "AdaBelief Optimizer: Adapting Stepsizes by the Belief in Observed Gradients", NeurIPS, arXiv:2010.07468): it adds epsilon to the second moment at every step and to the root of the bias-corrected second moment.
Its default epsilon is 1e-16, the default of the reference implementation `adabelief_pytorch` 0.2.0, because epsilon is added to a squared quantity: with beta2 = 0.999 an epsilon of 1e-8 would keep that root at or above sqrt(1e-8 / 0.001) = 3.16e-3.
At commit `57d8c65`, which produced the results on the first benchmark below, the AdaBelief seed added epsilon (1e-8) only to the root.
The tests of that commit compared seven seeds with `torch.optim` only after the last of 12 steps and had no reference for sign-SGD, AdaBelief or Lion.

A run of `evolve_update_rules.py` draws four disjoint sets of problems from `--task-seed` (meta-training, selection, held-out and retuning problems) and tunes the learning rate of every seed rule on the meta-training problems.
It then searches in three ways, each with a budget of `--rules-per-search` rules (by default 60 genomes times 40 generations, 2400 rules): a random search over the learning rate and the other hyperparameters of every seed rule, a NEAT evolution that changes only constants (`constants_only`) and a NEAT evolution that may also change the structure (`structure_and_constants`).
The first two are controls: a gain that they also reach comes from tuning constants, not from a new structure.
Evolution ranks rules by Pareto fronts of final validation loss, a loss area (of the validation loss under `validation_area`, of the training loss otherwise) and rule complexity.
`--selection-objective` (`final_validation` by default, `training_area` or `validation_area`) sets what the learning-rate tuning, the random search, the tie-break within a Pareto front, the selection and the retuning of update scales minimize; the primary analysis tests the same score.
Every method hands up to `--selection-candidates` rules to selection, which keeps for each method the valid rule with the lowest selection value on the selection problems (the first candidate when none is valid there).
The selected rules are scored on the held-out problems at `--steps` and at `--long-horizon-steps` steps (30 and 150 by default), both in the training families and in the held-out families; on a held-out family they are also compared after their update scale is retuned on its retuning problems.
By default the training families are `teacher_student_streaming` and `least_squares` and the held-out families are `mixture_classification_streaming` and `noisy_regression_full_batch`; `update_rule_problems.py` describes all five families.
Each comparison is an exact Wilcoxon signed-rank test over the problems of one family, reported with the Hodges-Lehmann estimate, its two-sided interval, a one-sided upper bound and the share of problems on which the candidate is lower.
The primary analysis is fixed in `protocol.json` before any rule is scored: at `--steps` on the held-out problems of the training families, the evolved rule against the best tuned seed rule (chosen on the selection problems) and against the `constants_only` rule, one-sided at level 0.05 in every training family and with Holm's adjustment over the two claims.
One run gives one evolved rule, so a claim about the method needs runs with several task seeds.
`scripts/summarize_update_rule_runs.py` combines them with a sign test over task seeds; at level 0.05 a claim can hold only with 6 task seeds or more.
A run with the default protocol, task seed 0 and search seed 0:

```
python evolve_update_rules.py --task-seed 0 --search-seed 0 --workers 2
```

It writes its files to `artifacts/update_rules/task_seed_0_search_seed_0` under the current directory.
It prints the rules selected from the two evolutions, the name of the best tuned seed rule and the result of the primary analysis.
For each horizon it prints the median log ratio of the `--selection-objective` score of every rule in every family and the three least favorable tests of the rules of the two evolutions in every family, also after the update scale is retuned on each held-out family.
`python evolve_update_rules.py --help` prints the module docstring of `evolve_update_rules.py`.
It describes every step and every key of the six files that a run writes.
The run writes `protocol.json` first and `selection.json`, `rules.pkl` and `candidates.json.gz` after selection.
It writes `per_problem_log_ratios.json.gz` and `summary.json` after it has scored the held-out problems.
`candidates.json.gz` records every rule that a method handed to selection.
For each such rule it holds the scores on every meta-training and selection problem.
It also holds the SHA-256 of `protocol.json`, `selection.json` and `rules.pkl`.
Runs of commits before the one that added it, such as the confirmatory runs below, have no such file.

### Results of the confirmatory runs (commit 35d7cab)
The confirmatory runs of the update-rule search ran at commit `35d7cab` under a pre-registration written on 26 December 2026, before the benchmark gate, the pilot and these runs ([docs/preregistration_update_rules.md](docs/preregistration_update_rules.md)).
Section 5 of the pre-registration plans one run at each of the task seeds 80 to 99, with the search seed equal to the task seed, and section 4 gives the configuration of every run.
By the family rule of section 3 and the output of the benchmark gate `scripts/check_problem_families.py` ([results/benchmark](results/benchmark/README.md)), the training families of the runs are `teacher_student_streaming` and `least_squares` and their held-out family is `mixture_classification_streaming`.
The gate did not keep the other default held-out family, `noisy_regression_full_batch`, which failed criteria 1 and 3 of the gate at task seed 60.
The two claims of section 2 compare the rule of the structure search (`evolved`) with the best tuned seed (claim `lower_than_the_best_tuned_seed`) and with the `constants_only` rule (claim `lower_than_constants_only`) in the final validation log ratio at 30 steps on the held-out problems of the training families.
In a family a task seed counts as lower when the Hodges-Lehmann estimate of the differences of its run is below zero; a task seed that is equal or without a rule counts against the claim.
The p-value of a claim is the largest of its one-sided exact sign-test p-values over the training families, and a claim holds when its p-value after Holm's adjustment over the two claims is at most 0.05.
With 20 task seeds this happens exactly when at least 15 of them are lower in every training family, and it is likely to happen only when a task seed is lower with a probability of about 0.8 or more in every training family (section 2 of the pre-registration).
The analysis of section 6 of the pre-registration reads only committed files: it restores the files of every run with a committed copy under `results/update_rules/runs/` from that copy.
`scripts/copy_run_files.py run` commits `candidates.json.gz` with the other files when a run holds it.
The copy tool of commit `35d7cab` restores only copies without that file.
A copy that holds `candidates.json.gz` is restored with the copy tool of the commit that added it or of a later one.
The copies of the confirmatory runs hold no `candidates.json.gz` and restore in the same way with both versions.
[docs/results_update_rules.md](docs/results_update_rules.md) holds the report of the analysis and every attempt of the pilot and of the confirmatory runs as the ledgers record it.
[Section 9 of the pre-registration](docs/preregistration_update_rules.md#9-what-the-runs-cannot-show) says what the runs cannot show, whatever their outcome.
`python scripts/summarize_update_rule_runs.py --from-extract results/update_rules/runs.json --readme-table` computes the tables below from `results/update_rules/runs.json`, the committed extract of the runs.

<!-- update-rule results table: begin. Generated by scripts/summarize_update_rule_runs.py --from-extract results/update_rules/runs.json --readme-table; do not edit by hand. -->

Primary analysis over 20 task seeds (20 runs, commit 35d7cab7a61b): `evolved` minus the comparator in final_validation_log_ratio at 30 steps on the held-out problems of each training family; per run the Hodges-Lehmann estimate, per task seed the mean over its runs, then the median over task seeds and the one-sided exact sign test, in which a task seed that is equal or without a rule counts as higher. Below zero the candidate ends lower. The p-value of a claim is the largest over the families, Holm-adjusted over the two claims, at level 0.05; with 20 task seeds the adjusted p-value of a claim cannot go below 1.907e-06.

| claim | family | median over task seeds | two-sided interval (achieved confidence) | lower / higher / equal / without a rule, of N task seeds | one-sided sign test p | task seeds (runs) |
|---|---|---|---|---|---|---|
| `lower_than_the_best_tuned_seed` | teacher_student_streaming | +0.05802 (over the 11 of 20 task seeds with a value) | [-0.1085, +0.1312] at 0.988 | 5 / 6 / 0 / 9 of 20 | 0.9941 | 20 (20) |
| `lower_than_the_best_tuned_seed` | least_squares | +1.615 (over the 11 of 20 task seeds with a value) | [-0.5632, +3.36] at 0.988 | 2 / 9 / 0 / 9 of 20 | 1 | 20 (20) |
| `lower_than_constants_only` | teacher_student_streaming | -0.03368 (over the 11 of 20 task seeds with a value) | [-0.1104, +0.05221] at 0.988 | 7 / 4 / 0 / 9 of 20 | 0.9423 | 20 (20) |
| `lower_than_constants_only` | least_squares | -0.04589 (over the 11 of 20 task seeds with a value) | [-0.5292, +1.77] at 0.988 | 6 / 5 / 0 / 9 of 20 | 0.9793 | 20 (20) |

| claim | comparator | one-sided sign test p by family | claim p-value (largest over the families) | Holm-adjusted over the 2 claims | holds at 0.05 | task seeds (runs) |
|---|---|---|---|---|---|---|
| `lower_than_the_best_tuned_seed` | best tuned seed as each run resolved it in selection.json: adabelief_random_search, adam_random_search and adamw_random_search | teacher_student_streaming 0.9941; least_squares 1 | 1 | 1 | no | 20 (20) |
| `lower_than_constants_only` | constants_only | teacher_student_streaming 0.9423; least_squares 0.9793 | 0.9793 | 1 | no | 20 (20) |

<!-- update-rule results table: end -->

Each of the task seeds 80 to 99 has a run with a committed copy (20 runs), and each run finished at its first attempt.
In 9 of the 20 runs, at task seeds 80, 81, 82, 86, 87, 90, 93, 95 and 96, no candidate of the evolved search was valid on the selection problems (a failed selection), so these runs have no number and their task seeds are without a rule; each of them counts as higher in every sign test of both claims, in every training family and in every secondary row whose candidate is `evolved`.
Neither claim holds: the Holm-adjusted p-value of each of the two claims is 1, above the level 0.05.
Against the best tuned seed 5 of the 20 task seeds are lower in `teacher_student_streaming` and 2 in `least_squares`; against `constants_only` 7 are lower in `teacher_student_streaming` and 6 in `least_squares`; a claim needs at least 15 in every training family.
By the reading of section 6 of the pre-registration, the runs show neither claim; this is not evidence that the rules end equally low.
The five secondary tables of section 6 are in the results document as descriptions, without a level; none of them decides a claim.
An exploratory diagnosis of the failed selections, made after this analysis and not pre-registered, is in [docs/exploration_failed_selections.md](docs/exploration_failed_selections.md); it decides nothing about the claims.

### Results on the first benchmark (commit 57d8c65)
These runs used the code of commit `57d8c65` (25 December 2026): 3 random seeds, 40 generations, 60 genomes, 8 meta-training and 40 held-out `RegressionTask` problems, seeds tuned in their learning rate only and no control arms.
The code of commit `35d7cab` uses other training problems and more baselines (see [What it is](#what-it-is)); its results are in [Results of the confirmatory runs (commit 35d7cab)](#results-of-the-confirmatory-runs-commit-35d7cab).

Geometric mean over the 40 held-out problems of the training area (mean training loss / initial training loss; lower is faster) and of the validation ratio (final validation loss / initial validation loss), with each ratio clipped to [1/1000, 1000] and a diverged run counted as 1000:

| run | horizon | evolved: training area | best tuned seed: training area | evolved: validation | best tuned seed: validation |
|---|---|---|---|---|---|
| 0 | 30 steps | 0.595 | 0.651 (AdaBelief) | 0.895 | 0.697 (Nesterov) |
| 0 | 150 steps | 0.233 | 0.326 (AdaBelief) | 1.302 | 0.720 (SGD) |
| 1 | 30 steps | 0.715 | 0.695 (AdaBelief) | 0.749 | 0.743 (Nesterov) |
| 1 | 150 steps | 0.602 | 0.356 (AdaBelief) | 0.848 | 0.756 (SGD) |
| 2 | 30 steps | 0.579 | 0.604 (AdaBelief) | 0.743 | 0.627 (Nesterov) |
| 2 | 150 steps | 0.253 | 0.332 (AdaBelief) | 1.117 | 0.641 (SGD) |

- In run 0 the evolved rule lowers the training loss faster than every tuned seed: faster than AdaBelief, the fastest tuned seed, on 32 of 40 held-out problems at 30 steps and on 40 of 40 at 150 steps, with two-sided p <= 1.1e-4 against each of the ten tuned seeds at both horizons.
  In run 2 the table shows the same order at both horizons; in run 1 the evolved rule is slower than tuned AdaBelief at both horizons (0.715 against 0.695 and 0.602 against 0.356).
  The evolutions of runs 1 and 2 were not rerun and their summary files are not in the repository, so for their evolved rules this section gives only the table.
- In every row of the table the evolved rule ends with a higher validation ratio than the best tuned seed.
  In run 0 its final validation loss at 30 steps is lower than that of SGD on 2 of 40 held-out problems and lower than that of each other tuned seed on at most 6 of 40 (two-sided p <= 1.9e-6 in each of the ten tests).
  At 150 steps its geometric-mean validation ratio is above 1 (1.302 in run 0 and 1.117 in run 2), as are those of tuned momentum, Adam, AdamW, AdaBelief and Lion in run 0 (2.509, 1.324, 1.306, 1.363 and 1.075).
  In run 0 at 150 steps its two-sided validation tests against the first four give p >= 0.29 and its final validation loss is lower than that of Lion on only 10 of 40 problems (p = 3.8e-4).
- So the search optimizes what it is asked to optimize, the training-loss area.
  Among the fastest rules on this benchmark (the tuned seeds on the held-out problems and the 10 pairs of seed and learning-rate factor with the lowest training area on the meta-training problems of run 0) a faster fall of the training loss goes with a higher validation loss.
  Over the 10 tuned seeds the Spearman correlation of held-out training area and validation loss at 30 steps is -0.20, -0.61 and -0.25 in runs 0, 1 and 2.
  Tuned AdaBelief has its lowest validation loss at step 9 (median over the 40 held-out problems of run 0); by step 150 its training loss is below the variance of the label noise, (pi/10)^2 = 0.0987, on 30 of 40 problems (on 2 of 40 at step 30).
  In run 0 the mean validation log ratio on the meta-training problems of the best genome (the valid genome with the lowest training area) rises from -0.178 in generation 0 to -0.032 in generation 39, close to 0, the value at which a rule stops counting as valid.
- Limits: seeds are tuned in their learning rate only (10 factors at 30 steps) and are not retuned for 150 steps.
  The best tuned seed of each cell of the table is the seed that is lowest on the held-out problems themselves.
  The AdaBelief of the table adds epsilon only to the root.
  With epsilon 1e-16 in the second moment and at the root, as in the current seed, it has the same held-out training area on run 0 to 3 digits (0.6511 at 30 steps, 0.3257 against 0.3256 at 150 steps).
  With 1e-8 in both places its held-out training area is 0.6605 and 0.3797, which would make Adam (0.6572 and 0.3425) the best tuned seed.
  10 seeds, 2 objectives and 2 horizons are compared without a multiplicity correction; in run 0, 36 of the 40 tests have p < 0.05 and all 36 stay below 0.05 after Holm's adjustment over the 40.

The measurements in the list below were made on 25 December 2026 with the code of commit `57d8c65`; [`docs/audit-2026-12/MANIFEST.md`](docs/audit-2026-12/MANIFEST.md) lists the scripts that made them and their outputs.
What these results do not show:

- That the gain needs a new structure.
  On the problems of run 0, an evolution in which every mutation except that of connection weights is switched off (8 rates of the NEAT config set to 0) reaches a held-out training area of 0.6079, 0.6226 and 0.6326 at 30 steps with evolution seeds 0, 1 and 2 after 5 generations, that is 300 rule evaluations against the 2400 of the table.
  These rules keep the structure of AdaBelief and are faster than tuned AdaBelief on 30, 39 and 40 of 40 held-out problems (p <= 8.9e-6).
  In log units they close 53% of the gap between tuned AdaBelief and the evolved rule of run 0 on average over the three seeds (77%, 50% and 32%).
  The rules of the longest weights-only run of each seed (10, 8 and 5 generations) take growing steps: fed the gradients of tuned AdaBelief's own runs on the first 10 held-out problems, the L1 norm of their update is on average 1.56, 0.61 and 0.63 times that of tuned AdaBelief at step 1 and 14.6, 8.7 and 3.0 times at step 30.
  The 10-generation rule of seed 0 stores 0.6356 times its second moment for the next step, where the AdaBelief seed stores the second moment itself.
  With that weight set to 1 its update at step 30 is 0.98 times that of tuned AdaBelief instead of 14.6 times and its held-out training area at 30 steps is 0.6444 instead of 0.6079.
  With the NEAT config of commit `57d8c65` and the same 300 evaluations the search reaches 0.6419, 0.6405 and 0.6553; at 30 steps the weights-only rules are faster than its rules on 33, 34 and 29 of 40 problems (p <= 2.92e-6).
  At 150 steps the weights-only rules of seeds 0 and 2 are faster than its rules on 32 and 40 of 40 problems and that of seed 1 is slower on all 40 (p <= 3.81e-6).
  No weights-only evolution was run for 40 generations.
- That the gap in the table is what evolution adds to ordinary tuning.
  Each seed was tuned with 10 evaluations of one learning-rate multiplier, against 2400 evaluations for evolution.
  On run 0, random searches over the learning rate, beta1 and beta2 of AdaBelief (in some searches also epsilon) close 10% to 65% of the gap between tuned AdaBelief and the evolved rule with 60 evaluations.
  A random search with 240 evaluations closes 50% of it at 30 steps (34% at 150 steps); two searches of 60 random and 180 local-refinement evaluations close 74% and 70% (70% and 61% at 150 steps).
  The evolved rule of run 0 stays faster than each of these controls with which it was compared pairwise (p <= 0.032 at 30 steps and p <= 1.2e-7 at 150 steps).
  In runs 1 and 2, random searches with 60 evaluations reach 0.668 to 0.676 and 0.582 to 0.587 at 30 steps and are faster than tuned AdaBelief on 39 or 40 of 40 problems.
  The evolved rule of run 1 is slower than tuned AdaBelief; that of run 2 (0.579) is 0.4% below the faster search and could not be compared pairwise, because the rule is not available.
- That every tuned seed is a working baseline.
  Tuned momentum (learning rate 0.3) is at the cap of 1000 on none of its 8 meta-training problems but on 2 of the 40 held-out problems of run 0 at 30 steps and on 5 of 40 at 150 steps.
  Its geometric-mean training area at 30 steps is 1.059 with these 2 problems and 0.738 without them; its median log ratio is -0.162.
  One problem at the cap moves a mean log ratio over 40 problems by about 0.18 (from a typical -0.38 to log 1000 = 6.91), twice the gap of 0.09 between the evolved rule and tuned AdaBelief in run 0.
  For the same reason the mean validation difference between the evolved rule and momentum at 30 steps is -0.203, although the evolved rule is lower on only 3 of 40 problems (median difference +0.174).
- That a selection by final validation loss finds no better rule.
  With `--selection-objective final_validation --generations 3 --held-out-tasks 6 --random-seed 0`, the code of commit `57d8c65` returns SGD with step size 0.3907 (`-0.3907*gradient`).
  None of its 20 validation tests reaches p < 0.05 (the smallest p is 0.156), but with 6 problems a two-sided signed-rank test goes below 0.05 only when all 6 differences have the same sign (p = 2/2^6 = 0.031).
  Two of its 20 training-area tests reach that floor, one in each direction: the rule is faster than AdaBelief on 6 of 6 problems at 30 steps and slower than momentum on 6 of 6 at 150 steps.
  The run shows what 3 generations returned, not that the evolved rule and the tuned seeds generalize equally well.
- That `RegressionTask` ranks optimizers by how well they generalize.
  On the 40 held-out problems of run 0 the ten seeds tuned for final validation loss span 2.6% (SGD 0.6975, Lion 0.7160); 20 of their 45 pairs differ at p < 0.05 and 6 after Bonferroni's correction.
  On the first 12 of these problems 1 of the 45 pairs differs at p < 0.05, where about 2 are expected by chance.
  On the first 20, SGD with the one learning rate that is best on them has a final validation loss 1.5% above that of an RBF kernel ridge regression fitted on the same training split.
  On the 8 meta-training problems of run 0, training area and final validation loss are correlated over the 78 valid pairs of seed and learning-rate factor (Spearman 0.81) but anti-correlated among the 10 pairs with the lowest area (-0.72).
  On the first 20 held-out problems the learning rate that minimizes the final validation loss of SGD is 0.3, 0.1 and 0.01 at 30, 150 and 1000 steps, so learning rate times steps stays between 9 and 15, which acts as an early stop.
- That the method, rather than one run, gives faster rules.
  One run gives one evolved rule, so the run is the unit of a claim about the method; each run drew its problems and its search from one `--random-seed`, so the variation that comes from the problems cannot be told apart from the variation that comes from the search.
  With the run as unit, a two-sided sign test reaches p < 0.05 only with 6 runs or more (6 of 6 in one direction give p = 0.031, 5 of 5 give 0.0625).
  Three runs give at best p = 0.25; here 2 of 3 runs are faster than tuned AdaBelief (p = 1).
  The runs stored means, win counts and p-values but no per-problem values or intervals; for run 0, recomputed from its rule, the mean training-area log ratio of the evolved rule minus that of tuned AdaBelief is -0.0895 at 30 steps (95% bootstrap interval -0.125 to -0.055).
  The table was transcribed by hand.
  Run 0 was rerun in full and the evolved columns of its two rows reproduce (0.5954 and 0.8945 at 30 steps, 0.2331 and 1.3016 at 150 steps), as do the baseline columns of all three runs to the 3 digits shown.
  The evolved columns of runs 1 and 2 were not rerun.

### Graph VAE on update-rule graphs
`update_rule_vae_bridge.py` converts a genome to the VAE's graph format and back. The VAE has no edge attributes, so each connection becomes a node that carries the weight's sign and log10 magnitude; the round trip is exact for all ten seeds and preserves the updates of mutated rules (tested).
`scripts/evaluate_latent_guidance.py` trains `SelfCompressingFitnessRegularizedDAGVAE` on scored rules and measures prediction, reconstruction and proposals against mutation. It trains without the Weisfeiler–Lehman alignment loss (weight 0).
It uses the asynchronous encoder by default; `--message-passing attention` selects the attention encoder, the default of `GraphEncoder`.
`--random-seed` sets the problems and the rules, and `--training-seed` (by default the same value) the initial weights, the batch order, the noise of training and the draws after it, so two encoders can be trained on the same rules from the same initial decoder and compared rule by rule.
At commit `57d8c65`, on the first benchmark, a run with 240 training rules and 30 epochs gave a Spearman correlation of 0.31 between the training-loss area that the fitness head predicted for 60 held-out rules and the measured one, against 0.34 for ridge regression on six graph counts.
No decoded proposal of that run (0 of 300) or of a run with 10 training rules and 200 epochs (0 of 60) was a valid optimizer; the decoder, the graph format and the script have changed since.
A paired comparison of the two encoders ran at commit `98ed5a2` on 25 and 26 December 2026 under a plan written before the first run ([docs/encoder_comparison_plan.md](docs/encoder_comparison_plan.md)).
Its 16 runs (two encoders, `--training-seed` 0 to 7) trained the VAE on the same 96 rules and held out the same 24 (`--rules 120 --random-seed 0`; 63 of the 120 rules are valid), with `--epochs 100 --batch-size 8 --learning-rate 3e-3 --kl-weight 0 --encoder-hidden-dimension 32 --last-learning-rate-fraction 0.1` and the other options at their defaults (latent dimension 16).
The two runs of a pair started from the same decoder weights and saw the same batches and the same noise.
A rule is scored by running it for 30 steps on each of 16 scoring problems, 8 of each training family (`teacher_student_streaming` and `least_squares`); it is valid when it diverges on none of them and lowers the validation loss on average in both families.
Its objective is the mean over the two families of the standardized family mean of the log ratio of final to initial validation loss; lower is better.
The standardization subtracts the mean and divides by the standard deviation of the 10 seed rules, each at its best learning rate for that family.
`python scripts/compare_encoders.py results/graph_vae/encoder_comparison_98ed5a2 --readme-table` computes the tables below from the summaries of the runs ([results/graph_vae/encoder_comparison_98ed5a2](results/graph_vae/encoder_comparison_98ed5a2/README.md)).
Without `--readme-table` it also prints the values of each pair, the per-rule counts, more measurements of the predictions and the pairs in which each descriptive measurement is higher, lower or equal with the asynchronous encoder.

<!-- encoder comparison tables: begin. Generated by scripts/compare_encoders.py results/graph_vae/encoder_comparison_98ed5a2 --readme-table; do not edit by hand. -->

Tests of the plan over 8 pairs (training seeds 0 to 7), with the difference of a pair taken as the asynchronous run minus the attention run.
Higher, lower and tied count the pairs in which the asynchronous run is above, below or equal to the attention run.
p is the p-value of the exact two-sided Wilcoxon signed-rank test with Pratt's treatment of zeros, and the p-values of the four secondary endpoints are Holm-adjusted together.
The plan names the estimate and its interval for the primary endpoint only; the intervals of the secondary endpoints are not adjusted for multiplicity.

| endpoint | higher | lower | tied | p | Holm-adjusted p | estimate [interval] |
|---|---|---|---|---|---|---|
| primary: training rules with every structure decision right under teacher forcing (of 96) | 8 | 0 | 0 | 0.0078125 | – | +11.25 [+4.5, +18] |
| held-out rules with every structure decision right under teacher forcing (of 24) | 2 | 2 | 4 | 1 | 1 | 0 [-1, +1] |
| training rules decoded with the same structure, constants ignored (of 96) | 8 | 0 | 0 | 0.0078125 | 0.03125 | +11.5 [+5, +18] |
| held-out rules decoded with the same structure, constants ignored (of 24) | 2 | 2 | 4 | 1 | 1 | 0 [-2, +1.5] |
| share of attribute values within tolerance under teacher forcing, training rules | 2 | 6 | 0 | 0.1953125 | 0.5859375 | -0.031 [-0.064, +0.023] |

The estimate is the Hodges–Lehmann estimate of the difference; if the differences are independent draws from a distribution that is symmetric about its centre, its interval has a confidence level of 0.9609375 with 8 pairs when that distribution is continuous and of at least 0.9609375 when it is not, as for differences of counts.

Descriptive table: the median over the runs of each encoder, with the smallest and the largest value in brackets; the plan tests none of its rows other than the five endpoints above.

| measurement (median [smallest, largest] over the runs) | attention (8 runs) | asynchronous (8 runs) |
|---|---|---|
| training rules with every structure decision right under teacher forcing (of 96) | 21 [16, 24] | 32.5 [23, 41] |
| held-out rules with every structure decision right under teacher forcing (of 24) | 3 [2, 4] | 3 [1, 5] |
| training rules decoded from their latent mean as an update rule (of 96) | 96 [96, 96] | 96 [96, 96] |
| training rules decoded with the same structure, constants ignored (of 96) | 23 [18, 25] | 34.5 [24, 42] |
| held-out rules decoded with the same structure, constants ignored (of 24) | 3 [2, 6] | 3.5 [1, 5] |
| node-type accuracy under teacher forcing, training rules | 0.96 [0.96, 0.97] | 0.98 [0.97, 0.98] |
| edge recall under teacher forcing, training rules | 0.98 [0.96, 0.98] | 0.97 [0.97, 0.98] |
| share of attribute values within tolerance under teacher forcing, training rules | 0.63 [0.55, 0.71] | 0.62 [0.53, 0.64] |
| Spearman correlation of the fitness head's prediction with the objective, the 24 held-out rules | 0.34 [0.18, 0.58] | 0.33 [0.08, 0.48] |
| Spearman correlation of ridge regression on six graph features with the objective, the 24 held-out rules | 0.04 [0.04, 0.04] | 0.04 [0.04, 0.04] |
| valid optimizers among the 320 decoded proposals | 143.5 [89, 223] | 116.5 [47, 143] |
| distinct new valid structures among the 320 decoded proposals, summed over the four sources | 17.5 [10, 28] | 23 [16, 42] |
| decoded proposals better than the best parent (of 320) | 0 [0, 3] | 2.5 [0, 4] |
| valid optimizers among the 100 one-mutation children | 65.5 [63, 67] | 65.5 [63, 67] |
| distinct new valid structures among the 100 one-mutation children | 32.5 [26, 36] | 32.5 [26, 36] |
| one-mutation children better than the best parent (of 100) | 1 [0, 3] | 1 [0, 3] |
| seconds training the VAE | 732 [700, 768] | 746 [706, 776] |

<!-- encoder comparison tables: end -->

- With the asynchronous encoder the decoder gets every structure decision right under teacher forcing on more training rules and decodes more training rules from their latent means with the same structure (constants ignored), in all 8 pairs.
  The Hodges–Lehmann estimates of the differences are 11.25 and 11.5 rules of 96.
- On held-out rules the tests find no difference (p = 1; estimates 0, with unadjusted intervals from -1 to +1 under teacher forcing and from -2 to +1.5 when decoding).
  With either encoder a median of 3 of the 24 held-out rules have every structure decision right under teacher forcing, and 3 (attention) and 3.5 (asynchronous) are decoded with the same structure.
  In an exploratory analysis made after the runs and not pre-registered ([docs/exploration_vae_held_out.md](docs/exploration_vae_held_out.md)), every held-out rule that is right under teacher forcing in some run has the graph (node types and edges) of a training rule or of a tuned seed: the 3 held-out rules with the graph of a training rule are right in 40 of their 48 rule-runs (3 rules in 16 runs), the held-out tuned seeds `sgd` (key 0) and `adabelief` (key 8) and rule 10089, which has the graph of `sgd`, in 5 of their 48 and the 18 held-out rules with any other graph in 0 of their 288.
  "Decoded with the same structure" compares structure forms, which leave out constants, so it can count a decode whose graph differs from the rule's by a state output without inputs: rules 0 and 10089 have the structure form of training rule 10034, whose graph has one such output more, and they are decoded with the same structure in 7 of the 16 runs each but right under teacher forcing in 1 each.
  The summaries do not record which graphs these decodes gave.
- Rule by rule (descriptive), 40 training rules had every structure decision right under teacher forcing at more training seeds with the asynchronous encoder and 7 at more seeds with attention.
  12 were right at every seed with attention and 12 with the asynchronous encoder, 9 of them with both.
- The fitness head's prediction of the objective ranks the 24 held-out rules, 10 of which are not valid, with a median Spearman correlation of 0.34 (attention) and 0.33 (asynchronous).
  On the 14 valid held-out rules the medians are 0.24 and 0.10.
  The 95% percentile bootstrap interval of the correlation of a run on the 24 rules (2000 resamples) is 0.66 to 0.93 wide and includes 0 in 11 of the 16 runs.
  Ridge regression on six graph features gives 0.04 on the same 24 rules, 0.16 on the 14 valid ones and 0.09 on average over 20 random splits of the 120 rules; it does not use the VAE, so these values are the same in every run.
- The parents of a run are the 20 valid training rules with the lowest objective.
  Its 320 decoded proposals come from four sources: the latent means of the parents (20), these means with normal noise of 0.5 times the standard deviation of the training latents in each dimension (100, five per parent), these means with noise of 0.25 times that standard deviation followed by 20 steps of descent on the predicted objective (100) and draws of a normal distribution with the mean and the standard deviation of the training latents (100).
  Its 100 one-mutation children are five per parent, each made by one call of neat-python's `DefaultGenome.mutate` on a copy of the parent.
  One call adds and deletes nodes and connections and changes attribute values, each with its own probability, so a child can differ from its parent in several genes or in none.
  In every run 4 to 12 of the 100 children compute what their parent computes, with weights and biases compared by sign and by log10 magnitude to three decimals (`by_change` of the children in the summaries).
  A valid structure counts as new when none of the 120 scored rules has it; the decoded count adds the distinct new structures of each of the four sources, so a structure that two sources find counts twice.
  The decoded proposals give fewer new valid structures per proposal than the children: a median of 23 of 320 with the asynchronous encoder and 17.5 with attention, against 32.5 of the 100 children, whose counts are the same in both runs of a pair.
  In pairs, the asynchronous encoder gave more distinct new valid structures than attention in 7 of 8 and fewer valid optimizers in 6 of 8; the plan did not include these comparisons.
- Proposals and children are scored on 16 comparison problems only, drawn from another seed than the 16 scoring problems on which the parents were chosen, so their validity refers to the comparison problems.
  "Better than the best parent" counts the valid proposals or children whose objective on the comparison problems is below that of the best of the 20 parents on the same problems (all 20 parents are valid there).
  The objective on the comparison problems uses the standardization of the scoring problems.
- Limits: each of the two comparisons has one rule set of 120 rules, one setting of the VAE and 8 pairs (the replication is below).
  The update-rule engine changed after `98ed5a2` (the reworked search merged at `2066118`).
  Between those two commits `search_space_compression.py` and `scripts/evaluate_latent_guidance.py` did not change, but the code that mutates and scores the rules and converts them for the VAE did.
  At `2066118` a mutation makes at most one change besides the changes of weights, with other probabilities (`UpdateRuleGenome.mutate`, `neat-config-update-rules`).
  A valid rule must also end no problem above its initial validation loss, and `update_rule_vae_bridge.py` writes only the live part of a rule (the nodes that can change the parameter update) into the graph of the VAE.
  A run at `2066118` with the options of these runs is therefore not a repetition of them: after scoring, its log reports 73 valid rules of 120 instead of 63.

A replication of the paired comparison on another rule set ran at commit `6d00399` on 26 December 2026 under a plan committed before its first run ([docs/encoder_replication_plan.md](docs/encoder_replication_plan.md)).
Its 16 runs (two encoders, `--training-seed` 0 to 7) trained the VAE on the same 96 rules and held out the same 24 (`--rules 120 --random-seed 2`; 71 of the 120 rules are valid), with the other options, the endpoints and the tests of the first comparison.
The replication differs from the first comparison in two things: `--random-seed 2` sets other problems and another set of rules, and since `98ed5a2` the code that mutates and scores the rules and converts them for the VAE has changed (item "Limits" above).
A difference between the results of the two comparisons can therefore come from the rule set or from the code, and the replication cannot tell which.
With 8 pairs in each comparison, it can also come from chance.
As the plan says, the result is reported whatever its direction, and the two comparisons are not pooled.
`python scripts/compare_encoders.py results/graph_vae/encoder_replication_6d00399 --readme-table` computes the tables below from the summaries of the runs ([results/graph_vae/encoder_replication_6d00399](results/graph_vae/encoder_replication_6d00399/README.md)).

<!-- encoder comparison tables: begin. Generated by scripts/compare_encoders.py results/graph_vae/encoder_replication_6d00399 --readme-table; do not edit by hand. -->

Tests of the plan over 8 pairs (training seeds 0 to 7), with the difference of a pair taken as the asynchronous run minus the attention run.
Higher, lower and tied count the pairs in which the asynchronous run is above, below or equal to the attention run.
p is the p-value of the exact two-sided Wilcoxon signed-rank test with Pratt's treatment of zeros, and the p-values of the four secondary endpoints are Holm-adjusted together.
The plan names the estimate and its interval for the primary endpoint only; the intervals of the secondary endpoints are not adjusted for multiplicity.

| endpoint | higher | lower | tied | p | Holm-adjusted p | estimate [interval] |
|---|---|---|---|---|---|---|
| primary: training rules with every structure decision right under teacher forcing (of 96) | 7 | 1 | 0 | 0.0234375 | – | +10.5 [+2.5, +17] |
| held-out rules with every structure decision right under teacher forcing (of 24) | 4 | 0 | 4 | 0.125 | 0.25 | +1 [0, +2] |
| training rules decoded with the same structure, constants ignored (of 96) | 7 | 1 | 0 | 0.0234375 | 0.0703125 | +9.25 [+2, +17.5] |
| held-out rules decoded with the same structure, constants ignored (of 24) | 4 | 0 | 4 | 0.125 | 0.25 | +1 [0, +2] |
| share of attribute values within tolerance under teacher forcing, training rules | 0 | 8 | 0 | 0.0078125 | 0.03125 | -0.062 [-0.104, -0.031] |

The estimate is the Hodges–Lehmann estimate of the difference; if the differences are independent draws from a distribution that is symmetric about its centre, its interval has a confidence level of 0.9609375 with 8 pairs when that distribution is continuous and of at least 0.9609375 when it is not, as for differences of counts.

Descriptive table: the median over the runs of each encoder, with the smallest and the largest value in brackets; the plan tests none of its rows other than the five endpoints above.

| measurement (median [smallest, largest] over the runs) | attention (8 runs) | asynchronous (8 runs) |
|---|---|---|
| training rules with every structure decision right under teacher forcing (of 96) | 36.5 [30, 43] | 47.5 [36, 52] |
| held-out rules with every structure decision right under teacher forcing (of 24) | 3 [1, 3] | 3 [3, 4] |
| training rules decoded from their latent mean as an update rule (of 96) | 96 [96, 96] | 96 [95, 96] |
| training rules decoded with the same structure, constants ignored (of 96) | 38.5 [31, 45] | 48 [36, 53] |
| held-out rules decoded with the same structure, constants ignored (of 24) | 3 [1, 3] | 3 [3, 4] |
| node-type accuracy under teacher forcing, training rules | 0.98 [0.97, 0.98] | 0.99 [0.98, 0.99] |
| edge recall under teacher forcing, training rules | 0.98 [0.97, 0.98] | 0.98 [0.97, 0.98] |
| share of attribute values within tolerance under teacher forcing, training rules | 0.72 [0.67, 0.76] | 0.66 [0.59, 0.69] |
| Spearman correlation of the fitness head's prediction with the objective, the 24 held-out rules | 0.36 [0.20, 0.55] | 0.53 [0.36, 0.69] |
| Spearman correlation of ridge regression on six graph features with the objective, the 24 held-out rules | 0.47 [0.47, 0.47] | 0.47 [0.47, 0.47] |
| valid optimizers among the 320 decoded proposals | 163.5 [118, 212] | 110 [25, 131] |
| distinct new valid structures among the 320 decoded proposals, summed over the four sources | 3 [0, 9] | 6 [2, 12] |
| decoded proposals better than the best parent (of 320) | 0 [0, 10] | 0.5 [0, 4] |
| valid optimizers among the 100 one-mutation children | 82 [75, 92] | 82 [75, 92] |
| distinct new valid structures among the 100 one-mutation children | 16.5 [12, 19] | 16.5 [12, 19] |
| one-mutation children better than the best parent (of 100) | 1.5 [1, 2] | 1.5 [1, 2] |
| seconds training the VAE | 832 [784, 903] | 842 [796, 916] |

<!-- encoder comparison tables: end -->

- The primary test favours the asynchronous encoder (p = 0.0234375, below the level 0.05 of the plan): with it the decoder gets every structure decision right under teacher forcing on more training rules in 7 of the 8 pairs and on fewer in 1.
  The Hodges–Lehmann estimate of the difference is 10.5 rules of 96, with an interval from 2.5 to 17.
- With the asynchronous encoder more training rules are also decoded from their latent means with the same structure (constants ignored), in 7 of the 8 pairs (estimate 9.25 rules, with an unadjusted interval from 2 to 17.5).
  After Holm's adjustment over the four secondary endpoints the p-value of this endpoint is 0.0703125, so the test finds no difference at level 0.05.
  In the first comparison its Holm-adjusted p-value was 0.03125.
- The share of attribute values within tolerance under teacher forcing on the training rules is lower with the asynchronous encoder in all 8 pairs (Holm-adjusted p = 0.03125; estimate -0.062, with an unadjusted interval from -0.104 to -0.031).
  This secondary result goes against the asynchronous encoder.
  In the first comparison the share was lower with it in 6 of the 8 pairs, and the test found no difference (Holm-adjusted p = 0.5859375).
- On held-out rules neither comparison finds a difference.
  In the replication the asynchronous run is higher in 4 pairs and tied in 4 at both held-out endpoints (p = 0.125, Holm-adjusted p = 0.25; estimates 1, with unadjusted intervals from 0 to 2).
  With 4 tied pairs among 8, 0.125 is the smallest two-sided p that the exact test can give.
  With either encoder a median of 3 of the 24 held-out rules have every structure decision right under teacher forcing, and a median of 3 are decoded with the same structure.
  In the exploratory analysis ([docs/exploration_vae_held_out.md](docs/exploration_vae_held_out.md)) every held-out rule of the replication that is right under teacher forcing or decoded with the same structure in some run is one of the 4 held-out rules with the graph of a training rule, which are right under teacher forcing in 44 of their 64 rule-runs, while the 20 held-out rules with other graphs are right in 0 of their 320 under either measure.
- Rule by rule (descriptive), 35 training rules had every structure decision right under teacher forcing at more training seeds with the asynchronous encoder and 7 at more seeds with attention.
  23 were right at every seed with attention and 26 with the asynchronous encoder, 19 of them with both.
- Among the 320 decoded proposals of a run, the asynchronous encoder gave more distinct new valid structures than attention in 6 of the 8 pairs and fewer valid optimizers in 7; the plan did not include these comparisons.

A third study, planned in [docs/vae_more_graphs_plan.md](docs/vae_more_graphs_plan.md) before any of its runs, asks whether 192 unscored training rules with new graphs lower the structure decisions that the decoder gets wrong on held-out rules whose graphs occur nowhere in training, against 192 unscored copies of the training rules and against training on the scored rules alone.
It has not been run.
Its options of `scripts/evaluate_latent_guidance.py` (`--split-by-graph`, `--unscored-training-rules`, `--unscored-copies-per-training-rule` and `--stop-before-training`) are off by default, and `scripts/compare_arms.py` computes its tests.

## History
Until 26 December 2026 the repository also held the TorchScript pipeline, an earlier search for optimizers.
`main.py` evolved optimizers as TorchScript graphs with NEAT (`population.GuidedPopulation`), starting from the 26 seed optimizers in `computation_graphs/optimizers/`.
In each species the graph VAE was to decode about half of the children that were not elites; NEAT crossover and mutation bred the rest, and a bred child whose optimizer did not update parameters in a short trial run was replaced by a random minimal graph, which was kept even when it failed that trial too.
No child of the pipeline, bred by NEAT or decoded by the VAE, could compute a gradient step (see [Why it exists](#why-it-exists)).
Commit `2066118` holds the pipeline with its tests and documentation.

## Other Papers that Might be Useful
Bracketed numbers inside the quotations below are the quoted papers' own reference numbers, not entries of [References](#references).

- [On the Relationship Between Variational Inference and Auto-Associative Memory](https://arxiv.org/abs/2210.08013)
  - "In order to improve the memory capacity, modern Hopfield networks [22, 21, 8] propose several variants of the energy function using polynomial or exponential interactions.
  Extending these models to the continuous case, [30] proposed the Modern Continuous Hopfield Network (MCHN) with update rules implementing self attention, that they relate to the transformer model [36].
  In [26], the authors introduce a general Hopfield network framework where the update rules are built using three components: a similarity function, a separation function, and a projection function."
  - "It has been shown that overparameterized auto-encoders also implement AM [28, 33].
  These methods embed the stored patterns as attractors through training, and retrieval is performed by iterating over the auto-encoding loop."
- [Multifactorial Evolutionary Algorithm With Online Transfer Parameter Estimation: MFEA-II](https://doi.org/10.1109/TEVC.2019.2906927)
- [STCA: Spatio-Temporal Credit Assignment with Delayed Feedback in Deep Spiking Neural Networks](https://doi.org/10.24963/ijcai.2019/189)
- [Sparse distributed memory using N-of-M codes](https://doi.org/10.1016/j.neunet.2004.07.003)
- [A discrete time neural network model with spiking neurons: II: Dynamics with noise](https://doi.org/10.1007/s00285-010-0358-4)
- [The Information Bottleneck Problem and Its Applications in Machine Learning](https://arxiv.org/abs/2004.14941)
  - “The information bottleneck (IB) theory recently emerged as a bold information-theoretic paradigm for analyzing DL systems.
  Adopting mutual information as the figure of merit, it suggests that the best representation T should be maximally informative about Y while minimizing the mutual information with X.” (a.k.a. compression)
- [Neurons detect cognitive boundaries to structure episodic memories in humans](https://doi.org/10.1038/s41593-022-01020-w)
- [Why think step by step? Reasoning emerges from the locality of experience](https://arxiv.org/abs/2304.03843)
- [Accurate online training of dynamical spiking neural networks through Forward Propagation Through Time](https://arxiv.org/abs/2112.11231)
- [Dynamics-Aware Unsupervised Discovery of Skills](https://arxiv.org/abs/1907.01657)
- [Fragmentation instability in aggregating systems](https://doi.org/10.1016/j.physa.2022.127021)
- [Rethinking the performance comparison between SNNs and ANNs](https://doi.org/10.1016/j.neunet.2019.09.005)
- [A survey on computationally efficient neural architecture search](https://doi.org/10.1016/j.jai.2022.100002)
- [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760)
- [Interpreting neural computations by examining intrinsic and embedding dimensionality of neural activity](https://arxiv.org/abs/2107.04084)
  - "Task-relevant computations usually depend on structured neural activity whose dimensionality is lower than that of the state space"
  - "we refer to the number of Euclidean dimensions that are required to capture a given fraction of the structured activity as the embedding dimensionality of the data"
  - "While the embedding dimensionality carries information about structure, because of an assumption of linearity, it does not in general correspond to the number of independent variables needed to describe the data ... we call the number of independent variables the intrinsic dimension, and we refer to each independent variable describing the neural activity as a latent variable."
  - talks about instances that have been shown to have higher embedding than intrinsic dimensionality
  - "we focus on the key question of how latent variables and their embedding might relate to task variables and the underlying computations."
  - "the intrinsic dimensionality of neural activity is largely determined by three sources of information: (1) incoming stimuli, (2) ongoing movements, and (3) the multitude of latent variables that characterize prior experiences and future expectations."
  - "In early sensory areas, the intrinsic dimensionality is expected to be strongly associated with incoming stimuli."
  - "signals in the primary motor cortex seem to carry information about the upcoming movement without regard to higher order latent variables ... the intrinsic dimensionality in the late stages of the motor system seem to be strongly tied to ongoing movements"
  - "Although the general principles that govern embedding dimensionality are not known, several computationally inspired hypotheses have been proposed.
  One dominant hypothesis is that the information in any given brain area is extracted by other areas and peripheral systems through a linear readout.
  A linear readout scheme is a weighted average of the activity across neurons and has an intuitive geometric interpretation: it is a projection of the neural activity in the full Euclidean state space along a specific direction.
  One common strategy to evaluate this hypothesis is to quantify the degree to which a linear decoder can extract desired information from population activity in a brain area."
  - "An extension of this hypothesis is that embedding across a population of neurons is organized such that different linear decoders can extract information about different task-relevant variables without interference.
  For example, movement and movement preparation signals in monkeys’ motor cortex reside in orthogonal subspaces [53].
  This organization could ensure that preparation does not trigger movement [54,55], and may help protect previous motor memories [56]. Similar principles might govern interactions across cortical areas, by confining to orthogonal subspaces information that is private to an area and information that is communicated [57,58] ... We note however, that despite strong enthusiasm, direct evidence that the brain processes and/or communicates information through orthogonal linear decoders is wanting."
  - "In general, high-dimensional embeddings with more degrees of freedom can facilitate extraction of task-relevant variables without interference (Rigotti et al. 2013; Cayco-Gajic et al. 2017; Cayco-Gajic and Silver 2019; Litwin-Kumar et al. 2017; Lanore et al. 2021).
  However, embedding information in arbitrarily high dimensional subspaces can have adverse effects for generalization [64].
  To improve generalization, embeddings have to be appropriately constrained to capture the structural relationships and inherent invariances in the environment [10,38,65].
  A theory for the ensuing trade-offs has been recently developed for the case where the activity is organized in multiple disjoint manifolds corresponding to different categories [66] and applied to interpret representations in the visual system [67] and in deep networks [68].
  It is also possible to organize information embedding such that certain linear projection reflect information in more abstract form and therefore enable generalization, while others enable finer discrimination [15]."
  - "The utility of linear decodability however, becomes less clear for intermediate stages of information processing in higher brain areas that carry information about latent variables that support flexible mental computations.
  While an experimenter may apply linear decoders to find information about a hypothesized latent variable in a certain brain area, there is no a priori reason to assume that the brain relies on such decoders."
  - "For instance, ring-like manifolds, on which activity is represented by a single angular latent variable, can emerge from only weak structure in the connectivity"
- [Model-agnostic Measure of Generalization Difficulty](https://arxiv.org/abs/2305.01034)
- [Adaptive Inference through Early-Exit Networks: Design, Challenges and Directions](https://arxiv.org/abs/2106.05022)
  - very interesting survey of early-exit networks for adaptive (progressive) inference, in which each sample can exit early depending on its difficulty, the confidence of the prediction and potential application-specific service-level objectives
  - probably use the "vanilla backbone networks, enhanced with early exits along their depth" approach because modularity would be useful for the gene representations
    - "when disentangling the backbone network’s design from the early exits, one can have the flexibility of lazily selecting the architecture of the latter ones"
  - "existence of residual connections spanning across early exits can help generalisability of the network"
  - "maintaining multiple feature size representations, can prove detrimental in terms of model footprint"
  - even though using a non-uniform architecture for the early exits increases the search space, it also allows for tradeoffs between "The number (and type) of exit-specific layers accuracy vs. their overhead"
  - "too many early classifiers can negatively impact convergence when training end-to-end"
  - equidistant vs variable distance "decision depends on the use-case, the exit rate and the accuracy of each early exit"
  - "inter-exit distance is not actual 'depth', but can be quantified by means of FLOPs or parameters in the network"
  - train network and early exits together
    - "joint loss function is shaped which sums intermediate and the last output losses (𝐿_𝑡𝑎𝑠𝑘^(𝑖)) in a weighted manner (Eq. 1) and then backpropagates the signals to the respective parts of the network"
    - "accuracy of this approach can be higher both for the intermediate (𝑦𝑖<𝑁) and the last exit (𝑦𝑁)" but "not guaranteed due to cross-talk between exits"
    - "interplay of multiple backpropagation signals and the relative weighting (𝑤𝑖) of the loss components" finnicky w.r.t. "enabl[ing] the extraction of reusable features across exits"
  - train separately
    - first train the backbone (or take a pretrained one), then freeze it, attach the early exits and train them
    - "means that each exit is only fine-tuning its own layers and does not affect the convergence of the rest of the network"
    - no "cross talk between classifiers nor need to hand-tune the loss function", which allows "more exit variants [to] be placed at arbitrary positions in the network and be trained in parallel, offering scalability in training while leaving the selection of exit heads for deployment time"
    - "more restrictive in terms of degrees of freedom on the overall model changes, and thus can yield lower accuracy than an optimised jointly trained variant."
  - can use knowledge distillation setup where "the student 𝑖 is typically an early exit and the teacher 𝑗 can be a subsequent or the last exit"
    - hyperparameters:
      - distillation temperature (𝑇) "controls how 'peaky' the teacher softmax (soft labels) should be"
      - alpha (𝛼) "balances the learning objective between ground truth (𝑦) and soft labels (𝑦𝑗)"
  - to deal with non-IID and inference-context-specific variation, can customize early exits "while retaining the performance of the last exit in the source global domain"
    - can still be used in conjunction with knowledge distillation
  - 3 main deployment methods: subnet-based inference (up to a specific exit), anytime adaptive inference (each sample exits early depending on difficulty), budgeted adaptive inference ("maximise the throughput of correct predictions" given i.e. a total latency budget)
  - confidence-based exit rules have been criticised for "the need to manually define an arbitrary threshold"
  - a learned exit decision can be independent of the other exits (the Markov property) or can also take the outputs of adjacent exits into account
- [Network of Evolvable Neural Units: Evolving to Learn at a Synaptic Level](https://arxiv.org/abs/1912.07589)
  - uses 4-gate recurrent nodes (reset, update, cell, output)
  - each node uses same shared gate parameters
  - each gate is a single layer feedforward network with nonlinear activation that has the same number of outputs as there are memory states
  - this reduces the required chromosomes to two
- [Leveraging dendritic properties to advance machine learning and neuro-inspired computing](https://arxiv.org/abs/2306.08007)
- [Dendrites and Efficiency: Optimizing Performance and Resource Utilization](https://arxiv.org/abs/2306.07101)
- [Faith and Fate: Limits of Transformers on Compositionality](https://arxiv.org/abs/2305.18654)
- [Building transformers from neurons and astrocytes](https://doi.org/10.1073/pnas.2219150120)

---

## Abbreviations
- CR-LSO: Convexity Regularized Latent Space Optimization
- ICNN: Input Convex Neural Network

## References
1. [An Empirical Review of Automated Machine Learning](https://doi.org/10.3390/computers10010011)
2. [AutoML: A survey of the state-of-the-art](https://doi.org/10.1016/j.knosys.2020.106622)
3. [Automated machine learning: Review of the state-of-the-art and opportunities for healthcare](https://www.sciencedirect.com/science/article/pii/S0933365719310437)
4. [A Systematic Literature Review of the Successors of “NeuroEvolution of Augmenting Topologies”](https://doi.org/10.1162/evco_a_00282)
5. [Neural Architecture Search without Training](https://arxiv.org/abs/2006.04647)
6. [Spiking Neural Networks and online learning: An overview and perspectives](https://doi.org/10.1016/j.neunet.2019.09.004)
7. [Supervised learning in spiking neural networks: A review of algorithms and evaluations](https://doi.org/10.1016/j.neunet.2020.02.011)
8. [A review of learning in biologically plausible spiking neural networks](https://doi.org/10.1016/j.neunet.2019.09.036)
9. [Training Spiking Neural Networks Using Lessons From Deep Learning](https://arxiv.org/abs/2109.12894)
10. [Deep Residual Learning in Spiking Neural Networks](https://proceedings.neurips.cc/paper_files/paper/2021/hash/afe434653a898da20044041262b3ac74-Abstract.html)
11. [Event-based backpropagation can compute exact gradients for spiking neural networks](https://doi.org/10.1038/s41598-021-91786-z)
12. [Symmetric spike timing-dependent plasticity at CA3–CA3 synapses optimizes storage and recall in autoassociative networks](https://www.nature.com/articles/ncomms11552)
13. [Attention Spiking Neural Networks](https://arxiv.org/abs/2209.13929)
14. [Foundations and Modeling of Dynamic Networks Using Dynamic Graph Neural Networks: A Survey](https://ieeexplore.ieee.org/abstract/document/9439502)
15. [The synchronized dynamics of time-varying networks](https://doi.org/10.1016/j.physrep.2021.10.006)
16. [Multimodality in meta-learning: A comprehensive survey](https://doi.org/10.1016/j.knosys.2022.108976)
17. [Meta-Learning in Neural Networks: A Survey](https://doi.org/10.1109/TPAMI.2021.3079209)
18. [Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks](https://proceedings.mlr.press/v70/finn17a.html)
19. [Perceiver: General Perception with Iterative Attention](https://arxiv.org/abs/2103.03206)
20. [A Generalist Agent](https://openreview.net/forum?id=1ikK0kHjvj)
21. [PaLM-E: An Embodied Multimodal Language Model](https://arxiv.org/abs/2303.03378)
22. [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
23. [Investigating the Limitations of Transformers with Simple Arithmetic Tasks](https://arxiv.org/abs/2102.13019)
24. [Transformers in Vision: A Survey](https://arxiv.org/abs/2101.01169)
25. [Coinductive guide to inductive transformer heads](https://arxiv.org/abs/2302.01834)
26. [Addressing Some Limitations of Transformers with Feedback Memory](https://arxiv.org/abs/2002.09402)
27. [Rethinking the Role of Demonstrations: What Makes In-Context Learning Work?](https://arxiv.org/abs/2202.12837)
28. [Why Can GPT Learn In-Context? Language Models Secretly Perform Gradient Descent as Meta-Optimizers](https://doi.org/10.18653/v1/2023.findings-acl.247)
29. [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)
30. [Emergence of Scale-free Graphs in Dynamical Spiking Neural Networks](https://doi.org/10.1109/IJCNN.2007.4371052)
31. [Learning place cells, grid cells and invariances with excitatory and inhibitory plasticity](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5927772/)
32. [On the approximation by single hidden layer feedforward neural networks with fixed weights](https://arxiv.org/abs/1708.06219)
33. [Compressive Transformers for Long-Range Sequence Modelling](https://arxiv.org/abs/1911.05507)
34. [Compressed Learning: A Deep Neural Network Approach](https://arxiv.org/abs/1610.09615)
35. [Rethinking Lossy Compression: The Rate-Distortion-Perception Tradeoff](https://proceedings.mlr.press/v97/blau19a.html)
36. [Compression for AGI - Jack Rae | Stanford MLSys #76](https://www.youtube.com/watch?v=dO4TPJkeaaU)
37. [How learning unfolds in the brain: toward an optimization view](https://www.sciencedirect.com/science/article/pii/S0896627321006772)
38. [Orbitofrontal Cortex as a Cognitive Map of Task Space](https://www.sciencedirect.com/science/article/pii/S0896627313010398)
39. [Population coding in the cerebellum: a machine learning perspective](https://pubmed.ncbi.nlm.nih.gov/33112717/)
40. [A bio-inspired bistable recurrent cell allows for long-lasting memory](https://arxiv.org/abs/2006.05252)
41. [Scale-Invariant Memory Representations Emerge from Moiré Interference between Grid Fields That Produce Theta Oscillations: A Computational Model](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6672484/)
42. [Scale-Invariance and Self-Similar 'Wavelet' Transforms: An Analysis of Natural Scenes and Mammalian Visual Systems](http://redwood.psych.cornell.edu/papers/field-1993.pdf) ([archived copy](https://web.archive.org/web/20230620231759/http://redwood.psych.cornell.edu/papers/field-1993.pdf))
43. [A Comprehensive Survey of Continual Learning: Theory, Method and Application](https://arxiv.org/abs/2302.00487)
44. [Riemannian Walk for Incremental Learning: Understanding Forgetting and Intransigence](https://arxiv.org/abs/1801.10112)
45. [Gradient Episodic Memory for Continual Learning](https://arxiv.org/abs/1706.08840)
46. [Signaling Mechanisms Linking Neuronal Activity to Gene Expression and Plasticity of the Nervous System](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC2728073/)
47. [Neuronal Activity–Regulated Gene Transcription in Synapse Development and Cognitive Function](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3098681/)
48. [Neural Coding in Spiking Neural Networks: A Comparative Study for Robust Neuromorphic Systems](https://www.frontiersin.org/articles/10.3389/fnins.2021.638474/full)
49. [Lifelong learning of human actions with deep neural network self-organization](https://www.sciencedirect.com/science/article/pii/S0893608017302034)
50. [Brain-inspired learning in artificial neural networks: a review](https://arxiv.org/abs/2305.11252)
51. [There's Plenty of Room Right Here: Biological Systems as Evolved, Overloaded, Multi-scale Machines](https://arxiv.org/abs/2212.10675)
52. [Universal Mechanical Polycomputation in Granular Matter](https://arxiv.org/abs/2305.17872)
53. [A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II](https://doi.org/10.1109/4235.996017)
54. [GraphVAE: Towards Generation of Small Graphs Using Variational Autoencoders](https://arxiv.org/abs/1802.03480)
55. [Modeling by shortest data description](https://doi.org/10.1016/0005-1098(78)90005-5)
56. [X. Rao, B. Zhao and D. Liu, “CR-LSO: Convex Neural Architecture Optimization in the Latent Space of Graph Variational Autoencoder With Input Convex Neural Networks,” IEEE Transactions on Emerging Topics in Computational Intelligence, vol. 10, no. 2, pp. 1298–1310, 2026.](https://doi.org/10.1109/TETCI.2026.3657923) ([arXiv:2211.05950](https://arxiv.org/abs/2211.05950))
57. [Y. Liu and J. Liu, “A surrogate evolutionary neural architecture search algorithm for graph neural networks,” Applied Soft Computing, vol. 144, Art. no. 110485, 2023 (CTFGNAS).](https://doi.org/10.1016/j.asoc.2023.110485)
58. [H.-P. Cheng, T. Zhang, Y. Zhang, S. Li, F. Liang, F. Yan, M. Li, V. Chandra, H. Li and Y. Chen, “NASGEM: Neural Architecture Search via Graph Embedding Method,” Proceedings of the AAAI Conference on Artificial Intelligence, vol. 35, no. 8, pp. 7090–7098, 2021.](https://doi.org/10.1609/aaai.v35i8.16872)
59. [D-VAE: A Variational Autoencoder for Directed Acyclic Graphs](https://proceedings.neurips.cc/paper_files/paper/2019/hash/e205ee2a5de471a70c1fd1b46033a75f-Abstract.html)
60. [Directed Acyclic Graph Neural Networks](https://openreview.net/forum?id=JbuYF437WB6)
61. [Neural Architecture Search for Spiking Neural Networks](https://doi.org/10.1007/978-3-031-20053-3_3)
62. [K. O. Stanley and R. Miikkulainen, “Evolving Neural Networks through Augmenting Topologies,” Evolutionary Computation, vol. 10, no. 2, pp. 99–127, 2002.](https://doi.org/10.1162/106365602320169811)
63. [B. Amos, L. Xu and J. Z. Kolter, “Input Convex Neural Networks,” Proceedings of the 34th International Conference on Machine Learning, PMLR, vol. 70, pp. 146–155, 2017.](https://proceedings.mlr.press/v70/amos17b.html) ([arXiv:1609.07152](https://arxiv.org/abs/1609.07152))
64. [A. Kendall, Y. Gal and R. Cipolla, “Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics,” 2018 IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 7482–7491, 2018.](https://doi.org/10.1109/CVPR.2018.00781) ([arXiv:1705.07115](https://arxiv.org/abs/1705.07115))
65. [P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò and Y. Bengio, “Graph Attention Networks,” International Conference on Learning Representations, 2018.](https://openreview.net/forum?id=rJXMpikCZ) ([arXiv:1710.10903](https://arxiv.org/abs/1710.10903))
