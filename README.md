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

- The shared attribute vocabulary assigns explicit `<SOS>`/`<EOS>` tokens and exposes helpers that serialize each node’s dynamic attributes into deterministic name sequences.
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
When this value spikes, the attr-name RNN is being asked to learn for nodes whose op kind is already incorrect, so the trainer withholds the loss to avoid corrupting the schema-specific vocab; lowering it indicates the decoder is matching operator kinds before emitting attributes.

Leaving the cycle unset (the default) trains every module in every epoch.
`OnlineTrainer.teacher_force_pass` unfreezes all modules, so that its rehearsal updates the entire stack regardless of the cycle; the next epoch of `OnlineTrainer.train` returns to the cycle (no script of the repository calls `teacher_force_pass`).
The rehearsal minimizes the two reconstruction losses alone, without the KL, fitness and Weisfeiler–Lehman alignment terms of `OnlineTrainer.train`.
It multiplies the teacher-forced losses of node types, attribute names, attribute values and attribute value lengths by `teacher_force_weight` (2.0 by default; `OnlineTrainer.train` uses 1).
It rehearses the graphs of `extra_graphs` (dictionaries with the keys `node_types`, `edge_index` and `node_attributes`, as the decoder returns them) together with the stored graphs.

### Graph-VAE Offspring and Planned Cross-Species Crossover

Another part of the project is a variational autoencoder (VAE) meant to allow structural recombination of network architectures without aligning their genes.
Traditional neuroevolution methods like NEAT use crossover within the same "species" of networks and rely on aligning genes (nodes and connections) based on historical markers to recombine two parents.
Those methods struggle to recombine vastly different topologies because the correspondence between parts of two very different networks is ambiguous.
The approach addresses this by **learning a continuous encoding of network graphs** with a variational autoencoder for directed acyclic graphs.
It follows D-VAE ([59](#references)) in decoding a graph node by node and is in the line of GraphVAE ([54](#references)), which encodes and generates small molecular graphs.
It has two encoders.
The default of `GraphEncoder` (`message_passing="attention"`) attends, like DAGNN's aggregator ([60](#references)), over each node's predecessors, but it also attends over the node itself and updates all nodes at once from the previous layer, as a graph attention layer does, rather than in topological order as DAGNN does; it then takes the mean of the node states.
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
To keep latent descent smooth, the VAE’s fitness head itself is an Input Convex Neural Network (ICNN), with a learned log-scale per metric, inspired by the convexity-regularized latent space optimization (CR-LSO) paper ([56](#references)).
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
In the runs that this README reports, no decoded child or proposal was a valid optimizer: in the TorchScript pipeline no child, bred by NEAT or decoded, could compute a gradient step (see [Why it exists](#why-it-exists)); on update-rule graphs, at commit `57d8c65`, no decoded proposal was a valid optimizer (see [Graph VAE on update-rule graphs](#graph-vae-on-update-rule-graphs)).
The latent space is meant to compress the combinatorially large search space of all networks into a more tractable form.
The intended effect is **increased diversity** of candidate solutions and the ability to discover network motifs that conventional genetic operators might miss.
* **Weisfeiler–Lehman Structural Alignment (NASGEM-inspired):** During VAE training (when `OnlineTrainer.wl_loss_weight` is above 0), a Weisfeiler–Lehman colour histogram is computed for each graph in a minibatch (the relative frequencies of node colours after the last refinement round), and the mean squared difference between the Euclidean distances among these histograms and the Euclidean distances among latent codes (each scaled by its largest value in the batch) is penalized.
This WL alignment loss, set by the `OnlineTrainer` attributes `wl_loss_weight` (0, the default, turns it off) and `wl_kernel_iterations` (refinement rounds, 2 by default), is meant to keep structurally similar optimizers close in latent space and to push apart graphs with distinct WL fingerprints.
It adapts NASGEM’s kernel-guided encoder training ([58](#references)), which trains the encoder so that the cosine similarity of two graph embeddings matches the WL kernel value of the two graphs (NASGEM prefers cosine similarity to Euclidean distance because it is scale-invariant and bounded, so that it can be compared with the WL kernel value); here Euclidean distances between latent codes are compared with Euclidean distances between WL histograms instead.

### Other explanations to incorporate (!!TODO)

Adaptive metric scaling for the fitness predictor uses a learned log-variance per metric inside the [`FitnessPredictor`](search_space_compression.py).
Each metric’s squared canonical error is modulated by `exp(-s_i)` and regularized by `s_i`, where `s_i` is the head’s log variance parameter (initialized at 0).
This is meant to keep gradients for very different metrics (e.g., rule complexity against a standardized loss) closer to the same numeric range without per-generation normalization, while each metric's `guidance_weight` still expresses an explicit preference.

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
This is the kind of space searched by Bello et al. (2017, "Neural Optimizer Search with Reinforcement Learning", arXiv:1709.07417) and Chen et al. (2023, "Symbolic Discovery of Optimization Algorithms", arXiv:2302.06675); it gives up the evolution of control flow (loops), which the TorchScript genomes of the earlier pipeline could hold (see [History](#history)).
Ten seed rules (SGD, sign-SGD, momentum, Nesterov, Adagrad, RMSProp, Adam, AdamW, AdaBelief, Lion) are built in the same format; `tests/test_update_rule_graph.py` checks seven of them against `torch.optim` step for step.

`evolve_update_rules.py` tunes each seed's learning rate on the meta-training tasks, evolves with NEAT under Pareto ranking of final validation loss, training-loss area and rule complexity, then compares the evolved rule with every tuned seed on tasks it never saw (paired Wilcoxon signed-rank test):

```
python evolve_update_rules.py --generations 40 --random-seed 0 --output-dir artifacts/update_rules/area_seed0
```

`--selection-objective` (`final_validation`, the default, `training_area` or `validation_area`) sets what the learning-rate tuning, the Pareto tie-break and the choice of the returned rule minimize.
Since commit `8f18dad` a run also searches with the same budget in two control arms (random search over each seed's own hyperparameters and an evolution that changes constants only), chooses the rule of every method on separate selection problems and scores on four problem families; `python evolve_update_rules.py --help` describes the protocol.

### Results on the first benchmark (commit 57d8c65)
These runs used the code of commit `57d8c65` (25 December 2026): 3 random seeds, 40 generations, 60 genomes, 8 meta-training and 40 held-out `RegressionTask` problems, seeds tuned in their learning rate only and no control arms.
The current code uses other problems and baselines (see [What it is](#what-it-is)); its results are not in this README yet.

Geometric mean over the 40 held-out problems of (mean training loss / initial training loss), lower is faster, and of (final validation loss / initial validation loss):

| run | horizon | evolved: training area | best tuned seed: training area | evolved: validation | best tuned seed: validation |
|---|---|---|---|---|---|
| 0 | 30 steps | 0.595 | 0.651 (AdaBelief) | 0.895 | 0.697 (Nesterov) |
| 0 | 150 steps | 0.233 | 0.326 (AdaBelief) | 1.302 | 0.720 (SGD) |
| 1 | 30 steps | 0.715 | 0.695 (AdaBelief) | 0.749 | 0.743 (Nesterov) |
| 1 | 150 steps | 0.602 | 0.356 (AdaBelief) | 0.848 | 0.756 (SGD) |
| 2 | 30 steps | 0.579 | 0.604 (AdaBelief) | 0.743 | 0.627 (Nesterov) |
| 2 | 150 steps | 0.253 | 0.332 (AdaBelief) | 1.117 | 0.641 (SGD) |

- In runs 0 and 2 the evolved rule lowers training loss faster than every tuned seed on held-out problems (faster than AdaBelief, the fastest seed, on 32 of 40 and 30 of 40 problems at 30 steps and on 40 of 40 and 39 of 40 at 150 steps, two-sided p <= 0.0011; against every other seed p <= 0.039). In run 1 it does not (faster than AdaBelief on 16 of 40, p = 0.044 against it).
- The same rules generalize worse. In runs 0 and 2 the evolved rule has higher validation loss than SGD on 38 of 40 and 35 of 40 problems at 30 steps, and at 150 steps its validation loss is above the initial value (ratios 1.302 and 1.117). Tuned Adam, AdamW and AdaBelief show the same pattern at 150 steps.
- So the search optimizes what it is asked to, and on this benchmark that is fitting noise faster. With `--selection-objective final_validation` a 3-generation run (6 held-out problems) returned plain SGD with a retuned step size and no significant difference from the tuned seeds. `RegressionTask` with the current models does not separate optimizers by generalization, so a claim that evolution finds a better optimizer needs other tasks.
- Limits: three runs; seeds are tuned over one learning-rate factor at 30 steps and are not retuned for 150; 10 seeds, 2 objectives and 2 horizons are compared without multiplicity correction.

### Graph VAE on update-rule graphs
`update_rule_vae_bridge.py` converts a genome to the VAE's graph format and back. The VAE has no edge attributes, so each connection becomes a node that carries the weight's sign and log10 magnitude; the round trip is exact for all ten seeds and preserves the updates of mutated rules (tested).
`scripts/evaluate_latent_guidance.py` trains `SelfCompressingFitnessRegularizedDAGVAE` on scored rules and measures prediction, reconstruction and proposals against mutation. It trains without the Weisfeiler–Lehman alignment loss (weight 0).
It uses the asynchronous encoder by default; `--message-passing attention` selects the attention encoder, the default of `GraphEncoder`.
`--random-seed` sets the problems and the rules, and `--training-seed` (by default the same value) the initial weights, the batch order, the noise of training and the draws after it, so two encoders can be trained on the same rules from the same initial decoder and compared rule by rule.
The table was measured at commit `57d8c65`, on the first benchmark; the decoder, the graph format and the script have changed since, and the table does not describe the current code:

| measurement | 240 training rules, 30 epochs | 10 training rules, 200 epochs |
|---|---|---|
| Spearman correlation of the latent fitness head with training-loss area, held-out rules | 0.31 (n = 60); ridge regression on six graph counts: 0.34 | not meaningful (n = 2) |
| training rules decoded from their own latent mean with the same structure | 0 of 100 | 0 of 10 |
| repairs needed per decoded graph (mean) | 19.4 | 15.4 |
| valid optimizers among decoded proposals (perturbed parents, descent on predicted area, prior samples) | 0 of 300 | 0 of 60 |
| valid optimizers among one-mutation children of the same parents | 72 of 100 (45 new structures) | 11 of 20 |
| seconds: training the VAE / scoring every rule | 2042 / 136 | 606 / 5 |

At these settings the VAE adds nothing to the search: its fitness head ranks held-out rules no better than a six-feature ridge regression, the decoder does not reproduce a rule it was trained on even when it has only ten to memorize and no decoded proposal was a valid optimizer.
Not established: whether the failure lies in training (teacher-forced losses that do not transfer to free-running decoding), in decoding at inference or in settings of this script (one latent size, one KL weight, at most 200 epochs). The memorization case is the one to debug first, because a decoder that cannot return ten memorized graphs cannot guide a search.

## History
Until 26 December 2026 the repository also held the TorchScript pipeline, an earlier search for optimizers.
`main.py` evolved optimizers as TorchScript graphs with NEAT (`population.GuidedPopulation`), starting from the 26 seed optimizers in `computation_graphs/optimizers/`.
In each species the graph VAE was to decode about half of the children that were not elites; NEAT crossover and mutation bred the rest, and a bred child whose optimizer did not update parameters in a short trial run was replaced by a random minimal graph, which was kept even when it failed that trial too.
No child of the pipeline, bred by NEAT or decoded by the VAE, could compute a gradient step (see [Why it exists](#why-it-exists)).
The tag `legacy-torchscript-pipeline` marks commit `2066118`, which holds the pipeline with its tests and documentation.

## Other Papers that Might be Useful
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
56. [X. Rao, B. Zhao, and D. Liu, “CR-LSO: Convex Neural Architecture Optimization in the Latent Space of Graph Variational Autoencoder with Input Convex Neural Networks,” arXiv, Nov. 2022, doi: 10.48550/arXiv.2211.05950.](https://arxiv.org/abs/2211.05950)
57. [Y. Liu and J. Liu, “A surrogate evolutionary neural architecture search algorithm for graph neural networks,” Applied Soft Computing, vol. 144, Art. no. 110485, 2023 (CTFGNAS).](https://doi.org/10.1016/j.asoc.2023.110485)
58. [H.-P. Cheng, T. Zhang, Y. Zhang, S. Li, F. Liang, F. Yan, M. Li, V. Chandra, H. Li and Y. Chen, “NASGEM: Neural Architecture Search via Graph Embedding Method,” Proceedings of the AAAI Conference on Artificial Intelligence, vol. 35, no. 8, pp. 7090–7098, 2021.](https://doi.org/10.1609/aaai.v35i8.16872)
59. [D-VAE: A Variational Autoencoder for Directed Acyclic Graphs](https://proceedings.neurips.cc/paper_files/paper/2019/hash/e205ee2a5de471a70c1fd1b46033a75f-Abstract.html)
60. [Directed Acyclic Graph Neural Networks](https://openreview.net/forum?id=JbuYF437WB6)
61. [Neural Architecture Search for Spiking Neural Networks](https://doi.org/10.1007/978-3-031-20053-3_3)
