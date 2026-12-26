# Learning to Learn: Memory-Guided Evolution of Computation Graphs via Self-Compressing Fitness-Regularized Latent Space

## Contents
- [Setup and Tests](#setup-and-tests)
- [Existing Literature](#existing-literature)
  - [Neural Architecture Search](#neural-architecture-search)
- [Proposed Solution](#proposed-solution)
  - [Initial Population](#initial-population)
  - [Multi-Objective Fitness (Pareto Optimization)](#multi-objective-fitness-pareto-optimization)
  - [Canonicalized Metrics for Surrogate Guidance](#canonicalized-metrics-for-surrogate-guidance)
  - [Handling Invalid Guided Offspring](#handling-invalid-guided-offspring)
  - [Stabilizing Graph Decoding](#stabilizing-graph-decoding)
  - [Module Freeze Scheduling](#module-freeze-scheduling)
  - [Latent Decoder Relaxation](#latent-decoder-relaxation)
  - [Graph-VAE Offspring and Planned Cross-Species Crossover](#graph-vae-offspring-and-planned-cross-species-crossover)
  - [Other explanations to incorporate](#other-explanations-to-incorporate-todo)
- [Update-Rule Search](#update-rule-search-added-25-december-2026)
  - [Why it exists](#why-it-exists)
  - [What it is](#what-it-is)
  - [Results on the first benchmark (commit 57d8c65)](#results-on-the-first-benchmark-commit-57d8c65)
  - [Graph VAE on update-rule graphs](#graph-vae-on-update-rule-graphs)
- [Experiment Tracking and CLI options](#experiment-tracking-and-cli-options)
- [Visualizing Final Population Snapshots](#visualizing-final-population-snapshots)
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
- Without the extra index, `pip` installs the CUDA build of PyTorch on Linux: about 3.2 GB of packages in place of 0.44 GB (resolver dry runs, 25 December 2026).
- `requirements.txt` holds `torch<2.16`. PyTorch 2.16.0 has no `torch.jit.script`, `torch.jit.load` or `torch.jit.save`, which `main.py` and the seed optimizers call.
- The tests need no generated files and write nothing into the repository. `main.py` needs the TorchScript file of every seed optimizer: build them with `python scripts/build_seed_optimizers.py` (`create-optimizer-graphs.sh` calls the same script).
- `.github/workflows/ci.yml` runs the formatters in check mode, a check for undefined names and star imports (`ruff check --select F821,F811,F823,F403,F405 .`), the tests, the seed build, `--help` of every entry point and a small run of the update-rule search on every pull request and on every push to `main` or to a `claude/` branch. A second job installs the newest package versions that `requirements.txt` allows, without the constraints file, and runs the tests under Python 3.12 and 3.13 every Monday.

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
### Initial Population
`computation_graphs/optimizers/` includes TorchScript optimizers that seed generation 0. The following algorithms are available out of the box:

- Plain SGD family: `gradient_descent_backprop.py`, `momentum_sgd_backprop.py`, `nesterov_sgd_backprop.py`, `sgdw_backprop.py`
- Classic adaptive methods: `adagrad_backprop.py`, `rmsprop_backprop.py`, `adagrad_norm_backprop.py`, `rmsprop_norm_backprop.py`
- Adam-family variants: `adam_backprop.py`, `adamw_backprop.py`, `radam_backprop.py`, `qhadam_backprop.py`, `yogi_backprop.py`, `ada_belief_backprop.py`, `lamb_backprop.py`
- Other adaptive/normalized optimizers: `adafactor_backprop.py`, `adan_backprop.py`, `adanorm_backprop.py`
- Curvature- or Hessian-aware methods: `adahessian_backprop.py`, `lion_backprop.py`, `scaled_signsgd_backprop.py`
- Lookahead / proximal hybrids: `lookahead_adam_backprop.py`, `lookahead_rmsprop_backprop.py`, `ftrl_proximal_backprop.py`
- Resilient backprop family: `rprop_backprop.py`, `irprop_plus_backprop.py`

To generate the corresponding .pt files, run `python scripts/build_seed_optimizers.py` (from any directory).

### Multi-Objective Fitness (Pareto Optimization)

A central innovation is the use of **Pareto-based multi-objective optimization** for evaluating and selecting candidate networks.
Each network (or "individual") in the population is evaluated on multiple objectives rather than a single metric.
One set of objectives reflects task performance and another reflects cost: time and memory in the TorchScript-genome search (`main.py`; at present memory is recorded as 0 for every evaluated genome, because `evaluate_optimizer` never measures it), rule complexity in the update-rule search (`evolve_update_rules.py`; the number of hidden nodes and enabled connections that affect the rule's outputs). The TorchScript-genome search also adds a novelty score by default.
Instead of combining these objectives into a single weighted fitness score, the algorithm employs **Pareto ranking** via non-dominated sorting: an individual is considered fitter if it is *Pareto-superior*-that is, better in at least one objective without being worse in any other-compared to others in the population ([53](#references)).

Pareto-based selection identifies in each generation a **Pareto front**: the solutions that no other member of the population dominates, each a different balance of objectives (for example, one network might be fast but less accurate, while another is slower but more accurate).
This approach is meant to bring several advantages for evolving learning systems:

* **Robust, Generalizable Solutions (hypothesis):**
The hypothesis is that multi-objective evolution produces more robust models than optimizing a single metric; this project has not tested it.
Non-dominated sorting ranks every genome of a better Pareto front above every genome of a worse one, so no single trade-off decides between fronts ([53](#references)); within a front, the TorchScript-genome search breaks ties by the mean of the min–max-normalized metrics (task loss and its area, time, memory (at present always 0) and, by default, the novelty score) and the update-rule search by its selection objective, rather than by NSGA-II's crowding distance.
Neither search saves its fronts. The TorchScript-genome search logs each evaluated genome's task loss, loss area, time, memory (at present always 0) and fitness, whose integer part identifies the genome's front, so each generation's fronts can be read from that log; the novelty score, an objective by default, is logged only as a mean per species, so the fronts cannot be recomputed from the logged metrics. The update-rule search would need new code to save its fronts.
* **Favoring Minimal Architectures:**
By treating cost as objectives to minimize (time in the TorchScript-genome search, where memory is also an objective but at present always 0, and rule complexity in the update-rule search), the evolution **favors cheaper networks among otherwise equal ones**; the hope is that the smallest networks that still perform well follow the spirit of the minimum description length (MDL) principle: choose the model that gives the shortest description of the data ([55](#references)).
The smallest networks that still perform well can be seen as what this README calls **minimum description estimates (MDEs)** of the task.
The hope is that MDEs are also easier to interpret, because they keep only the components that a given function or behavior needs.
* **No Manual Tuning of Trade-offs:**
Pareto ranking needs no weights to order the fronts (such as how much to penalize complexity); within a front, and for the reported genome, a fixed rule still decides (equal weights of the normalized metrics, or the selection objective), and guided offspring use per-metric guidance weights.
Instead of a single "optimal" network according to a weighted sum, non-dominated sorting yields in each generation a set of networks that no other member of the population dominates, which captures different compromises ([53](#references)); each run still reports one best genome (in the TorchScript-genome search the first-front genome with the highest mean of the normalized metrics; in the update-rule search, among the candidates that were best on the meta-training problems, the one with the best selection objective on the separate selection problems).
This is especially useful in research contexts, where one might prefer simpler models for interpretation unless complexity is absolutely required for performance.

In summary, multi-objective evolutionary selection makes the project optimize not only for how well a network learns, but also for its cost: time in the TorchScript-genome search (memory is also an objective there, but at present it is always 0), rule complexity in the update-rule search.
The aim is to keep solutions from bloating and to steer evolution toward networks that **perform well at low cost**; whether it does so has not been measured.

### Canonicalized Metrics for Surrogate Guidance

The Pareto sorter stays weight-free, but the surrogate (Graph-VAE + predictor) must reason about heterogeneous metrics whose raw scales differ by orders of magnitude.
Two mechanisms keep the guided offspring search well-behaved:

- **Signed log-space distances:**
Each metric advertises a best value (typically 0).
Before computing the surrogate loss raw scores are converted to `sign(value - best_value) * log1p(|value - best_value|)`, compressing large ranges so that task loss, time and memory are on more similar scales.
- **Per-metric guidance weights:**
Metrics also expose a guidance weight that scales their contribution in the surrogate/predictor losses and the latent optimization loop.
Pareto ranking remains unbiased; weights only affect how the surrogate prioritizes improvements when generating children.

### Handling Invalid Guided Offspring

The guided decoder sometimes samples latent points that produce unusable computation graphs (e.g., no edges or incompatible tensor shapes), particularly in the first few generations.
To prevent these invalid or non-operative graphs from biasing the surrogate or inflating Pareto scores, every genome passes explicit validity filters before it is evaluated.
Any sample that fails (decodes to an empty DAG, cannot be rebuilt, or produces an optimizer that leaves model parameters unchanged) is assigned a deterministic penalty vector: each fitness metric is set to 10^6 times a factor between 0.2 and 1 that depends on the reason, positive for metrics to minimize and negative for metrics to maximize.
These penalties propagate into the population’s fitness log.
Invalid graphs are omitted from normalizations for pareto fronts, etc.
To keep these failures from overwhelming the surrogate model:

* Invalid graph/metric pairs are stored separately from the valid ones with a fixed penalty.
* Only a small, generation-proportional fraction of the invalid graphs are mixed into each training epoch (capped at 20% of the valid graphs), so early generations focus on valid data while later ones still learn which latent regions to avoid

This subsampling keeps the decoder from collapsing onto invalid DAGs while still providing a clear gradient signal to steer it back toward feasible graphs.

Whenever a guided graph fails these validity filters you can optionally snapshot the offending graph under `debug_guided_offspring/`. Enable this by setting `[GuidedPopulation] guided_debug_dump_enabled = true` in `neat-config`; override the saved-sample budget via `guided_debug_dump_limit` (defaults to 5). Dumps capture the raw Torch tensors that drove each rebuild so you can replay them locally. Separately, the Mermaid `.mmd` visualizations stay controlled by `guided_invalid_viz_enabled`, `guided_invalid_viz_dir`, `guided_invalid_viz_limit`, and `guided_invalid_viz_rankdir` $\element {"LR","RL","TB","BT"}$ (the format is always Mermaid). Use `guided_invalid_viz_limit` to cap how many `.mmd` diagrams are rendered per generation, while `guided_debug_dump_limit` caps how many raw tensor snapshots are serialized overall—the former keeps human-readable diagrams manageable, the latter bounds binary replay artifacts.

Guided offspring previously routed every decoded graph through a heavy repair operator; that entire stage has been removed. Now, if the decoder violates pin quotas, emits empty graphs, or produces duplicate adjacencies, the sample is rejected immediately and logged with a penalty. This keeps guided generation transparent—what you see in the debug dumps or Mermaid visualizations is exactly what the decoder produced—and shaves minutes off each generation because we no longer rebuild block registries or run validator probes twice per child.

The lifecycle table still records per-child latents, node/edge counts, and validator classifications so you can triage invalid bursts, but there is no longer a pre/post repair comparison or salvage accounting.

For deeper diagnostics, the analyzer records each sample’s latent vector and WL-subtree fingerprints:

- Pass `--latent-components k` (with an optional `--latent-csv path/to/coords.csv`) to compute a PCA projection of the buffered latents so you can spot whether the “almost inactive” offspring cluster in a specific region of the latent manifold.
- Structural drift is summarized through WL entropy/unique-color counts (`--wl-iterations` controls the histogram depth) so you can see if invalid children share a narrow motif family.

### Stabilizing Graph Decoding

The teacher-forced attribute pass is there because the attr-name GRU kept collapsing to immediate `<EOS>` tokens once the latent ARD mask pruned dimensions: nodes were still emitted, but their hyperparameter dictionaries were empty so the replay buffer could not rebuild optimizers.
Attribute values are only reconstructed after the GRU first names a field, so without positive supervision the sampler never leaves `<EOS>` and the reconstruction loss silently goes to zero.
Teacher forcing injects real attribute-name sequences so the decoder keeps emitting optimizer knobs while also keeping the node stop head synchronized with the enforced `min_pin_nodes`/required-IO quotas:

- The shared attribute vocabulary assigns explicit `<SOS>`/`<EOS>` tokens and exposes helpers that serialize each node’s dynamic attributes into deterministic name sequences.
  These targets supervise the attr-name GRU whenever ground-truth graphs exist.
- The graph decoder optionally consumes those targets, drives the GRU with embedded ground-truth tokens, and accumulates a per-step cross-entropy loss.
- The trainer groups batched node attributes, builds the token targets, passes them through the guide model, and blends the decoder’s cross-entropy into the feature reconstruction term.
- During that same pass the node-loop stop head is clamped to the larger of the teacher-provided node count and the enforced `min_pin_nodes`/IO quota, ensuring the decoder still synthesizes enough input/output pins even when the replay sample omitted them (mirrors `test_graph_decoder_teacher_forcing_extends_minimum_nodes`).

### Module Freeze Scheduling

The online trainer can rotate which submodules receive gradients each epoch to keep the decoder from collapsing while the surrogate heads learn.
Configure this with the `[GuidedPopulation]` keys `trainer_freeze_cycle` and `trainer_freeze_verbose` inside `neat-config`:

- `trainer_freeze_cycle` accepts a comma-separated list of phases.
Each phase is a `+`-delimited set of module aliases drawn from `{encoder, decoder, fitness}` (`all`/`*` expand to every available module).
Example: `trainer_freeze_cycle = decoder,encoder+fitness,all` spends one epoch on decoder-only updates, the next on encoder+fitness, and the third on a full joint update before repeating.
- `trainer_freeze_verbose = true` prints the active phase whenever it changes so you can correlate empty-graph spikes with a specific training slice.
These phases are also logged to MLflow via the `trainer_module_active_*` metrics and the `active_modules=...` suffix in trainer log lines.
- `trainer_attr_type_mismatch_skips` tracks how many nodes in that epoch skipped teacher-forced attribute/name/value supervision because the decoder predicted the wrong node type compared to the teacher graph’s `node_types`. When this value spikes, the attr-name RNN is being asked to learn for nodes whose op kind is already incorrect, so the trainer withholds the loss to avoid corrupting the schema-specific vocab; lowering it indicates the decoder is matching operator kinds before emitting attributes.

Leaving the cycle unset defaults to a balanced round-robin across whatever modules exist in the current guide.
The teacher-forcing refresh temporarily unfreezes all heads so the auxiliary rehearsal can update the entire stack regardless of the main-cycle state.

### Latent Decoder Relaxation

During guided offspring generation the latent objective includes an extra "relaxed" decode of each latent. Instead of sampling discrete nodes/edges, this pass tracks the decoder's stop and edge logits directly, which keeps the computation graph differentiable. The relaxed decode penalizes latents whose expected node count falls below the enforced pin quota, whose continue probabilities collapse before hitting the output slots, or whose expected edge mass is near zero. This injects structural feedback early, so the ICNN fitness head is no longer the only source of gradients.

Fine-tune the behavior via the `[GuidedPopulation]` config keys:

- `guided_decoder_relax_weight` (default `0.3`): scales the penalty; set to `0` to disable.
- `guided_decoder_relax_steps` / `guided_decoder_relax_edge_depth`: cap how many GRU iterations the relaxed decode performs for nodes and edges.
- `guided_decoder_relax_min_continue`: target minimum continue probability for the first `min_pin_nodes` iterations.
- `guided_decoder_relax_edge_target` (defaults to the enforced pin budget) and `guided_decoder_relax_edge_weight` (default `2.0`): require a minimum expected edge mass and control how hard that constraint pushes.

The resulting statistics (expected nodes, edges, shortfall, etc.) are logged in the guided-offspring diagnostics so you can see whether latent updates are fighting decoder constraints or the surrogate fitness loss.

### Graph-VAE Offspring and Planned Cross-Species Crossover

Another part of the project is a variational autoencoder (VAE) meant to allow structural recombination of network architectures without aligning their genes.
Traditional neuroevolution methods like NEAT use crossover within the same "species" of networks and rely on aligning genes (nodes and connections) based on historical markers to recombine two parents.
Those methods struggle to recombine vastly different topologies because the correspondence between parts of two very different networks is ambiguous.
The approach addresses this by **learning a continuous encoding of network graphs** with a variational autoencoder for directed acyclic graphs.
It follows D-VAE ([59](#references)) in decoding a graph node by node and is in the line of GraphVAE ([54](#references)), which encodes and generates small molecular graphs.
It has two encoders.
The one that `population.GuidedPopulation` uses (`GraphEncoder`'s default, `message_passing="attention"`) attends, like DAGNN's aggregator ([60](#references)), over each node's predecessors, but it also attends over the node itself and updates all nodes at once from the previous layer, as a graph attention layer does, rather than in topological order as DAGNN does; it then takes the mean of the node states.
The other (`"asynchronous"`, the default of `scripts/evaluate_latent_guidance.py`) follows the encoder of D-VAE (section 3.1 of [59](#references)): once the states of all predecessors of a node are known, a GRU cell computes the node's state from its features and the gated sum of their states, and the state of an added ending node, which the nodes without successors feed, is the state of the graph.
Networks of entirely different designs then share one latent space, in which they could **mate** by recombining their latent codes.
This is not implemented yet: each guided offspring is decoded, after a gradient step on the guidance objective, from one latent (that of one of the fittest members of its species, that of a replayed graph plus Gaussian noise, or a standard-normal sample).

The implemented module (called *SelfCompressingFitnessRegularizedDAGVAE*, in [`search_space_compression.py`](search_space_compression.py)) is meant to act as a **generative recombination mechanism** or a "cross-species mating system" for networks; in `main.py` it currently generates offspring from single latents:

* **Graph Encoding and Decoding:**
The VAE encodes computation graphs into a continuous latent vector space and decodes a latent vector back into a graph, one node at a time, up to a fixed maximum number of nodes (`GraphDecoder.max_nodes`, at least 250).
This gives networks of different topologies one common representation. Mapping graphs to a continuous latent space and back follows D-VAE ([59](#references)) and GraphVAE ([54](#references)); GraphVAE's decoder instead outputs a whole probabilistic graph (all nodes and edges, up to a predefined maximum number of nodes) in one pass.
* **Fitness-Regularized Compression:**
The VAE's training is not just a standard graph autoencoding.
It is **regularized with fitness prediction**: part of the VAE's objective is to predict the network's metrics from the latent encoding (in `main.py` the task loss, its area, time and memory; in `scripts/evaluate_latent_guidance.py` the three objectives of the update-rule search, rule complexity among them).
This means the VAE is encouraged to organize the latent space such that important features (those that correlate with high fitness) are captured in the representation.
Dimensions of the latent vector that do not contribute to explaining variation in performance tend to be pruned out automatically (using techniques like Automatic Relevance Determination).
The intended result is a compressed, fitness-informed search space: a smooth landscape where distances reflect differences in network capability. At commit `57d8c65` the latent fitness head ranked held-out update rules no better than a ridge regression on six graph counts (see [Graph VAE on update-rule graphs](#graph-vae-on-update-rule-graphs)).
* **Convex ICNN Guidance:**
To keep latent descent smooth, the guide model’s fitness head itself is an Input Convex Neural Network (ICNN), with a learned log-scale per metric, inspired by the convexity-regularized latent space optimization (CR-LSO) paper ([56](#references)).
As in CR-LSO, the ICNN keeps the weights on each layer's input from the previous layer (between hidden layers and into the output) non-negative (here a softplus of the raw parameters) and uses convex, non-decreasing activations (here softplus), while the direct connections from the latent vector to each layer are unconstrained; each predicted metric is therefore a convex function of the latent vector.
Guided offspring generation does not minimize these predictions themselves.
By default, for each latent, it takes a gradient step on the weighted squared signed-log distance of one randomly chosen metric to its best value, plus a smaller penalty (weight 0.6) on the other metrics' distances beyond a tolerance of 0.05, plus structure, decoder and latent-tether penalties; that objective is not convex in the latent vector.
Three defects of `population.py` limit this at present: each latent gets a single Adam step, because the step comes after the loop over `latent_steps` (so the latent tether, which measures the distance from the starting latents, is zero at that step and has no effect); with the novelty archive on (the default) the guidance weights are matched to the predictor's outputs by position, so Time Cost gets weight 0; and Memory Cost is 0 for every evaluated genome, because `evaluate_optimizer` never measures memory (penalized genomes get the penalty value instead).
The intent is to reduce empty or duplicate decodes, assumed to come from a jagged surrogate landscape (not measured); the ICNN is the only fitness head, so no parallel MLP head is needed.
The ICNN predictor is jointly trained alongside the other signals (reconstruction from decoder, KL divergence, and learned L2 log-variance).
* **Cross-Species Mating via Latent Interpolation (not implemented yet):**
Once networks are encoded in this latent space, **any two networks** could be recombined by interpolating or randomly mixing their latent vectors and then decoding the result.
In other words, the VAE would enable **cross-species crossover**: two parent networks from entirely different niches or architectures could produce an offspring network.
Such a generative crossover would avoid NEAT's gene-matching problem, because it needs no alignment of nodes or connections between parents.
* **Sharing Innovations Across Lineages (not implemented yet):** This mechanism would let separate lineages exchange structure.
A useful structure that arises in one species could be transferred to very different architectures. If a portion of each generation's offspring were generated by latent-space recombination, **new architectures could combine traits of very different ancestors**, and the search could gain structural patterns that mutation or crossover between similar parents might not produce.
* **Expanded Exploration with Guided Search:** The VAE-decoded offspring are meant to **widen the exploration** of the search space while the fitness-informed latent space guides them toward promising regions.
The VAE then serves as a **surrogate model** that directs evolution: sampling in latent space is meant to yield networks that the fitness head predicts to perform well. In the TorchScript-genome search no decoded offspring was valid: a 6-generation `main.py --test` run produced none of 88, but in that search no child, NEAT-bred or decoded, could compute a gradient step (see [Update-Rule Search](#update-rule-search-added-25-december-2026)). On update-rule graphs no decoded proposal was a valid optimizer at commit `57d8c65`; at commit `98ed5a2` a median of 143.5 (attention encoder) and 116.5 (asynchronous encoder) of 320 decoded proposals were, and at most 4 of 320 had a lower objective than the best of their parents (see [Graph VAE on update-rule graphs](#graph-vae-on-update-rule-graphs)).
The latent space is meant to compress the combinatorially large search space of all networks into a more tractable form.
The intended effect is **increased diversity** of candidate solutions and the ability to discover network motifs that conventional genetic operators might miss.
* **Weisfeiler–Lehman Structural Alignment (NASGEM-inspired):** During VAE training (when `wl_kernel_loss_weight` is above 0), a Weisfeiler–Lehman colour histogram is computed for each graph in a minibatch (the relative frequencies of node colours after the last refinement round), and the mean squared difference between the Euclidean distances among these histograms and the Euclidean distances among latent codes (each scaled by its largest value in the batch) is penalized.
This WL alignment loss, set by the `[GuidedPopulation]` keys `wl_kernel_loss_weight` (0, the default in code, turns it off; `neat-config` sets 1.0) and `wl_kernel_iterations`, is meant to keep structurally similar optimizers close in latent space and to push apart graphs with distinct WL fingerprints.
It adapts NASGEM’s kernel-guided encoder training ([58](#references)), which trains the encoder so that the cosine similarity of two graph embeddings matches the WL kernel value of the two graphs (NASGEM prefers cosine similarity to Euclidean distance because it is scale-invariant and bounded, so that it can be compared with the WL kernel value); here Euclidean distances between latent codes are compared with Euclidean distances between WL histograms instead.

The evolutionary algorithm of `main.py` **combines** these VAE-decoded offspring with NEAT-style mating within species.
Each species keeps its elites unchanged and gets two kinds of new children: (1) NEAT crossover of two parents drawn, with replacement, from its fittest members, followed by mutation (a child that fails the parameter-update check is replaced by a random minimal graph), and (2) **VAE-decoded offspring**, generated for each species from the latents of its fittest members, of replayed graphs plus noise and of standard-normal samples.
The aim is a balance of **exploitation and exploration**: the population refines known good solutions while it also receives new variations; this has not been measured.

### Other explanations to incorporate (!!TODO)

Immediately after the seed generation is evaluated, the self-compressing autoencoder (SCAE) undergoes a dedicated 100-epoch warm-up.

Linear ramp up of percentage of population created via guided mechanism to provide SCAE with more training examples before relying so heavily on it (mitigation of mode collapse).

Adaptive metric scaling for the fitness predictor uses a learned log-variance per metric inside the [`FitnessPredictor`](search_space_compression.py).
Each metric’s squared canonical error is modulated by `exp(-s_i)` and regularized by `s_i`, where `s_i` is the head’s log variance parameter (initialized at 0).
This is meant to keep gradients for very different metrics (e.g., time cost against the area under the task loss) closer to the same numeric range without per-generation normalization, while each metric's `guidance_weight` still expresses an explicit preference.

*Learnable latent tether.* Guided decoding is meant to keep each latent near its starting value `z_g^0` (for encoded members, a sample of the encoder’s posterior) by penalizing the mean squared difference between `z_g` and `z_g^0`, with a softplus-parameterized weight that is optimized alongside the latents (and softly regularized toward a prior).
This is meant to let “trust region” radii expand for confident tasks and tighten whenever the decoder starts collapsing to empty graphs. At present the tether has no effect: the single Adam step (see [Graph-VAE Offspring and Planned Cross-Species Crossover](#graph-vae-offspring-and-planned-cross-species-crossover)) is taken while every latent still equals its starting value.

*Teacher-forcing reconstruction refresh.* After every generation, the self-compressing autoencoder now runs an additional joint teacher-forcing pass on the valid graph replay buffer, temporarily unfreezing every module so the decoder, encoder, and surrogate heads stay synchronized.
This stage replays ground-truth node/attribute sequences for a few extra epochs (`teacher_force_epochs`, default 5) with an amplified cross-entropy weight (`teacher_force_weight`, default 2.0) so the decoder keeps producing non-empty graphs even as the latent mask prunes dimensions.
The refresh automatically ramps up to more epochs/weight when the previous generation reported many `empty_graph` failures and also mixes in “near-miss” decoder outputs (graphs that decoded with edges but failed later slot/optimizer checks) plus an explicit penalty whenever a decode terminates before creating edges.
That combination keeps the decoder anchored to the latent manifold that actually yields usable optimizers.
*Partial latent KL.* The `[GuidedPopulation]` block inside `neat-config` accepts `kl_partial_slice_ratio` (or an explicit `kl_partial_slice_dims`) plus `kl_partial_slice_start`, letting you clamp the KL divergence term to a contiguous slice of the latent bottleneck.
Set `kl_partial_slice_dims = -1` (the default) to rely on the ratio, or pin it to any non-negative integer to override the ratio entirely—`0` disables the KL term outright.
The remaining coordinates float freely until ARD pruning catches up, which helps keep a subset of latents well-structured without forcing every dimension to collapse—useful when the decoder was drifting toward empty graphs under full-latent KL pressure.

## Update-Rule Search (added 25 December 2026)
### Why it exists
On commit `15d6546`, `python scripts/diagnose_offspring_validity.py --mutations-per-seed 20` reports that all 26 seed optimizers update parameters as loaded, that 0 of 26 still do after a crossover with themselves and no mutation and that 0 of 520 do after one `mutate()`.
The cause is in `graph_builder.rebuild_and_script`: a genome without `serialized_module` or `graph_ir` is rebuilt as `DynamicOptimizerModule`, which adds slot values along edges and ignores each node's operation, and `OptimizerGenome.mutate()` clears `serialized_module`.
So no child of the TorchScript search, bred by NEAT or decoded by the graph VAE, could compute a gradient step, and a 6-generation `main.py --test` run produced 0 valid guided offspring of 88.
Connection genes hold only (source, target), so the argument order of a TorchScript node cannot be recovered from a genome; repairing the rebuild needs a change of representation.

### What it is
`update_rule_graph.py` defines a search space in which every acyclic graph executes.
A genome is a per-parameter update rule: a node computes `activation(bias + response * aggregation(weight_i * input_i))` on tensors, aggregations are commutative (sum, product, max, min) and the outer loop (autograd, the loop over parameters, three state slots) is fixed.
This is the kind of space searched by Bello et al. (2017, "Neural Optimizer Search with Reinforcement Learning", arXiv:1709.07417) and Chen et al. (2023, "Symbolic Discovery of Optimization Algorithms", arXiv:2302.06675); it gives up the evolution of control flow that the sections above describe.
Ten seed rules (SGD, sign-SGD, momentum, Nesterov, Adagrad, RMSProp, Adam, AdamW, AdaBelief, Lion) are built in the same format.
`tests/test_update_rule_graph.py` compares seven of them (SGD, momentum, Nesterov, Adagrad, RMSProp, Adam and AdamW) with `torch.optim` after each of 12 steps; `torch.optim` has no sign-SGD, AdaBelief or Lion.
`tests/test_update_rule_seeds.py` compares all ten with a reference after each of 60 steps in double precision: `torch.optim` for those seven and the update equations, written out in the test, for sign-SGD, AdaBelief and Lion.
The AdaBelief seed follows Algorithm 2 of Zhuang et al. (2020, "AdaBelief Optimizer: Adapting Stepsizes by the Belief in Observed Gradients", arXiv:2010.07468): it adds epsilon to the second moment at every step and to the root of the bias-corrected second moment.
Its default epsilon is 1e-16, the default of the reference implementation `adabelief_pytorch` 0.2.0, because epsilon is added to a squared quantity: with beta2 = 0.999 an epsilon of 1e-8 would keep that root at or above sqrt(1e-8 / 0.001) = 3.16e-3.
At commit `57d8c65`, which produced the results below, the AdaBelief seed added epsilon (1e-8) only to the root.
The tests of that commit compared seven seeds with `torch.optim` only after the last of 12 steps and had no reference for sign-SGD, AdaBelief or Lion.

A run of `evolve_update_rules.py` draws four disjoint sets of problems from `--task-seed` (meta-training, selection, held-out and retuning problems) and tunes the learning rate of every seed rule on the meta-training problems.
It then searches in three ways, each with a budget of `--rules-per-search` rules (by default 60 genomes times 40 generations, 2400 rules): a random search over the learning rate and the other hyperparameters of every seed rule, a NEAT evolution that changes only constants (`constants_only`) and a NEAT evolution that may also change the structure (`structure_and_constants`).
The first two are controls: a gain that they also reach comes from tuning constants, not from a new structure.
Evolution ranks rules by Pareto fronts of final validation loss, a loss area (of the validation loss under `validation_area`, of the training loss otherwise) and rule complexity.
`--selection-objective` (`final_validation` by default, `training_area` or `validation_area`) sets what the learning-rate tuning, the random search, the tie-break within a Pareto front, the selection and the retuning of update scales minimize; the primary analysis tests the same score.
Every method hands up to `--selection-candidates` rules to selection, which keeps for each method the valid rule with the lowest selection value on the selection problems (the first candidate when none is valid there).
The selected rules are scored on the held-out problems at `--steps` and at `--long-horizon-steps` steps (30 and 150 by default), both in the training families and in the held-out families; on a held-out family they are also compared after their update scale is retuned on its retuning problems.
By default the training families are `teacher_student_streaming` and `least_squares` and the held-out families are `mixture_classification_streaming` and `noisy_regression_full_batch`, the benchmark of the results below; `update_rule_problems.py` describes all five families.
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
`python evolve_update_rules.py --help` prints the module docstring of `evolve_update_rules.py`, which describes every step and every key of the five files a run writes (`protocol.json`, `selection.json`, `rules.pkl`, `summary.json` and `per_problem_log_ratios.json.gz`).

### Results on the first benchmark (commit 57d8c65)
These runs used the code of commit `57d8c65` (25 December 2026): 3 random seeds, 40 generations, 60 genomes, 8 meta-training and 40 held-out `RegressionTask` problems, seeds tuned in their learning rate only and no control arms.
The current code uses other training problems and more baselines (see [What it is](#what-it-is)); its results are not in this README yet.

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
It uses the asynchronous encoder by default; `--message-passing attention` selects the encoder of the search.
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
  With either encoder a median of 3 of the 24 held-out rules have every structure decision right under teacher forcing, and 3 (attention) and 3.5 (asynchronous) are decoded with the same structure, so the gain is on rules the VAE was trained on.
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
- Limits: one rule set of 120 rules, one setting of the VAE and 8 pairs.
  The update-rule engine changed after `98ed5a2` (the reworked search merged at `2066118`).
  Between those two commits `search_space_compression.py` and `scripts/evaluate_latent_guidance.py` did not change, but the code that mutates and scores the rules and converts them for the VAE did.
  At `2066118` a mutation makes at most one change besides the changes of weights, with other probabilities (`UpdateRuleGenome.mutate`, `neat-config-update-rules`).
  A valid rule must also end no problem above its initial validation loss, and `update_rule_vae_bridge.py` writes only the live part of a rule (the nodes that can change the parameter update) into the graph of the VAE.
  A run at `2066118` with the options of these runs is therefore not a repetition of them: after scoring, its log reports 73 valid rules of 120 instead of 63.

## Experiment Tracking and CLI options
Run `main.py` directly to evolve optimizers. The script now exposes switches for MLflow tracking and general configuration, so you can keep experiments reproducible:

```
python3 main.py \
  --config-file neat-config \
  --num-generations 250 \
  --enable-mlflow \
  --mlflow-experiment learning-to-learn \
  --mlflow-run-name warmup_run \
  --mlflow-tag stage=warmup --mlflow-tag dataset=cifar10
```

Key flags:

- `--config-file`: choose an alternate NEAT config.
- `--num-generations`: change the evolutionary horizon (default 1000).
- `--enable-mlflow`: turn on MLflow streaming. Pair it with `--mlflow-tracking-uri`, `--mlflow-experiment`, `--mlflow-run-name`, `--mlflow-tag KEY=VALUE`, and `--mlflow-nested` to match your tracking server layout.

When MLflow is enabled, the run logs final winner metrics, the NEAT config artifact, `best_genome.txt`, `trainer_losses.csv`, the population snapshot when one is written and, if any genome was penalized, `invalid_offspring_summary.json`, a count of penalties by reason (a decoded child rejected at decoding is counted twice). The reporter also has code for per-generation fitness statistics, species counts, genome complexity, genetic-distance statistics and a species table, but `GuidedPopulation.run` never calls the hook (`post_evaluate`) that logs them, so these are not logged at present. It now also captures:

- OnlineTrainer epoch summaries (adjacency/attribute reconstruction, KL terms, fitness loss, and totals) so the `Epoch … Loss terms per batch` lines end up in the MLflow run as metrics + `logs/progress.log` text.
- Per-metric fitness predictor losses (`fitness_predictor_loss_for_<metric_name>` metrics, and `metric_loss_<metric_name>` columns in the `trainer_losses.csv` artifact) so you can see which task objectives dominate each epoch.
- Guided offspring production stats (`guided_children_*` metrics for requested/created totals and invalid counts per reason) logged once per generation alongside your trainer curves.
- Attribute supervision health via `trainer_attr_type_mismatch_skips`: this MLflow metric (and the column in `trainer_losses.csv`) counts nodes whose teacher-forced attr loss was skipped because their predicted node type didn’t match the teacher graph. Sustained high values mean the decoder is generating the wrong operator kinds, so attribute CE/value losses are being withheld; once the count drops to near-zero, you know attr supervision is reaching almost every node again.
- Compatibility-threshold changes. (Genetic-distance statistics and a per-generation species table under `species/generation_*.json` are written only by `post_evaluate`, which is not called at present; the species table still reaches stdout through NEAT's reporter.)

## Visualizing Final Population Snapshots
Once `main.py` finishes, it saves a serialized population snapshot under `artifacts/final_population/`.
You can turn those `.pt` files into Mermaid diagrams via `scripts/visualize_final_population.py`:

```
python3 scripts/visualize_final_population.py \
  --snapshot artifacts/final_population/population_gen00050_20260128-020455.pt \
  --top-k 12
```

Key behaviors:

- If `--snapshot` is omitted, the script grabs the newest `.pt` file under `--snapshot-dir` (default `artifacts/final_population`).
- For each selected genome it writes one or two `.mmd` files (decoded + repaired variants when available) that preview cleanly in VS Code, GitHub, or [Mermaid Live](https://mermaid.live).
- `--genome-id` (repeatable) filters by exact ids, `--include-invalid` keeps individuals flagged as invalid, and `--rankdir` flips between left-to-right and top-to-bottom layouts.
- A JSON manifest (default `summary.json`) is emitted alongside the figures so you can correlate filenames back to genome/fitness metadata.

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
