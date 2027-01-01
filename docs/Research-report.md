# Research report and release assessment

The sections below document the original v2 analysis. Read the [release follow-up](../release/Results.md) alongside them for the new independent digit transfer, separate calibration split, revised solver, timing experiment and expanded search. Earlier numbers and the two-rate search are preserved as measured.

## Decision

**Keep this as a research draft.** There is enough evidence to support a transparent portfolio study with explicit scope and limitations. The evidence does not justify marketing a new state-of-the-art optimizer, claiming an algorithmic first, or asserting faster training in general. No repository visibility change is part of this revision.

The useful result is a separation between accuracy, confidence and cost. Adding the error Gram improved early accuracy in one controlled setting, but also made incorrect predictions more expensive in log loss. The raw loss gap largely disappeared after fitting one positive scalar per trained model. This repeated under frozen settings on a previously unused digit dataset. In contrast, the prediction that a hidden-layer error penalty would beat Muon on that dataset failed.

## Audit and changes

The local revision moves all 51 tracked files from the reviewed snapshot into [v1](../v1), including its PDF, SHA-256 manifest, database, JSONL records, interrupted jobs and original code. They remain byte-for-byte unchanged. No historical commit identities or private repository metadata are needed to reproduce the measurements.

| Issue | Finding | Action and evidence |
|---|---|---|
| Replay | Historical replay printed error counts and relied on an assertion for failed jobs. | [Root replay](../replay.py) rejects nonfinite errors, mismatched statuses, counts, checkpoint values and deviations above the tolerance. It raises on failure even under optimized Python. |
| Database | Regenerating the SQLite artifact changed its file digest despite identical logical rows. | [Audit](../audit.py) regenerates in scratch space, compares CSV bytes and ordered database contents and rechecks the source manifest. |
| Row cap | The old first convolution had 64 × 49 rows. Its raw direction silently reverted to the ordinary gradient. | [Geometry](../geometry.py) chooses a mathematically equivalent feature or sample solve. The archival branch is retained for exact replay. |
| Baselines | The original development screen included normalized momentum as prior. The timing headline excluded it. Muon received extra momentum settings in the first image comparison. | Equal trial counts per method within each new search. Retune separately for time, work and steps. Keep the unfiltered control even when stronger. |
| Mechanism | Additive Gram similarity was conflated with sample-gradient conflict. | Factorization, per-layer probes, shifted errors, diagonal and restored-norm controls, hidden/head controls, temperature fitting and transfer checks. |
| Scope | The initial work used NumPy on one CPU. | Native PyTorch baselines and an eager optimizer, residual and attention models, additional datasets and independent replay checks. |
| Interpretation | Some descriptions of previously published methods cited only preprints. | Revised bibliography and explicit operator-level comparisons. The historical manuscript is untouched. |

The old archive includes 1,008 trial records, six rejected residual runs and 24 separately retained superseded rows. The six are inside the 1,008. The 24 are outside. Missing times on early failures cannot be recovered. Some old informal development probes had no logs, as noted in the original README. Regenerated tables match. Replay covered all 636 eligible fixed-step runs, including their failure flags and available intermediate values. The maximum endpoint and checkpoint deviation was zero. Time-limited jobs cannot be expected to replay step for step. They are audited as stored.

The old positive directional bound holds for the raw update under the stated assumptions. The revised manuscript gives an independent proof by factoring the direction into two symmetric contractions. The earlier quadratic, input-only push-through identity, eigenvalue bounds, units scaling away from denominator guards and normalized norm bound agree with the derivation. No proof covers convergence of the normalized, momentum-smoothed, decayed trajectory. An independent spectral calculation checked all 25 historical direction labels at four row counts, including the legacy bypass. See [the reference implementation](../test_archive.py). Dedicated analytic checks focus on the principal rules and controls. Exact replay alone cannot certify scientific correctness.

## What was measured

The reference host was a Linux machine with an Intel Core i5-11300H. NumPy and PyTorch used one compute thread per worker. The time-budget campaign used a single serial queue. Other jobs, including historical replay, overlapped some subsequent fixed-step trials. Those elapsed times are descriptive. A slow duration run remains in the logs. Comparing arithmetic under these protocols requires care. The system had no accessible CUDA device.

| Record | Rows | Interpretation |
|---|---:|---|
| [Core](../records/core.jsonl) | 868 | 168 tuning, 420 budget evaluations, 220 matched-rate and 60 repeated-batch evaluations |
| [Long](../records/long.jsonl) | 224 | 64 tuning and 160 evaluations at 384 steps |
| [Pilots](../records/pilot.jsonl) | 175 | Five cells, each with 14 tuning and 21 evaluation runs |
| [Extension](../records/extend.jsonl) | 70 | Two wider cells at 256 steps |
| [Duration](../records/duration.jsonl) | 21 | Frozen validation rates, 1,024 language updates, three fresh seeds |
| [Calibration](../records/calibration.jsonl) | 180 | 140 replays plus 40 first-half or last-half error schedules |
| [MNIST](../records/mnist.jsonl) and [USPS](../records/usps.jsonl) | 360 | Nine frozen methods, 20 seeds each per dataset |
| [Mechanism](../records/probes.jsonl) | 240 | 20 seeds × three layers × four checkpoints. Branches share states. |
| [Costs](../records/costs.jsonl) | 11 | Seven allocation probes and four solve timings with individual repeats |

The first five rows count 1,358 training records. Counts describe logged jobs, not independent samples. Several controls reuse identical paths. For example, the joint fixed-compute budget permits exactly 96 steps and selected the same rate as the 96-step experiment. The matched-rate experiment and calibration replays are deliberately dependent. Never pool them as extra independent seeds. No additional failed training run was detected in the new completed logs. Floating-point failures in the main runner receive accuracy zero and loss 50 with an explicit failure field. The controlled diagnostic runners stop on unexpected exceptions.

### Outcome definitions

In the new raw files, acc is a fraction. Validation winners maximize accuracy with CE as a tiebreaker in the NumPy experiments. In modern.py they minimize CE with accuracy as a tiebreaker. Rows with split equal to tune contain validation endpoints only. Evaluation rows contain held-out endpoints. Each curve entry stores completed steps, validation accuracy, validation CE and measured cumulative training seconds. The wall-budget runs have only the last checkpoint. The cost field flops is an analytic estimate for the main seven methods. Missing values are intentional outside those comparisons.

The [paired table](../tables/paired.csv) reports method minus reference. Positive percentage points are better. Negative changes in loss or ECE are better. The generic wins column counts positive differences, including for losses, so interpret it as a sign count. Intervals quantify variation across paired training seeds conditional on the chosen rate and dataset. They exclude training-set resampling, rate-selection uncertainty and systematic implementation differences. No secondary p-value is adjusted for searching many variants. Summary accuracy is in percent. Calibration table accuracy and confidence remain fractions.

### Fairness and cost accounting

Each main rate grid uses 0.001, 0.0025, 0.005 and 0.01, except SGD at 0.01, 0.03, 0.1 and 0.3 and Muon at 0.01, 0.025, 0.05 and 0.1. All four rates use two tuning seeds and each winner uses twenty separate seeds. The modern search is deliberately much smaller. AdamW, normalized and geometry methods use 0.001 and 0.004, Muon uses 0.01 and 0.04, and SGD uses 0.03 and 0.1. Hyperparameter counts are equal within a search, while the actual tuning compute and quality of the grids differ. Boundary winners, especially in the modern runs, warrant wider searches. No official test result enters a learning-rate selection routine.

The NumPy fixed-work model charges a forward product and weight product per layer, plus a backward activation product after the first layer. Input adds its Gram, LU factorization and substitutions. Joint additionally forms the error Gram. Separable adds output-space conditioning. Muon charges five iterations of the small-side Gram, its square and the final product on each hidden layer. This models leading matrix work only. Elementwise kernels, nonlinearities, memory access, thread management and architecture-specific instructions are absent. The 1.615 billion operation allowance permits only 14 Muon updates. It would be misleading to equate that ordering with actual GPU throughput.

The separate allocation measurements include temporary traced allocations during a warm step. They do not measure total process RSS, native workspace or the peak of an entire training job. PyTorch state counts optimizer tensors, including AdamW step counters. CUDA peak memory remains unmeasured. The current hooks store activations and output derivatives, and convolutions can allocate a large unfolded matrix. This can outweigh the smaller persistent optimizer state.

## Scientific interpretation

1. **The error term changes directions.** In an output eigenbasis of the conditioned error Gram, each mode is damped according to its eigenvalue. The diagonal-only variant nearly matches input, while restoring column norms leaves much of the accuracy gain. Mixing across neurons and changes to momentum history are plausible parts of the effect.
2. **Conflict is a weak predictor.** The median within-layer, within-checkpoint correlation between negative gradient-pair frequency and one-step joint benefit was about 0.075. The sign varied across cells. This rejects a simple conflict-triggered interpretation. It cannot rule out subtler subgroups. The median effective-rank versus shrinkage association was about −0.49.
3. **Confidence is a reproducible diagnostic.** Raw joint-minus-input CE was +0.1294, +0.0567 and +0.3457 on KMNIST, MNIST and USPS. After temperature fitting the differences were −0.0078, −0.0035 and −0.0042. All three scaled mean intervals span zero. A temperature fitted on independent calibration images preserves the predicted label. The KMNIST calibration images also informed rate selection. MNIST and USPS used separate calibration images with rates fixed from KMNIST.
4. **No stable winner emerged.** At 384 steps the joint-minus-input accuracy difference reversed. Weak beat Muon by 0.22 points on average, with a nominal t interval of +0.03 to +0.41. Only 13 of 20 signs were positive and CE was worse. Hidden exceeded Muon on MNIST but lost on USPS. The normalized control outperformed joint by 2.41 points under the work cap and 3.34 points under the time cap.
5. **Architecture transfer is provisional.** The 256-step CIFAR-10 weak result is encouraging at fixed updates. Raw elapsed costs and the small evaluation set preclude an efficiency claim. The 48-step CIFAR-100 results are especially weak. In language modeling, CE is per character, and the same contiguous evaluation segment is reused. See the manuscript and all three horizon rows in the summary table.

## Literature and novelty audit

The review follows mathematical operators. It examined source papers and proceedings on local objectives, natural gradients, preconditioning, gradient interactions, normalized momentum, calibration and architecture design. The [linked bibliography](../bibliography.py) and manuscript identify the sources. The following comparisons matter for novelty.

- [ISAAC](https://graphics.uni-konstanz.de/publikationen/Petersen2023Isaac/paper.pdf) equation 21 gives the input rule after matching damping, transpose and mean-loss conventions. Its two-factor direction in equation 20 and positive inner-product argument make both the two-sided structure and the broad proof technique prior art.
- [ProxProp](https://openreview.net/pdf?id=ByeqORgAW), [LocoProp](https://proceedings.mlr.press/v151/amid22a.html) and [Benzing](https://proceedings.mlr.press/v162/benzing22a.html) all connect local targets or neuron-level updates to preconditioning. A ridge inverse on features should not be presented as novel.
- [K-FAC](https://proceedings.mlr.press/v37/martens15.html) motivates the separable comparison. The present output factor depends on the input through the inverse of P. The separable control uses empirical errors and a single batch. It is not a full K-FAC implementation. [TENGraD](https://arxiv.org/abs/2106.03947) and [Shampoo](https://proceedings.mlr.press/v80/gupta18a.html) motivate different structured approximations. None of those complete optimizers was benchmarked here.
- [PCGrad](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html) explicitly checks task-gradient conflict. The additive penalty cannot directly reproduce the per-sample gradient Gram. [Normalized SGD](https://proceedings.mlr.press/v119/cutkosky20b.html), [RMNP](https://proceedings.mlr.press/v306/deng26q.html) and [row/column normalization](https://arxiv.org/abs/2603.09952) constrain any claim about momentum and rescaling. The closest defensible research question concerns the conditioned error factor and the measured calibration tradeoff.
- The bibliography updates ProxProp to ICLR 2018, ISAAC to ICLR 2023, LocoProp to AISTATS 2022, [AdamW](https://openreview.net/pdf?id=Bkg6RiCqY7) to ICLR 2019 and RMNP to ICML 2026. A preprint citation identifies the version consulted. This review cannot certify absence of related work.

## Rights, privacy and responsible release

FKXGX selected [MIT](../LICENSE) for original code and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for original papers, guides, figures and results. See [rights and attributions](../RIGHTS.md) for exclusions. Dependencies and datasets are outside these grants.

Original sources and attributions are in the [archive README](../v1/README.md). Additional sources are [CIFAR](https://www.cs.toronto.edu/~kriz/cifar.html), [LIBSVM USPS](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass.html#usps) and [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt). No raw images, text samples, serialized weights or fitted personal records are included. Hashes pin the downloaded bytes. CIFAR object decoding uses an allowlist after verification. Do not remove integrity checks to work around a source change.

Only the tracked snapshot and local revision are in scope. Review the remote commit history, author email settings, branches, issues, workflows and private metadata separately before any visibility change. A local pattern scan cannot guarantee absence of secrets. No release was made. This work used AI assistance for experimental design, implementation, analysis and drafting. The owner should independently reproduce and understand each result before claiming it in an application or manuscript.

## Next decision

The [proposed SVHN study](SVHN-plan.md) specifies the next comparison. A credible follow-up should freeze a full-horizon metric, use a dedicated accelerator, compare against stronger tuned baselines with equal search compute and measure full-test accuracy, CE, calibration, peak allocated memory and time to a fixed target. Vary width, batch and duration separately. Report unfavorable runs. Keep the current study as a limited mechanism and reproducibility result even if that follow-up is negative.

## Language duration result and engineering notes

The 1,024-step run finished with mean test CE of 1.942 for joint, 1.949 for weak, 1.966 for Muon and 2.038 for AdamW. Joint minus Muon was −0.024 nats per character with a nominal paired 95% interval of −0.083 to +0.036. Training-loop times averaged 52.6, 65.6, 50.6 and 17.4 seconds respectively. Host load varied substantially. These numbers support continued testing of the language result but cannot establish better efficiency or reliable superiority to Muon.

After measurement, the code was formatted, imports were made explicit and a nonfinite RMS denominator guard was added to the PyTorch update. The new guard raises on overflow before mutating tracked parameters. The original timing traces predate that additional check. A quick fixed-step replay of one seed across the seven primary methods and the seven language configurations matched every endpoint and checkpoint after this change. A temporary archive copy with a 0.01 injected loss error triggered a nonzero exit even under python -O. See [the negative test](../records/replay-negative-test.txt). The full pipelines were run in stages. The single-command wrapper is provided for future runs.

## A second derivation for the release

Normalize the factors so their mean squared row norms are one. Concatenate them as $Z=[X,\sqrt{\lambda}D]$. The sample system is exactly $I+ZZ^T$. The usual matrix inversion identity gives

$$
R=X^T\left[D-Z(I+Z^TZ)^{-1}Z^TD\right].
$$

This construction uses the derivative matrix in both the design and the right-hand side. It is an ordinary damped projection on an augmented feature matrix. The block form makes it especially important to avoid claiming a new inverse identity. The [release tests](../test_release.py) use this third route to compare the sample and feature solves at four penalty strengths. The test checks the algebra in high precision. The deployed code uses the smaller solves described in the [guide](Learning-guide.md).

ISAAC's input rule and the two-factor expression discussed above, and TENGraD's use of sample-space structure, remain the central comparisons. A future review should search for the augmented formulation as well as the conditioned covariance expression, including algorithms with different terminology and damping. No independent human priority or proof review has been completed.
