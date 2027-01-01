# Batch geometry for neural network optimization

This study tests whether filtering similar examples in each minibatch improves short-run classification accuracy. The proposed update uses a batch-sized linear solve, one momentum buffer and per-neuron normalization.

[Read the paper](Batch-geometry.pdf) · [Standalone update](joint.py) · [Trial results](trials.csv) · [Paired comparisons](contrasts.csv) · [Study protocol](protocol.md)

## Main results

Mean test accuracy across two architectures on MNIST and Kuzushiji-MNIST, with eight paired seeds per protocol.

| Training budget | AdamW | Muon | Joint filter |
|---|---:|---:|---:|
| 160 steps | 84.68% | 87.36% | 87.28% |
| Equal CPU time | 86.07% | 83.26% | 87.31% |
| Half time, retuned | 82.20% | 79.26% | 84.54% |

The joint filter led both baselines under the two CPU time budgets. The input-only variant reached 84.85% under the retuned half-time budget and had lower cross-entropy. The paper also reports the separate ISOLET spoken-letter experiment. These small, single-host benchmarks do not establish a general speed advantage or algorithmic priority.

## Inspect without training

Use Python 3.12 and NumPy 2.3.5. ReportLab 4.4.9 is only needed to render the PDF. On Linux, gzip is needed to decompress the original ISOLET .Z files. All commands are relative to the extracted folder.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py
python integrity.py
python analyze.py
python analyze.py test timed follow replicate long
```

The analysis commands need no network or data downloads. They replace only the generated CSV and SQLite results. A self-contained copy of the exact experiment records is included. The raw JSONL files are authoritative. The included PDF can be rebuilt with python report.py on Linux with Noto Sans, Noto Serif and Noto Sans Math installed at the locations in layout.py. The prose describes the archived run.

## Reproduce the training

```bash
python fetch.py
python replay.py
python replay.py --all
```

The first command verifies existing data and downloads missing public files using datasets.json. Complete input size is about 66 MiB. This release does not redistribute the training and test files. The sources and SHA-256 digests are recorded. The next command reruns a single seed across all methods and cells of the three fixed-step evaluation stages. The final command is optional and retrains the full fixed-step archive except timing calibration. Both commands compare saved accuracy and cross-entropy, excluding time. A different BLAS, OS or CPU can change numerical results.

## Re-run the discoveries and timed experiments

Use a fresh destination directory. The low-level runners append to the logs, so never rerun them inside the distributed copy. The following command creates a new directory, copies code and data there and refuses to replace an existing directory. It runs development, tuning, tests and analysis. File names queue.py and statistics.py should be avoided in Python work directories because they hide standard library modules.

```bash
python rerun.py
```

Keep the machine as idle as possible for serial timing. The relative speed comparison is implementation-dependent. The training-clock path excludes preparation, initialization, batch-index generation, assessment and logging. Each update includes gathering the examples, forward propagation, backpropagation and parameter updates. Runs end after the step that crosses the time allowance. The budget is the sum of step durations measured by perf_counter, rather than total process duration. Timed reruns need not complete identical numbers of steps. Earlier runs with larger weight matrices use two independent single-threaded CPU workers. No GPU library is required.

## Experiments and file guide

- protocol.md records the primary comparison and later additions. It is local and is not an external preregistration. The original theoretical motivation is in the report. The initial hypothesis about higher accuracy over both baselines at identical step count was not confirmed on the image benchmarks.
- screen, refine and scale use Fashion-MNIST for development. The proxy uses 16,000 training and 1,500 validation images, a scalar training mean and standard deviation, and block averaging to 14 by 14. Development scripts are lab.py, develop.py and stage3.py. A few early engineering probes of throughput on Fashion were outside the logged sweeps and are excluded from the counts. Six rejected residual jobs retain the failure flag and penalty values. Trial timing is not available for those.
- transfer.py runs tune and test. The winning learning rates for the test are in frozen.json. Muon denotes the .90 momentum setting, mu95 denotes .95. The better variant advances per cell. All official image test sets are evaluated on 10,000 examples. He-normal weights, ReLU, no bias. The dense benchmark uses 141,760 weights and the CNN uses 109,440. The labels dense and conv are used in results files.
- isolet_run.py tunes on speechval and evaluates replicate on the separate ISOLET group 5. speech_rates.json freezes those rates. longer.py doubles the step count for long using new seeds. These experiments share test speakers.
- timed.py first records calibration, then runs timed. retime.py uses half these budgets for followval and follow. Fixed-time runs use K = 20000 as an upper guard only. The steps field gives the actual update count. Two tuning seeds are used even for timed conditions. The second round reuses image test examples and new random seeds. It is an exploratory stress test of the first budget.
- interrupted.jsonl contains only superseded rows from a launcher name collision. These 24 completed records were excluded. integrity.py checks that accuracies, losses and scalar checkpoint outputs match their clean replacements. No duplicate configuration from those rows enters the analyses.
- trials.csv and runs.sqlite contain the study archive. Curves hold update number, validation accuracy, validation cross-entropy and cumulative measured training-loop seconds. In the database, record is the entire JSON object. accuracy is validation accuracy. test is official test accuracy. state counts the persistent optimizer arrays in bytes. acc and test are fractions. Elapsed time is in seconds.
- summary.csv contains means and selected standard deviations. contrasts.csv reports percentage-point effects, t intervals and exact two-sided sign probabilities, with ties removed. The two primary Holm values are only for pooled joint minus AdamW and joint minus Muon at 160 image updates. Other p values are exploratory. Each pooled row averages the same seed equally over four dataset and network combinations. It does not treat the cells as 32 independent observations.
- verify.py checks directional derivatives, the raw alignment bound, a primal identity, units scaling, first-step identities and the separate update implementation. The identity test for adaptive mode allows float32 roundoff from different addition order. The guarantee in the report concerns a raw direction before applying momentum, normalization or decay.
- The standalone update needs both the layer inputs X and the preactivation derivatives D with respect to the mean loss. Compute all derivatives before updates. The algorithm is not a drop-in replacement for a gradient-only API. Use a float32 matrix of shape input by output and a zero buffer of the same shape. Pass error_weight=0 for input only, 1 for joint, or 'adaptive' for the participation-ratio experiment.

## Data attribution

- H. Xiao, K. Rasul and R. Vollgraf, [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), Zalando SE, MIT. Development used the original training files.
- Y. LeCun, C. Cortes and C. J. C. Burges, MNIST. [Keras MNIST](https://keras.io/api/datasets/mnist/) documents the packaged arrays.
- T. Clanuwat et al., [Deep Learning for Classical Japanese Literature](https://arxiv.org/abs/1812.01718). [Kuzushiji-MNIST](https://github.com/rois-codh/kmnist) was created by the Center for Open Data in the Humanities and is available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- R. Cole and M. Fanty, [ISOLET](https://doi.org/10.24432/C51G69), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original compressed files are parsed in memory.

All results are for small CPU models, single-host timing, limited tuning and fixed test samples. The study involved automated research and drafting assistance. Independently validate the results before any submission or deployment. Manuscript figures and tables are provided for review.
