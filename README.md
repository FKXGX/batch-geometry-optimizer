# Does filtering minibatch errors improve neural optimization?

**Experimental research · CPU evidence · 0.3.0-rc.2**
[Release findings](release/Results.md) · [Code license](LICENSE) · [Research terms](RIGHTS.md) · [Citation](CITATION.cff)


[Manuscript](docs/Manuscript.pdf) · [Research report](docs/Research-report.md) · [Learning guide](docs/Learning-guide.md) · [Design decisions](PLAN.md) · [PyTorch optimizer](geometry.py) · [Full tables](tables) · [Raw records](records)

A layer update combines observed activations and backpropagated errors. A small positive-definite solve changes their contribution before normalized momentum. The central question is whether adding the error term actually helps.

**The strongest finding is about confidence.** On four small classification datasets, joint filtering increased mean raw cross-entropy relative to input-only filtering. Fitting one temperature per model reduced those gaps substantially. Accuracy and training cost tell a different story. We found no consistent advantage over AdamW, Muon and unfiltered normalization across budgets.

## What changed after review

- A [new transfer test](release/tables/digits.csv) used the official UCI Optical Digits test set and 20 paired seeds. Muon led in mean accuracy at 96.41%. Joint reached 95.83% and input reached 95.82%. Joint had worse raw loss than input in 19 pairs.
- [Five-rate searches](release/tables/modern.csv) cover seven image and language settings. The two wider models used the same one-second tuning budget per trial, including the crossing update. Three evaluation seeds per setting limit inference.
- [Six additional language runs](release/tables/matched.csv) show a reversal with rate. At 0.004 input filtering had lower loss in all three pairs. At 0.016 joint had lower loss in all three. This post-hoc check reuses the same test segment.
- [Gradient checks](test_release.py) catch unsupported weight penalties and gradient edits. A more stable feature solve reduces [numerical error](release/stability.csv) for highly correlated factors. [Prediction replay](predictions.py) rebuilds logits and labels locally for 720 runs.

## Original controlled comparison

On pooled 14 × 14 KMNIST, with 20 paired seeds per budget, the answer depends on how training is limited. Percentages are mean test accuracy. This NumPy study uses a Muon approximation. The later PyTorch image and language studies use native Muon.

| Method | 96 steps | Modeled work cap | 200 ms CPU loop | 384 steps |
|---|---:|---:|---:|---:|
| Unfiltered normalized momentum | 74.74 | 79.15 | 81.99 | 83.54 |
| Input only | 76.22 | 76.89 | 76.88 | 83.92 |
| Joint | 76.74 | 76.74 | 78.65 | 83.76 |
| AdamW | 73.58 | 77.58 | 79.00 | 82.96 |
| Muon | 75.79 | 52.59 | 73.46 | 83.98 |

The 96-step joint-minus-input change was +0.52 percentage points with a paired 95% interval of +0.21 to +0.83. Joint increased cross-entropy in all 20 pairs. A validation-fitted temperature largely removed that loss gap without changing a single predicted label. The pattern repeated on MNIST and USPS. A prediction that hidden-layer filtering would outperform Muon failed on USPS.

The work cap is a leading matrix-operation estimate. It allows just 14 Muon updates. It should never be interpreted as measured processor throughput. Time comparisons are host-specific. The normalized control led under both constrained budgets. Read [all controls](tables/summary.csv), [paired effects](tables/paired.csv), [validation choices](tables/tuning.csv) and [calibration](tables/calibration.csv) before drawing conclusions.

## What remains a hypothesis

Weak error filtering may improve some short schedules. The original residual, patch transformer and causal language experiments used two rates. The new search addresses that limitation, while the horizons remain short. The [full-length SVHN experiment](docs/SVHN-plan.md) is a proposal with a synthetic smoke test. The data do not establish training-to-convergence gains, acceleration on GPUs, a reliable advantage over Muon, a conflict-based intervention rule or algorithmic novelty. See the [literature review](docs/Research-report.md#literature-and-novelty-audit).

## Inspect the archive offline

Use the repository root. Start in an environment with Python 3.12 and NumPy 2.3.5. The commands below audit the archive and rebuild the original v2 and release tables in a fresh directory. After installation, neither training nor network access is required.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.3.5
python audit.py
mkdir -p runs
python analysis.py records runs/check
python verify_release.py
python release_analysis.py release runs/release-check
```

The root audit uses a scratch copy of the complete [v1 snapshot](v1/README.md). Never run the original append-mode sweep scripts inside v1. The original paper and experiments remain frozen there, including six rejected trials and a separate log of superseded runs. The root SHA256SUMS covers the new release and v1. For a second integrity check on Linux use `sha256sum --quiet -c SHA256SUMS`.

## Test and reproduce

See [recorded package versions](environment-cpu.txt). For the reference Linux CPU build, install PyTorch from its CPU index first. On a CUDA machine install the compatible PyTorch 2.9.1 build instead. The CUDA path was not exercised in this study.

```bash
python -m pip install torch==2.9.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -v test_geometry test_archive test_release
python svhn.py runs/smoke
python datasets.py --fetch
python replay.py --all
python verify_new.py
python verify_release.py --replay
python reproduce.py runs/fresh
```

The fetch downloads approximately 400 MiB into data and validates SHA-256 digests. Run `python datasets.py` for offline verification. Original ISOLET replay requires the gzip executable. Plain `python replay.py` checks 26 historical jobs. The all option checks 636. Root replay fails if any endpoint or intermediate score differs by more than 1e-6, is nonfinite, has a different failure status or has a different step count. The check omits timestamps. See [verification transcripts](records). Different hardware and software builds may change floating-point results.

The v2 replay checks 140 primary evaluations and seven native language trials. Add `--quick` for one seed per method in each. The v2 reproduction wrapper validates the archive, runs tests, retunes, evaluates, performs diagnostics and generates its own tables. Use an unused destination. These two v2 commands explicitly use the [archived implementation](frozen_v2/README.md) for historical comparison. Only the modern suite uses PyTorch. Start with `python modern.py runs/pilot.jsonl` for just the five pilot cells. Run the longer sweeps on a quiet machine. Do not expect identical wall-limited endpoints.

### Recreate the release experiments

After fetching the data, run each command from the root. Use an empty local destination. The prediction command also reruns Optical Digits. On this host the per-example files used about 410 MB. Never commit them. Timing depends on CPU load. A changed tuning budget can change the selected rate.

```bash
python stress.py > runs/stability.csv
python predictions.py runs/reconstructed
mkdir runs/new
cp runs/reconstructed/optical/rerun.jsonl runs/new/optical.jsonl
cp runs/reconstructed/reserved.jsonl runs/new/reserved.jsonl
python wide.py runs/new/wide.jsonl
python timed_search.py runs/new/timed_search.jsonl
python matched.py runs/new/matched.jsonl
python release_analysis.py runs/new runs/new/tables
```

See the [local plan](release/PLAN.md), [interpretation](release/Results.md) and [paired results](release/tables/paired.csv). The matched table always pairs the six supplementary runs with the six **bundled** original endpoints in release/timed_search.jsonl. A new timed search can select different rates. The separate replay checks all 21 small language evaluations and four larger language runs at seed 1411, ignoring elapsed time. The [provenance file](release/provenance.json) separates retrospective rc.1 hashes from the current sources. The [test transcript](release/checks.txt) records local checks. The scripts stop on missing records or incomplete evaluation blocks. The original measurements live in records/ and tables/. The release measurements live in release/. Each set uses its own analysis script.

## Use the implementation

[geometry.py](geometry.py) exposes filtered and Geometry. Register each supported layer once, use an auxiliary optimizer for unregistered weights and biases and call zero_grad before forward. Use unscaled eager backpropagation. Read the [worked example and limitations](docs/Learning-guide.md#4-use-pytorch-without-double-updates) first. The filter has no batch-size bypass. The old implementation still contains its original bypass for reproduction.

## Rebuild the manuscript

With the checked tables in place, run `python paper.py runs/Manuscript` to write runs/Manuscript.pdf. The renderer uses ReportLab 4.4.9 and Noto Sans, Noto Serif and Noto Sans Math from /usr/share/fonts/truetype/noto. Figures and tables are computed from the bundled evidence. Narrative interpretation is written for this specific version. Review it manually if substituting new trials.

## Release and attribution

FKXGX licenses original code under [MIT](LICENSE) and original papers, guides, figures and results under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [scope, attribution and exclusions](RIGHTS.md), [data sources](v1/README.md#data-attribution) and [security guidance](SECURITY.md). Third-party works and datasets retain their own terms. AI assistance was used for research design, code, experiments, analysis and drafting. This work has not been independently peer reviewed.
