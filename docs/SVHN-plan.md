# Proposed full-horizon confirmation on SVHN

**Status — local protocol only.** No SVHN result, CUDA validation, external preregistration or cost authorization is implied. Freeze the reviewed code, publish the protocol in a registry if desired and record hardware and resource commitments before viewing outcomes. The CPU smoke path uses random tensors. It never downloads data.

## Primary test

The primary outcome is the mean paired difference in full-test cross-entropy, joint minus input, after 100 epochs. Predict a positive value. Report a two-sided paired 95% t interval with 19 degrees of freedom and a two-sided exact sign test, excluding ties. Treat the interval as the primary decision statistic. A lower endpoint above zero supports the direction. An interval crossing zero leaves the direction unresolved. An upper endpoint below zero contradicts it.

The secondary calibration prediction is a smaller absolute mean CE difference after fitting temperature. Report the two intervals and their means. Do not equate failure to reject zero with equivalence. Accuracy, confidence, 15-bin ECE, elapsed time to first epoch-end validation CE ≤ 0.5, training time and CUDA peak allocated bytes during training and validation are descriptive. A missing target time is right-censored at the final measured loop duration. Report success counts beside times. No efficiency conclusion from successful runs alone.

## Data and resources

Use the standard cropped SVHN split. Never use extra examples. Shuffle train with a Torch generator seeded 27409. Reserve the last 5,000 for calibration and preceding 5,000 for validation. Fit on 63,257 examples. Before creating the output directory, the runner verifies dependencies and checksums for both MAT files as opaque bytes. It decodes the 26,032 test examples only after freezing validation winners. Scale channels to [−1, 1]. No augmentation, clipping or mixed precision. The residual network has three stages of three two-convolution blocks at widths 16, 32 and 64, with projection shortcuts for transitions.

Use a dedicated CUDA host with FP64 support. Every optimizer gets five candidate rates, two tuning seeds and 300 synchronized training seconds per candidate and seed, plus the final crossing update. The 60 searches alone require about five GPU hours plus overhead. The 120 full runs add 100 epochs each and can require substantially more time. Compute availability, failure rates and host load must be reported. The per-trial training clock includes batch gather and transfer through synchronized update. It excludes data preparation, initialization, index creation and evaluation. Selection minimizes summed validation CE, then maximizes summed accuracy and prefers the smaller rate. Any failed tuning trial disqualifies that rate. Abort if all rates fail. Preserve failures and withhold inference on incomplete evaluation blocks.

Use AdamW, native Muon, normalized momentum, input, weak and joint with the parameter groups in modern.py. Candidate rates are in protocol.py. The equal-time search uses a time-based cosine schedule. Full evaluations use identical initialization and shuffled epoch streams within seed, batch 64 and a step-based cosine decay to 10% of the selected rate. Evaluate seeds 2101 through 2120. Tuning seeds are 2001 and 2002. Store the frozen rates, source hashes and raw files in a fresh directory. Reruns after a protocol change require a new version. Hardware failures must be disclosed.

## Execution

Run the synthetic smoke test with `python svhn.py runs/smoke`. The real study additionally needs a CUDA build of PyTorch 2.9.1, matching torchvision 0.24.1 and SciPy for MAT files. The explicit study command is `python svhn.py runs/svhn --full --download`. Omit the download flag when data already exist. Run `python svhn.py runs/preflight --preflight` on the intended GPU before allocating the full budget. Keep predictions private. See [data terms](../RIGHTS.md).

## Protocol revision for rc.2

The preflight uses one full synthetic batch of 64 training examples plus 128 validation examples per optimizer. The full command repeats this warm-up before tuning. Its costs are excluded from selection. It cannot guarantee that a long run will fit. Record GPU details and run a separate determinism pilot on the target hardware before freezing a real study. Time-limited choices remain sensitive to scheduling. Tuning and final evaluation use different types of budgets.

Record attempted steps, completed steps and charged training time including the failed attempt. Initialization, training, validation, calibration, test and save failures have phase labels. Gradient mismatches, numerical errors and CUDA memory failures disqualify the trial. Unexpected exceptions produce a fatal row and stop the run. A failed or missing evaluation prevents any paired inference. Existing outputs cannot be resumed. Preserve interrupted runs and disclose restarts. The summary records per-method success and censoring counts with times, peak memory and means. The paired file is produced only for a complete full study. These are engineering changes to a local proposal. No SVHN result is reported.
