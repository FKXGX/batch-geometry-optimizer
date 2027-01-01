# Release follow-up plan

Written locally before the new outcome runs. No external registration. All previous measurements stay separate. Do not select favorable results or replace historical runs.

## Wider search

Use the revised implementation and the original five modern 48-step pilots. For each of seven methods use five rates spanning both sides of the old interval and two new validation seeds 1201–1202. Use 0.00025, 0.001, 0.004, 0.016 and 0.064 for adaptive and normalized methods, ten times those rates for Muon, and 0.01, 0.03, 0.1, 0.3 and 1 for SGD. Minimize mean validation CE then maximize accuracy then prefer lower rate. Evaluate on seeds 1211–1213 using the same streams, widths, batch sizes, evaluation prefixes and horizons as the v2 design. Retain all failures, rank by fewer failures first and report endpoint selections. Report the full search, including endpoints. This controls trial count and example exposure. Training cost varies, so this cannot rank methods by equal compute. A separate GPU protocol addresses time. An optional 256-step extension uses the same grids.

## Optical Digits

Use the previously unused UCI Optical Recognition of Handwritten Digits train and official test files, with no tuning. Fit on 3,200 of the 3,823 training rows after permutation 1993 and use the remaining 623 only for temperature fitting. Standardize by global fit-only scalar mean and SD. Change the input width to 64 and use the frozen KMNIST main rates and 96-step NumPy protocol. Use 20 paired seeds 1301–1320 and all seven controls plus weak and hidden. Primary prediction is a positive joint-minus-input raw CE gap that contracts in absolute value after scaling. Evaluate both paired differences and the reduction in absolute mean gap. Accuracy is secondary. A failure to replicate will be reported. This CPU study is separate from the proposed full GPU study.

## Wider models under equal tuning time

Added after initial small-model tuning began and before wider retuning. Use both 256-step extension architectures, the same seven optimizers and five-rate grids, tuning seeds 1401–1402 with one second of CPU training per candidate and seed. Include the step crossing the budget. The cosine schedule follows elapsed training time. Use one discarded synthetic-data warm-up per method to initialize kernels, then randomize trial order. Exclude initialization, index creation and validation from the clock. Select by fewer failures then validation CE, accuracy and lower rate. Evaluate frozen choices at 256 steps on seeds 1411–1413. Identical tuning allowances do not imply equal numbers of updates. This is a separate sensitivity test of tuning resources, with no speed claim. Compare with the archived narrow search cautiously because seeds, solver, learning-rate grids and tuning horizons differ.
