# What survived the review?

The repeatable observation concerns confidence. Adding the error Gram often increased raw cross-entropy (CE), and fitting one temperature per model removed much of the difference. The evidence for a better optimizer is mixed. On the wider residual network, the joint versus input accuracy difference is unresolved. The original 256-step language comparison used different rates. Matched-rate checks below give opposite results at the two rates.

The [local plan](PLAN.md) records the sequence of decisions. No external preregistration took place. The original [measurements](../records) and [tables](../tables) remain separate. The new experiments use one CPU host. Accuracy is in percent below, CE in nats. The unit of replication is a matched training seed, conditional on fixed data and validation choices. Intervals are nominal two-sided paired 95% t intervals, with no adjustment for multiple comparisons. In [paired.csv](tables/paired.csv), wins and losses count positive and negative differences respectively. A positive CE difference is worse.

## Transfer without retuning

[Optical Digits](https://doi.org/10.24432/C50P49) was unused in the earlier experiments. We froze the seven main KMNIST rates. Weak and hidden used the input rate. All nine methods used a 64–128–64–10 network, 96 updates and 20 paired seeds. We fit on 3,200 examples, estimated temperature on 623 other examples and scored all 1,797 official test examples. No test examples informed rate selection or temperature. [UCI](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) reports 30 training writers and 13 distinct test writers. Temperature is fitted under this writer distribution shift. Here Muon is the NumPy approximation.

| Joint minus input | Mean | 95% interval | Positive pairs |
|---|---:|---:|---:|
| Raw CE | +0.09593 | +0.07758 to +0.11429 | 19/20 |
| Scaled CE | −0.00097 | −0.01026 to +0.00833 | 10/20 |
| Accuracy in percentage points | +0.006 | −0.260 to +0.271 | 8/20 |

The absolute mean CE gap shrank by 0.09497 nats. This supports the predicted direction and contraction. The scaled interval permits small differences in either direction. Raw CE had paired standardized effect 2.45 and exact two-sided sign p = 0.000040. Muon led the table at 96.41% accuracy and 0.1179 raw CE. Joint reached 95.83% and 0.2742. AdamW reached 95.21% and 0.1534. The transfer settings test frozen choices. They cannot establish each optimizer's best achievable result.

[All nine methods](tables/digits.csv) · [Raw records](optical.jsonl) · [Training code](../optical.py)

## A separate calibration split and local prediction replay

KMNIST had originally reused validation images for temperature fitting. We kept the fitted networks and test data fixed and used the next 1,500 examples after training and validation in permutation 1993. The joint-minus-input CE difference went from +0.12936 before scaling to −0.00908 after scaling, with interval −0.01808 to −0.00008. Only 14 of 20 scaled differences favored joint. The sign test gives p = 0.115. This secondary analysis cannot establish a dependable scaled advantage.

[Prediction replay](../predictions.py) reconstructs 720 runs across KMNIST, MNIST, USPS and Optical Digits. It saves per-model calibration and test logits and labels locally and reads each file back. Temperature fitting uses the original routine. A separate log-sum-exp calculation rechecks the aggregate metrics. The maximum absolute deviation was 4.45 × 10⁻¹⁶ or less. These are deterministic reconstructions on the reference host. They do not authenticate the original per-example predictions. Only aggregate rows are distributed. The replay now compares both reserved metrics against the archive as well. Fitting constrains temperature to approximately 0.2–20. No archived temperature hit a bound.

[Recalibrated runs](reserved.jsonl) · [Replay output](prediction-checks.txt)

## Broader learning-rate search

Previously, 28/35 pilot choices and 13/14 larger choices selected the higher of two candidates. In the new search every method received five rates and two validation seeds. We selected by fewest failures, then lower validation CE, higher accuracy and lower rate. A failed trial receives sentinel CE 50 and accuracy 0. We kept all five failures, each for SGD at rate 1.0. No selected evaluation failed.

- [Five pilot settings](wide.jsonl) used 350 tuning trials and 105 evaluation runs of 48 steps each, allowing for early failures. Of 35 choices, 34 were interior. SGD on the CIFAR-10 ViT selected the lowest rate, 0.01. No method selected the highest rate. CIFAR-100 accuracy remained below 4% for every method mean.
- [Two wider settings](timed_search.jsonl) used 140 tuning trials of one CPU training second plus the crossing update, followed by 42 evaluations of 256 steps. All 14 choices were interior. Successful runs used approximately equal tuning time. Early failures stopped without reallocating their time. Evaluation used equal updates. In the image search, AdamW averaged 104.3 updates per tuning trial, Muon 79.5 and joint 15.6. A short search can prefer settings that perform poorly later.

| Method | CIFAR-10 accuracy | Image CE | Image seconds | Character CE | Text seconds |
|---|---:|---:|---:|---:|---:|
| AdamW | 42.03 | 1.584 | 2.24 | 2.381 | 13.25 |
| SGD with momentum | 40.80 | 1.622 | 2.27 | 2.585 | 9.41 |
| Muon | 47.33 | 1.436 | 3.04 | 2.486 | 22.24 |
| Normalized | 43.67 | 1.541 | 3.24 | 2.398 | 14.91 |
| Input | 48.87 | 1.385 | 15.94 | 2.235 | 27.15 |
| Weak | 50.75 | 1.359 | 16.49 | 2.456 | 39.86 |
| Joint | 51.07 | 1.345 | 17.05 | 2.451 | 36.74 |

These comparisons use native PyTorch Muon on hidden weights, with auxiliary AdamW at 0.1 times its rate. Filtered and normalized methods use the same auxiliary groups with a multiplier of one. Momentum, schedule, decay and auxiliary settings were fixed. A five-rate grid cannot establish equally optimized baselines.

The 22,378-parameter residual network and 221,601-parameter transformer used the same evaluation prefixes as v2, 2,000 CIFAR-10 images and 8,192 Tiny Shakespeare targets. Each cell averages three seeds. Elapsed training time excludes evaluation. This was a shared host with other local work during some evaluations. Treat timing as descriptive.

Joint improved image accuracy over Muon by 3.73 points [2.24, 5.23] and over AdamW by 9.03 [6.74, 11.32]. Its advantage over input was 2.20 [−1.61, 6.01]. The joint run took about 5.6 times as long as Muon. In language modeling joint CE exceeded input by 0.216 [0.177, 0.255] and AdamW by 0.070 [0.034, 0.106]. Joint minus Muon was −0.035 [−0.072, 0.002]. Three pairs permit a minimum two-sided exact sign p of 0.25. A change in the ranking since v2 cannot be attributed to one cause because the solver, seeds, grid and tuning budget changed together.

[All seven settings](tables/modern.csv) · [Paired effects](tables/paired.csv) · [Table checks](../release_analysis.py)

## Matched learning rates change the language result

The 256-step comparison above selected 0.016 for joint and 0.004 for input. Its +0.216 CE difference compares the two tuned recipes. It cannot isolate the effect of the error term. In the 48-step pilot, joint had slightly lower mean CE than input, 2.570 versus 2.585. The wider study also changed width and batch size.

After review we filled the six missing optimizer and rate combinations using the original code and seeds. Each row below holds the rate fixed for both methods. A negative difference favors joint.

| Shared rate | Input CE | Joint CE | Joint minus input [95% interval] | Lower CE |
|---|---:|---:|---:|---|
| 0.004 | 2.2352 | 2.2797 | +0.0444 [+0.0030, +0.0859] | Input in 3/3 |
| 0.016 | 2.5287 | 2.4513 | −0.0774 [−0.1295, −0.0254] | Joint in 3/3 |

Both exact sign tests give p = 0.25. The direction depended on the rate in these runs. This exploratory comparison reuses the evaluation segment and the same three seeds. It gives no independent replication or evidence of a universal preference. Each paired contrast in the release tables now includes both rates and an unequal-rate indicator.

[Post-hoc plan](Matched-plan.md) · [Six new records](matched.jsonl) · [Individual differences](tables/matched.csv)

## Implementation and remaining limits

The [current optimizer](../geometry.py) checks captured factors against parameter gradients before updating any weight or velocity. It rejects material mismatches such as an unobserved direct weight penalty. Its relative tolerance can miss small changes. For large feature solves it forms a sum of positive semidefinite Grams in FP64. On [six synthetic stress cases](stability.csv), the worst relative error against a separate FP64 LU calculation fell from 0.07478 to 3.61 × 10⁻⁸. This gives no general error guarantee. The [guide](../docs/Learning-guide.md) explains the identity, overhead and constraints.

The [100-epoch SVHN protocol](../docs/SVHN-plan.md) and [runner](../svhn.py) target a dedicated accelerator with separate tuning, calibration and full-test splits. Only synthetic CPU execution was tested. No CUDA measurements, full-horizon confirmation, external registration or independent review of the mathematics and prior art are claimed. See the [literature comparison](../docs/Research-report.md#literature-and-novelty-audit) and [rights](../RIGHTS.md).


## Version boundary

The 637 search and evaluation rows are the original rc.1 observations. The five failed search rows counted attempted steps and excluded the unfinished update from elapsed time. Their exact costs are unavailable. New runs separately log attempts and completions and include time spent in a failed attempt. Replays use current code and compare fixed-step outcomes, excluding clocks. Historical hashes in [provenance.json](provenance.json) describe a retrospective snapshot. No per-job hash was recorded at launch. A changed optimizer can also affect the number of updates in a timed search. See [local checks](checks.txt).
