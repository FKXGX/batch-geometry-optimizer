# Local design record
Written before the new outcome runs. This is exploratory. The earlier test sets have already been examined. No external registration.

Primary mechanism contrast is joint minus input test accuracy (percentage points) on pooled 14 × 14 KMNIST at 96 updates, batch 64. Use seeds 910–929, LR tuning 890–891, same initialization and index stream within pair. Secondary comparisons against normalized momentum without geometry, AdamW, SGD momentum, Muon and separable empirical preconditioning. Repeat with an equal modeled linear algebra budget and a common serial elapsed allowance. Tune every budget independently with four rates. Choose highest mean validation accuracy then lowest CE then lower rate. Count numerical failures as zero accuracy and CE 50 for ranking and retain status. Use paired t intervals and paired standardized differences, exact sign test on primary. No confirmatory inference on secondary searches.

Predictions for the mechanism study (common input LR, same seeds).
1. If input redundancy hides useful directions, input should beat normalized momentum, especially for correlated inputs. Compare duplicated versus independent batches at fixed row count and measure activation similarities.
2. If the error term resolves conflict, its one-step held-out CE advantage should increase with the fraction of negative sample gradient pairs. Measure signed input and error similarity, conditioning and effective ranks on matched states. Contrast aligned and permuted error penalties.
3. If dominant error modes carry useful signal, joint will attenuate fresh-data alignment and higher weights will impair CE. Try weights 0, 0.1, 1, 4 and isolate error rotation from per-column shrinkage. Test head-only and hidden-only inclusion. Distinguish shared-rate effects from retuned endpoints.
4. Predict greater attenuation when whitened errors concentrate in fewer modes. Test at fixed layer and checkpoint. Report predictive associations as descriptive, not causal.

Scaling pilots evaluate tiny residual CNNs and patch transformers on CIFAR, and causal next-character prediction. Screen cheaply before extending. Use validation only for selection. Log settings, failures, budgets and device. Avoid conclusions about production horizons from pilots.

## Exploratory decision after the short-run ablations
At the common input rate, hidden-only and weak error penalties showed promising accuracy relative to full joint. Test their combination with unchanged input filtering in the head. Extend the schedule fourfold to 384, use new tuning and 20 evaluation seeds, and retain main baselines and both parent variants. Reuse of KMNIST precludes independent dataset confirmation. Compare accuracy and CE together.

## Exploratory calibration diagnostic after 384-step results
If the accuracy–CE disagreement at 96 updates largely reflects logit scale, the CE gap should contract after temperature fitting on the validation examples. Track 15-bin confidence error and preserve test accuracy. Switch joint to input or the reverse at step 49, retaining the shared learning rate and momentum, to test whether early and late error information act differently. No optimizer selection from this test.

## Replication decision after KMNIST calibration
Try the same 96-step experiment on the prior MNIST dataset with independent seeds 970–989. Freeze all rates from KMNIST, including 0.005 for the matched geometry variants. Use an extra 1,500 unselected MNIST training images for temperature fitting. Predict joint minus input raw CE positive and a smaller absolute difference after rescaling. This is a transfer check, with no tuning on MNIST. The dataset was used for earlier research.

## New-dataset stress test after MNIST
USPS 16 × 16, training 6,000 after permutation 1993, remaining 1,291 temperature only. Standardize by global training mean and SD. Change first width to 256, retain rest of proxy; freeze all MNIST transfer settings and evaluate seeds 990–1009 on the 2,007 official test cases. Prediction: the raw CE of joint exceeds input and their absolute gap contracts after rescaling. Secondary prediction: hidden beats Muon in accuracy. Preserve failures and do not retune on this dataset.

## Longer language check after observing all pilot and partial extension results
Evaluate all seven optimizers at 1,024 language updates on seeds 1111–1113. Width and batch match the 256-step extension. Use only its one-seed validation winners, no new search. Keep the same held-out segment to avoid changing two factors. This exploratory horizon exposes 524,288 character targets sampled with replacement; it remains a short training run. Compare CE and measured overhead.
