# A practical guide to minibatch preconditioning

Start with the three matrices in a single dense layer. Then trace one training update and reproduce a paired comparison. All code blocks assume the repository root and the environment described in the README. The last section gives questions to expect in a research discussion.

## 1. Recover the gradient from its factors

Write the layer as $Z=XW$, with $X$ of shape $b \times i$ and $W$ of shape $i \times o$. Let $D$ be the derivative of the **mean** loss with respect to $Z$. With $X$ fixed, $dZ=X dW$, and the scalar differential is

$$
d\ell = \mathrm{tr}(D^T X dW) = \langle X^T D, dW\rangle_F .
$$

Thus $G=X^TD$. A second division by the batch size would be an error. For softmax classification, the last-layer error is the probability vector minus the one-hot label, divided by the number of predictions. Hidden layers get the ordinary chain rule. Filtering one layer must leave those backwards derivatives intact.

For a concrete example take two inputs $x_1=(1,0)$ and $x_2=(1,0)$, with scalar derivatives 1 and −0.5. The outer products sum to $(0.5,0)^T$. The cross term is negative. Reverse the sign of the second input and it becomes positive even though the errors are unchanged. In general

$$
\langle x_r d_r^T, x_s d_s^T\rangle_F=(x_r^T x_s)(d_r^T d_s).
$$

A sum of normalized input and error similarities loses this sign information. That is why a conflict hypothesis needs an experiment. A Gram matrix is a matrix of row inner products. Its diagonal contains squared row lengths.

## 2. Derive and verify the update

Divide each Gram by the mean squared length of its rows, $a=\|X\|_F^2/b$ and $c=\|D\|_F^2/b$. Both resulting Grams have trace $b$ when nonzero. This scaling makes changing measurement units less consequential. It does not fix sensitivity to batch size.

Freeze X and D while fitting a surrogate U to D. Penalize the squared norms of $X^TU$ and $D^TU$, weighted by $1/(2a)$ and $\lambda/(2c)$. The derivative of the first penalty is $XX^TU/a$. The second has the same form with D replacing X and the extra multiplier. Add the derivative of $\|U-D\|_F^2/2$. Setting the result to zero gives the manuscript equation. The identity term contributes one to every eigenvalue, so even repeated examples produce an invertible system for nonnegative weights. Zero factors give a zero raw direction by continuity in the overall gradient scale.

Set $P=I+XX^T/a$. First solve for $U_0=P^{-1}D$ and form $R_0=X^TU_0$. Multiplying $U_0(I+\lambda D^TU_0/c)^{-1}$ by the full system proves the two-sided formula. You can avoid any large sample matrix by using

$$
R_0=(I+X^TX/a)^{-1}G,\qquad U_0=D-XR_0/a.
$$

The release implementation normalizes X and D by their row RMS scales, solves with Cholesky and restores the product of those scales. In these normalized coordinates, write $R=X^T U$ and $U=D-XR$ for the input-only step. Substituting $D=U+XR$ gives

$$
Q=D^T U=U^TU+R^TR.
$$

This is a sum of two positive semidefinite Grams. Evaluating it this way avoids subtracting two nearly equal large terms. The residual U itself can still lose digits. For feature solves with at least 2,048 rows the code promotes the computation to FP64, then returns the requested working precision. That threshold changes precision only. It never turns filtering off. A high-dimensional layer with few samples usually favors the sample route. An unfolded convolution with many patches and narrow channels favors the feature route. Precision and gradient validation both have a runtime cost.

Try `python stress.py`. Each row compares a direction to a separate double-precision LU calculation. Change the noise scale in a scratch copy of `hard_cases` in [test_release.py](../test_release.py). Check whether the old relative error grows as columns become dependent. These synthetic checks bound no other shape or input distribution.

Run this example with small dimensions and inspect the outputs.

```python
import torch
from geometry import filtered

torch.manual_seed(7)
X = torch.randn(300, 8, dtype=torch.float64)
D = torch.randn(300, 3, dtype=torch.float64)
G = X.T @ D
R0 = filtered(X, D, 0)
R1 = filtered(X, D, 1)
torch.testing.assert_close(R1, filtered(X, D, 1, route="sample"))
print("raw alignment", (G * R1).sum().item())
print("retained norm", (R1.norm() / R0.norm()).item())
```

Try making the last two columns of D identical. The system stays solvable. Now duplicate all rows and halve D after duplicating. G stays constant, but the filtered result changes. The model sees the same average gradient and a different normalized Gram spectrum.

## 3. Understand what the proof buys you

Let $L=(I+X^TX/a)^{-1}$ and $H=(I+\lambda Q)^{-1}$ with $Q=D^TP^{-1}D/c$. If $L=V\mathrm{diag}(l)V^T$ and $H=Z\mathrm{diag}(h)Z^T$, then

$$
\langle G,LGH\rangle_F = \sum_{rs} l_r h_s (V^T G Z)_{rs}^2.
$$

This proves positivity for a nonzero gradient. To get the quantitative bound, bound each multiplier below using the largest eigenvalues of the two unconditioned Grams. Orthogonal coordinate changes preserve the sum of squares. A proof that simply calls a product of two different positive matrices symmetric would be invalid.

The practical rule updates momentum with 10% of the current direction and then mixes 70% of that updated momentum with 30% of the current direction. The result is 63% of the previous momentum plus 37% of the current direction. Per-output RMS normalization mostly removes positive scalar changes at the first step. A rotation among outputs, a change in relative weighting over time, or a stale momentum buffer can still matter. The bound applies before all three operations. A convergence proof for this optimizer remains open.

## 4. Use PyTorch without double updates

PyTorch stores a Linear weight as output by input. That transposes the convention in the derivation. A column in the paper becomes a row of the parameter after flattening. For convolution, unfold extracts each receptive field, the output derivative moves channels to the last axis and the same matrix identity applies. For attention, flatten tokens into observations. This ignores sequence boundaries in the local penalty. The forward model still obeys its causal mask.

```python
import torch
from torch import nn
from geometry import Geometry

torch.manual_seed(7)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = nn.Sequential(nn.Linear(12, 32), nn.ReLU(), nn.Linear(32, 4)).to(device)
geom = Geometry([model[0]], lr=0.0025, weight=0.1)
aux = torch.optim.AdamW([model[0].bias, *model[2].parameters()], lr=0.0025)
try:
    for _ in range(3):
        geom.zero_grad()
        aux.zero_grad()
        x = torch.randn(64, 12, device=device)
        y = torch.randint(4, (64,), device=device)
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        geom.step()
        aux.step()
finally:
    geom.close()
```

Use weight 0 for input, 1 for joint, 0.1 for weak and None for normalized momentum. The modern benchmarks use AdamW for heads, biases, embeddings and normalization parameters. The NumPy hidden-only ablation uses input filtering in the head. Those experiments differ.

Use positional tensor inputs, eager training, a single unscaled backward per step, and FP32 master parameters. Do not edit captured inputs in place. Hooks observe derivatives before gradient clipping or AMP unscaling. Merely changing parameter gradients later cannot correct cached factors. Gradient accumulation, sharded training, activation checkpoint recomputation, tied weights across different modules and mixed-precision training are outside the tested interface. Repeated calls to a registered layer within one backward are combined. Filtered mode rejects a second backward reaching registered weights before zero_grad. The optimizer stages candidate weights and checks their finiteness before committing any update. That extra buffer increases peak memory. Keep the same mode when restoring optimizer state. Remove hooks at the end. The GPU path is implemented but lacks hardware verification here.

### Detect a missing gradient term

Add `0.01 * model[0].weight.square().sum()` to the loss in the example. This contributes directly to the weight gradient without passing through the layer output. The hooks cannot observe that path. On zero inputs the captured matrix product can even vanish while the true gradient is nonzero.

For filtered weights the optimizer compares the flattened parameter gradient to $D^TX$ before modifying any registered weights or momentum. The Frobenius norm of the discrepancy must be at most $2\times10^{-4}$ in FP32 or $10^{-10}$ in FP64 times the larger gradient norm. Missing gradients with captured factors also fail. Small changes below the tolerance can escape detection. Reduction order can also cause false alarms. Use unmodified gradients and the optimizer's decoupled weight decay if shrinkage is desired. Decoupled decay and an L2 objective generally yield different trajectories. The unfiltered control uses the parameter gradient directly.

## 5. Reconstruct the evidence

Read PLAN.md in order. A decision after seeing a result belongs to exploration even if its next seeds are new. For a method pair, subtract within the same seed. The test examples are fixed, so the unit of replication is one training run. Do not count individual examples, layers or checkpoints as independent optimization experiments.

```python
from analysis import rows, contrasts
runs = rows("records", "core")
scores = {(r["seed"], r["method"]): r["acc"] for r in runs
          if r["mode"] == "main" and r["budget"] == "steps" and r["split"] == "eval"}
delta = [100 * (scores[s, "joint"] - scores[s, "input"]) for s in range(910, 930)]
print(contrasts(delta))
```

The mean is +0.52 percentage points. The sample SD divided by the square root of 20 is the standard error. Multiply by 2.093 for the two-sided 95% t margin with 19 degrees of freedom. Divide the mean difference by its sample SD for paired dz. The exact sign test counts nonzero signs only. It answers a different question from the t interval. Very consistent tiny changes can yield large standardized effects. Report raw units first.

The work cap ignores elementwise operations. The time cap includes training operations through the last completed update and excludes evaluation. The steps cap fixes the number of sampled examples. Changing the budget changes the comparison. A matrix solve can help per update and still lose at a deadline.

## 6. Diagnose calibration before changing an optimizer

For logits z and inverse temperature u, the multiclass negative log probability is log-sum-exp of uz minus u times the correct logit. Its derivative is the softmax-weighted mean logit minus the true logit. The second derivative is a nonnegative variance, which justifies bisection. Fit u only on calibration data. The test labels never enter this search. The inverse-temperature search is limited to 0.05–5. Inspect fitted temperatures near 0.2 or 20 for clipping. Because u is positive the predicted class is unchanged. If temperature exceeds one, the rescaled distribution is softer.

Expected calibration error here groups predictions into 15 equal-width confidence bins and averages the absolute difference between accuracy and confidence weighted by bin counts. This statistic is bin-dependent. It can miss class-specific miscalibration. A small gap after fitting one scalar is evidence about confidence scale. It cannot prove the classifiers learned identical features.

## 7. Questions to defend and experiments to extend

- **Why include a normalized baseline?** It keeps the momentum mixture and update length while removing the solve. Its time-budget win shows how much baseline choice matters.
- **Is the input rule new?** ISAAC equation 21 and layer-local ridge updates already give this operator family. The empirical comparison and conditioned output factor are the focus.
- **Where does the hypothesis fail?** Conflict frequency gave inconsistent predictions, USPS favored Muon over hidden, and the longer KMNIST comparison reversed the short-run joint advantage.
- **What would change your conclusion?** Predefine a new dataset, sufficient rate coverage, training to a common endpoint, fixed accelerator time and independent calibration. Require a reproducible advantage in a declared metric with acceptable memory and loss. Keep all seeds, including failures.
- **What should a new experiment vary first?** Hold width, batch, data, optimizer head, schedule family and seeds fixed. Change only the error weight. Repeat the experiment with the same execution path and change only the horizon. Save fresh logs and a dated plan before opening test labels.


## 8. Check the release measurements

Run the [prediction replay](../predictions.py) as documented in the README. Each NPZ contains calibration and test logits and labels. For a single file call `predictions.evaluate_file(path)`. Temperature is fitted using only the calibration pair. The scorer reconstructs log probabilities with a log-sum-exp reduction, independent of the original probability calculation. A positive temperature preserves the order of finite logits. Compare accuracy and loss before and after scaling.

The additional KMNIST calibration split uses rows 33,500 through 34,999 of the seeded permutation, starting at zero. The first 32,000 fit the network. The next 1,500 had already served in rate selection. Keeping these roles separate makes the additional check easier to interpret. It still uses the original test examples and the same trained models. See the [release results](../release/Results.md) for the uncertainty and signs of the differences.
