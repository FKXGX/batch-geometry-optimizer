"""Generate the manuscript for the bundled observations. Prose is a versioned interpretation."""

import csv
import sys
from pathlib import Path

import numpy as np

import design as t
from analysis import rows
from bibliography import sources
from design import blue, eq, h, line, note, orange, p, page, slate, table, teal, text


def read(n):
    with open(Path("tables") / (n + ".csv")) as f:
        return list(csv.DictReader(f))


S = {(a["cell"], a["method"]): a for a in read("summary")}
P = {(a["cell"], a["method"], a["ref"], a["metric"]): a for a in read("paired")}
C = {(a["dataset"], a["method"]): a for a in read("calibration")}
K = "main-steps"
J = "joint"
INPUT = "input"
L = "long-steps"
M = "matched-steps"
labels = dict(
    norm="Normalized",
    joint="Joint",
    input="Input",
    muon="Muon",
    adamw="AdamW",
    sgd="SGD + mom.",
    sep="Separable",
    weak="Weak",
    hidden="Hidden",
    weak_hidden="Weak hidden",
    restore="Restore",
    diagonal="Diagonal",
    permute="Shifted",
    head="Head",
    error="Error only",
    strong="Strong",
    fade="Joint first",
    rise="Joint last",
)
order = ["adamw", "sgd", "muon", "norm", INPUT, J, "sep"]
modern = order[:-1] + ["weak"]


def val(r, k, d=2):
    return f"{float(r[k]):.{d}f}"


def score(cell, k):
    return val(S[cell, k], "accuracy_pct")


def ci(a, d=2):
    return (
        f"{float(a['mean']):+.{d}f} [{float(a['lo']):+.{d}f}, {float(a['hi']):+.{d}f}]"
    )


def pair(cell, k, ref, m="pp"):
    return P[cell, k, ref, m]


def forest(data, title):
    text(48, t.y, title, 10, "b")
    t.y -= 25
    lo = min([0.0] + [float(a["lo"]) for name, a in data])
    hi = max([0.0] + [float(a["hi"]) for name, a in data])

    def X(v):
        return 180 + 201 * (float(v) - lo) / (hi - lo)

    line(X(0), t.y + 9, X(0), t.y - 21 * len(data) + 10, slate, 1)
    for name, r in data:
        co = teal if float(r["mean"]) > 0 else orange
        text(48, t.y - 3, name, 9, "b")
        line(X(r["lo"]), t.y, X(r["hi"]), t.y, co, 2)
        t.box(X(r["mean"]) - 3, t.y - 3, 6, 6, co)
        text(562, t.y - 3, ci(r), 9, "b", co, "r")
        t.y -= 21
    text(X(0), t.y, "0", 8, "s", slate, "c")
    t.y -= 19


def paper(target):
    title = "When does filtering errors help learning?"
    t.start(target, title)
    page(title, "Paired experiments on classification, calibration and training cost")
    h("Abstract")
    a = pair(K, J, INPUT)
    p(
        f"We asked whether a layer should use correlations among backpropagated errors in addition to correlations among inputs. Across 20 paired seeds on pooled Kuzushiji-MNIST, including the error term changed test accuracy by {ci(a)} percentage points at 96 updates. Its cross-entropy increased in every pair. A scalar temperature fitted on separate images removed most of the mean loss difference. This pattern repeated on MNIST, USPS and Optical Digits. On Optical Digits raw loss rose in 19 of 20 pairs."
    )
    p(
        "An exact factorization shows which output directions shrink and removes an arbitrary row cutoff. The accuracy benefit depended on the training horizon. Unfiltered normalized momentum led under the modeled arithmetic and elapsed-time budgets. At 256 updates in a small language model, the ordering of joint and input filtering reversed between two shared learning rates. No general efficiency benefit is established."
    )
    h("How the comparison changes with the budget")
    table(
        ["KMNIST accuracy %", "96 steps", "384 steps", "Work cap", "200 ms"],
        [
            [labels[k]]
            + [
                score(c, k) if (c, k) in S else "—"
                for c in [K, L, "main-compute", "main-wall"]
            ]
            for k in order
        ],
        [151, 87, 93, 95, 90],
        step=20,
    )
    note(
        "Each column uses its own validation search. The 384-step extension used new seeds, omitted SGD and separable preconditioning, and added variants reported later. A dash denotes an untested condition."
    )
    h("Research status")
    p(
        "The defensible contribution is an empirical test of when the error term changes predictions and confidence. The input-only update has close mathematical precedents. We make no priority claim for the combined rule."
    )
    note(
        "FKXGX · CC BY 4.0 · Research draft with AI assistance. Sections 14–16 add a fourth dataset, broader tuning and matched rates. Independent human review remains open."
    )

    page(
        "1    What is already known?",
        "The relevant distinction is how an optimizer constructs its preconditioner and what it does after applying it.",
    )
    h("Input preconditioning has a direct precedent")
    p(
        "Natural gradient uses a metric on predictive distributions [1]. K-FAC approximates layer curvature using a Kronecker product [2]. ProxProp [3], LocoProp [4] and neuron-space descent [5] relate layer-local objectives to preconditioning. A damped least-squares layer update can already produce the input-side inverse used here."
    )
    p(
        "The closest identity is ISAAC [6, Theorem 3]. Transpose to our weight convention and set its batch damping b times lambda-a equal to the mean squared input row norm. The bracket in its equation 21 reduces to our input inverse. The trace choice, momentum and output normalization specify our implementation. The underlying inverse is established."
    )
    h("Two-sided and sample-wise methods")
    p(
        "The finite-damping ISAAC expression separates activation and curvature factors. Here the right factor uses observed errors after conditioning on inputs. A separable control uses the unconditioned error covariance. Both differ from fitting an expectation over model-sampled targets for a Fisher approximation."
    )
    p(
        "TENGraD [7] exploits sample-space structure in Fisher blocks. Inner products of sample gradients multiply input and error inner products. Our penalty adds the two Grams, so its entries cannot be interpreted as measured gradient conflicts. PCGrad [8] acts on conflicting task gradients explicitly. Shampoo [9] accumulates tensor-axis statistics across steps."
    )
    h("Normalization is a strong control")
    p(
        "Normalized SGD with momentum [10], row-momentum normalization [11] and operator-norm analyses [12] motivate testing a gradient-only row control. AdamW [13] tracks coordinate moments. Muon [14,15] approximately orthogonalizes hidden matrices. These distinct transformations can change both speed and confidence."
    )
    note(
        "Searches covered original papers, proceedings, preprints and implementation documentation around the operators above. This targeted review cannot exclude equivalent independent work under other names. No claim of exhaustive coverage is intended."
    )

    page(
        "2    A two-sided identity",
        "For a layer with i inputs and o outputs, X has b rows of features, D has b rows of preactivation derivatives of the mean loss, and W is i by o.",
    )
    eq(
        "G = XᵀD        a = ‖X‖F² / b        c = ‖D‖F² / b\nA = XXᵀ / a        B = DDᵀ / c        P = I + A"
    )
    p(
        "Set the raw direction to zero when either factor vanishes. Otherwise fix both Grams, choose λ ≥ 0, and minimize the following quadratic over a b by o matrix U."
    )
    eq("½ ‖U − D‖F² + ½ tr(UᵀAU) + (λ/2) tr(UᵀBU)\n(P + λB) U = D        Rλ = XᵀU")
    p(
        "The system is positive definite. Differentiating with respect to U gives its unique minimizer. Define the following matrices."
    )
    eq("U₀ = P⁻¹D        Q = DᵀU₀ / c\nL = (I + XᵀX / a)⁻¹        H = (I + λQ)⁻¹")
    h("Proposition")
    eq("Rλ = R₀ H = L G H")
    p(
        "Multiply U₀H by P + λB. The result is D(I + λQ)H = D. Also XᵀP⁻¹ = LXᵀ by multiplying through on both sides. Together these give the identity. Q is a Gram matrix of errors transformed by the inverse square root of P, so Q is positive semidefinite."
    )
    h("Interpretation")
    p(
        "An eigenmode with eigenvalue q is multiplied by 1/(1 + λq). Increasing λ cannot increase the raw Frobenius norm. Each contribution to its squared norm is a nonnegative squared projection divided by (1 + λq)². Shrinking a shared mode helps only if that mode is less useful than what survives. The operator makes no observation of usefulness."
    )

    page("3    Guarantees and failure modes")
    h("Raw alignment")
    eq("‖G‖F² / [(1 + ‖A‖op)(1 + λ‖B‖op)] ≤ dot(G, Rλ) ≤ ‖G‖F²")
    p(
        "Diagonalize the symmetric matrices L and H separately. In their bases the inner product is a sum of squared entries of the transformed G, each multiplied by the corresponding pair of eigenvalues. All multipliers are at most one. The smallest eigenvalue of L is 1/(1 + ‖A‖op). Since P⁻¹ is bounded above by I, Q is bounded by DᵀD/c, whose largest eigenvalue equals that of B. This gives the other factor in the lower bound."
    )
    p(
        "For a smooth minibatch loss with gradient Lipschitz constant K, the descent lemma gives decrease for a raw negative step with nonzero G and rate below 2 dot(G,Rλ)/(K‖Rλ‖F²). This local statement does not cover subsequent batches or the deployed rule."
    )
    h("What the actual update changes")
    eq(
        "M = 0.9 Mprev + 0.1 Rλ        Z = 0.7 M + 0.3 Rλ\nVj = Zj / √(mean(Zj²) + 10⁻¹⁶)\nWnext = (1 − 0.01η)W − ηV"
    )
    p(
        "Columns index output neurons. The norm of V is bounded by √(io). Even in one dimension, take R = 1 and previous momentum −1. Then Z = −0.26, so the normalized update can oppose the raw direction. A change in the scalar magnitude of a single output can largely disappear at the first step, while a rotation across outputs survives."
    )
    h("Why duplicate rows are informative")
    p(
        "For sample gradients gi, dot(gi, gj) equals dot(xi, xj) times dot(di, dj). Duplicating every row r times while dividing mean-loss errors by r preserves G. On the repeated subspace both normalized Grams gain a factor r. Duplication therefore changes effective damping even before it changes the number of distinct examples. This complicates causal interpretation of batch size."
    )

    page(
        "4    Design and predictions",
        "The local plan precedes the short-run experiments. Follow-up decisions appear separately in PLAN.md. No external preregistration took place.",
    )
    h("Predictions")
    p(
        "H1. Redundant inputs should favor input filtering over identical normalized momentum. H2. If the error term resolves conflict, batches with more negative sample-gradient pairs should benefit more. H3. A concentrated conditioned error spectrum should predict stronger raw shrinkage. H4. If useful directions shrink, increasing λ should reduce fresh-data alignment and impair loss."
    )
    h("Data and randomization")
    p(
        "KMNIST [20] provides 32,000 training, 1,500 validation and 10,000 official test images. After a fixed permutation of training data, average nonoverlapping 2 × 2 blocks and scale by the original training pixel mean and standard deviation. Use a bias-free 196–128–64–10 ReLU network with He initialization and resampled batches of 64. Each method receives the same initial matrices and index stream for each seed."
    )
    p(
        "Tune four rates with two seeds per method and budget. Use mean final validation accuracy, then lower loss and lower rate. Evaluate on 20 different seeds. Use a cosine decay from the base rate to 10%. The primary contrast is joint minus input at 96 steps. The 384-step extension repeats tuning and uses fresh seeds on the same images."
    )
    h("Controls and statistics")
    p(
        "The normalized control substitutes G for R. Separable uses DᵀD/c in place of Q. SGD uses 0.9 momentum with coupled L2. AdamW uses (0.9, 0.999). NumPy Muon uses Nesterov momentum 0.9, five quintic iterations, aspect scaling and an AdamW head at one tenth rate. Decay is 0.01. Exact grids and failures appear in the tuning table and logs."
    )
    p(
        "For paired differences report the mean, a nominal 95% Student interval and dz, the mean divided by the sample SD. A two-sided exact sign test drops ties. Intervals describe seed variability conditional on fixed data and selected rates. Secondary contrasts have no multiplicity correction and should guide replication only."
    )

    page(
        "5    Accuracy rises faster than the controls",
        "Figure 1. Mean validation accuracy (%) through the 96-step KMNIST schedule, with independent rate selection for each method.",
    )
    runs = [
        a
        for a in rows("records", "core")
        if a["mode"] == "main" and a["budget"] == "steps" and a["split"] == "eval"
    ]

    def curve(k):
        return 100 * np.mean(
            [[v[1] for v in a["curve"]] for a in runs if a["method"] == k], axis=0
        )

    t.chart(
        [
            (labels[k], curve(k), color)
            for k, color in [
                (J, teal),
                (INPUT, blue),
                ("muon", orange),
                ("adamw", slate),
                ("norm", "#875376"),
            ]
        ],
        [75, 80, 85, 90],
        list(enumerate(["24", "48", "72", "96"])),
        "Validation accuracy by completed update",
    )
    forest(
        [(labels[k], pair(K, J, k)) for k in [INPUT, "norm", "adamw", "muon", "sep"]],
        "Figure 2. Joint minus each control, test percentage points and 95% intervals",
    )
    p(
        f"Joint led input in {a['wins']} of 20 seed pairs (dz = {val(a, 'dz')}, exact sign p = {val(a, 'sign_p', 4)}). Its mean test loss was {val(S[K, J], 'ce', 3)}, versus {val(S[K, INPUT], 'ce', 3)} for input and {val(S[K, 'muon'], 'ce', 3)} for Muon. Improving the winning class and improving the probability assigned to the true class were different outcomes."
    )
    note(
        "The validation and official test sets have different difficulties. The curves are validation trajectories. Every forest plot uses paired test differences. A line crossing zero indicates an interval compatible with either direction."
    )

    page(
        "6    Which part of the rule matters?",
        "KMNIST at the common rate of 0.005. Every row below uses the same 20 initializations, minibatches and schedule. These contrasts isolate the rule at one rate.",
    )
    ks = [
        "norm",
        INPUT,
        "weak",
        J,
        "strong",
        "error",
        "head",
        "hidden",
        "permute",
        "diagonal",
        "restore",
    ]
    table(
        ["Variant", "Accuracy %", "CE", "Change from input, pp"],
        [
            [
                labels[k],
                score(M, k),
                val(S[M, k], "ce", 3),
                ci(pair(M, k, INPUT)) if k != INPUT else "Reference",
            ]
            for k in ks
        ],
        [137, 86, 80, 213],
        step=18,
    )
    p(
        "Weak, joint and strong use λ of 0.1, 1 and 4. In head and hidden, only the named layers receive the error term, while all layers retain the input term. Error only removes A. Shifted rotates the rows used to construct B by one and leaves D on the right unchanged. This breaks correspondence but preserves the penalty spectrum."
    )
    p(
        "Diagonal keeps only the diagonal of Q. Restore rescales each joint column to the input-only column norm before updating momentum. The diagonal result sits close to input. Restoring norms keeps much of the joint accuracy gain. These controls implicate mixing among outputs, with residual changes to momentum history."
    )
    h("Timing and redundancy")
    p(
        f"Applying joint only for the first 48 steps reached {score('calibration', 'fade')}%, compared with {score('calibration', 'rise')}% for switching it on halfway through. Duplicating 32 draws to fill each batch of 64 changed the input advantage over normalized momentum to {ci(pair('duplicate-steps', INPUT, 'norm'))} pp. Both effective damping and sample diversity changed. This does not isolate a causal benefit of redundancy."
    )

    page(
        "7    Does conflict predict a useful update?",
        "At steps 1, 24, 48 and 96, branch from an input-only trajectory. Change one layer for one update, holding its incoming momentum fixed. Score 384 validation examples at each branch.",
    )
    probe = read("mechanism")

    def mean(j, k):
        return np.mean([float(r[k]) for r in probe if int(r["layer"]) == j])

    table(
        ["Layer", "Conflict", "Rank Q", "Shrinkage", "Δ cosine", "CE benefit"],
        [
            [z]
            + [
                f"{mean(j, k):.3f}"
                for k in [
                    "conflict",
                    "effective_rank",
                    "attenuation",
                    "dot_gain",
                    "benefit",
                ]
            ]
            for j, z in enumerate(["First", "Second", "Output"])
        ],
        [90, 78, 78, 92, 86, 92],
        step=20,
    )
    note(
        "Shrinkage is 1 − ‖R₁‖F / ‖R₀‖F. Δ cosine measures the change in raw alignment with a validation gradient. CE benefit is input loss minus joint loss after each actual layer update. Positive benefit favors joint. Rank uses tr(Q)² / tr(Q²)."
    )
    p(
        "Raw directions shrink most in the output layer. The mean immediate CE benefit is negative in every layer. This local result is compatible with better eventual accuracy because the probes hold all other layers fixed and start from an input trajectory."
    )
    h("Associations across seeds")

    def assoc(k):
        q = [float(r[k]) for r in probe]
        return [
            f"{np.median(q):+.2f}",
            f"{min(q):+.2f}",
            f"{max(q):+.2f}",
            str(sum(x > 0 for x in q)) + " / 12",
        ]

    table(
        ["Predictor and response", "Median r", "Min", "Max", "Positive"],
        [
            [lab] + assoc(k)
            for lab, k in [
                ("Input similarity, input gain", "sim_input_gain"),
                ("Conflict, joint benefit", "conflict_benefit"),
                ("Error similarity, joint benefit", "sim_benefit"),
                ("Condition number, joint benefit", "cond_benefit"),
                ("Effective rank, shrinkage", "rank_attenuation"),
            ]
        ],
        [209, 85, 61, 61, 100],
    )
    note(
        "Each Pearson correlation uses 20 seeds at one fixed layer and checkpoint. The 12 cells share seeds. Similarity uses absolute cosines. Conflict is the fraction of strictly negative sample-gradient inner products. Input gain compares the normalized control with input."
    )
    p(
        "Neither similarity nor conflict gives a consistent decision rule. Lower effective rank tends to accompany greater attenuation, but signs vary. We reject a simple conflict-resolution account of the accuracy gain. Evidence for concentration is descriptive."
    )

    page(
        "8    The loss gap tracks confidence",
        "Figure 3. Test cross-entropy before and after a temperature is fitted on separate images. Each row averages 20 paired seeds. Smaller is better.",
    )
    names = [
        ("kmnist", "KMNIST", "calibration"),
        ("mnist", "MNIST", "mnist"),
        ("usps", "USPS", "usps"),
    ]
    for j, (d, name, c) in enumerate(names):
        text(48, t.y - 15, name, 9, "b")
        for k, col in [(INPUT, blue), (J, teal)]:
            r = C[d, k]

            def x(z):
                return 190 + 302 * float(z)

            text(112, t.y - 4, labels[k], 8.6, "b", col)
            line(x(r["scaled_loss"]), t.y, x(r["loss"]), t.y, col, 2)
            for key, fill in [("loss", 0), ("scaled_loss", 1)]:
                t.c.setStrokeColor(t.HexColor(col))
                t.c.setFillColor(t.HexColor(col if fill else "#ffffff"))
                t.c.circle(x(r[key]), t.y, 3.3, fill=1, stroke=1)
            text(
                563,
                t.y - 4,
                val(r, "loss", 3) + " → " + val(r, "scaled_loss", 3),
                8.7,
                "b",
                col,
                "r",
            )
            t.y -= 18
        t.y -= 9
    for v in [0, 0.25, 0.5, 0.75, 1]:
        text(x(v), t.y + 5, str(v), 8, "s", slate, "c")
    t.y -= 15
    note(
        "Open dots show raw CE. Filled dots show CE after dividing logits by a positive scalar [16]. Bisection minimizes validation CE over inverse temperatures from 0.05 to 5. This operation preserves class rankings."
    )
    table(
        ["Joint minus input", "Raw CE and 95% interval", "Scaled CE and 95% interval"],
        [
            [
                name,
                ci(pair(c, J, INPUT, "loss"), 3),
                ci(pair(c, J, INPUT, "scaled_loss"), 3),
            ]
            for d, name, c in names
        ],
        [124, 192, 200],
    )
    p(
        "The KMNIST result prompted the MNIST check. USPS was added after MNIST with the prediction fixed before scoring. The gap contracted on both datasets. Each scaled interval includes zero. This supports a confidence-scale explanation without proving equality or identifying a unique training mechanism."
    )
    h("A separate prediction failed")
    p(
        f"Hidden beat Muon on MNIST by {ci(pair('mnist', 'hidden', 'muon'))} pp. We predicted that direction would transfer to USPS. The observed change was {ci(pair('usps', 'hidden', 'muon'))} pp. On USPS even calibrated joint loss remained above calibrated Muon loss."
    )
    note(
        "MNIST uses 1,500 extra training images for calibration. USPS uses 6,000 train, 1,291 calibration and 2,007 test images at 16 × 16. The transfer checks keep KMNIST rates. The KMNIST calibration split also informed tuning [20–22]."
    )

    page(
        "9    Work, time and memory",
        "The seven methods received identical numbers of rate trials within each budget. Compute and elapsed time answer different questions.",
    )
    costs = {r["method"]: r for r in rows("records", "costs") if "method" in r}
    table(
        ["Method", "MFLOP", "Work steps", "Time steps", "State KiB", "Peak KiB"],
        [
            [
                labels[k],
                f"{costs[k]['model_flops'] / 1e6:.1f}",
                val(S["main-compute", k], "steps", 0),
                val(S["main-wall", k], "steps", 1),
                f"{float(S[K, k]['state_bytes']) / 1024:.1f}",
                f"{costs[k]['traced_peak'] / 1024:.0f}",
            ]
            for k in order
        ],
        [109, 69, 88, 86, 82, 82],
    )
    note(
        "MFLOP per step counts leading dense arithmetic. State counts persistent optimizer tensors. Peak is incremental tracemalloc allocation during a separate warmed forward, backward and update. Native BLAS workspace, allocator caches and process memory can be missing."
    )
    p(
        "The cap equals the modeled work of 96 joint steps. We charge 2mkn for a matrix product and leading LU and substitution terms for solves. The model omits elementwise work, memory traffic and dispatch. It severely penalizes repeated Muon matrix products. Modeled work is neither a hardware instruction count nor a time prediction."
    )
    p(
        "For time, randomize serial trials and sum perf_counter durations from gather through update, stopping just after 200 ms. Preparation, validation and evaluation are excluded. The short window is vulnerable to scheduling and thermal noise. This host also served interactive work."
    )
    forest(
        [
            ("96 updates", pair(K, J, "norm")),
            ("Work cap", pair("main-compute", J, "norm")),
            ("200 ms", pair("main-wall", J, "norm")),
            ("384 updates", pair(L, J, "norm")),
        ],
        "Figure 4. Joint minus normalized momentum, percentage points",
    )
    p(
        "The normalized control can take more steps. Its lead on the two constrained budgets changes the practical recommendation. Compare it before paying the cost of a solve."
    )

    page("10    Duration and the cost of the solve")
    h("Four times as many updates")
    table(
        ["KMNIST", "Rate", "Test %", "CE", "Change from input, pp"],
        [
            [
                labels[k],
                S[L, k]["rate"],
                score(L, k),
                val(S[L, k], "ce", 3),
                ci(pair(L, k, INPUT)) if k != INPUT else "Reference",
            ]
            for k in [
                "adamw",
                "muon",
                "norm",
                INPUT,
                J,
                "weak",
                "hidden",
                "weak_hidden",
            ]
        ],
        [110, 60, 63, 60, 223],
    )
    p(
        "The short-run joint advantage over input reversed. Weak led by accuracy, while Muon had lower loss. Its small accuracy difference from weak depends on the statistic. The mean interval excludes zero, but the sign test does not. This extension also changes seeds and retunes rates, so it cannot identify horizon as the sole cause."
    )
    h("Replacing the old row cutoff")
    p(
        "For b rows and widths i and o, the sample implementation forms two Grams, solves against D and multiplies by Xᵀ. Work scales as O(b²(i + o) + b³ + bio). The feature route solves for R₀ using XᵀX, reconstructs U₀ = D − XR₀/a, forms Q and solves on the output side. Work is O(b(i + o)² + i³ + o³). Square storage changes from b² to i² + o², in addition to factors, outputs and workspace."
    )
    table(
        ["b × i × o", "Sample ms", "Feature ms", "Relative difference"],
        [
            [
                " × ".join(r[x] for x in ["rows", "inputs", "outputs"]),
                val(r, "sample_ms", 2),
                val(r, "feature_ms", 2),
                f"{float(r['relative']):.2e}",
            ]
            for r in read("costs")
        ],
        [130, 103, 103, 180],
    )
    note(
        "Warmed CPU float32 medians on Gaussian factors, three calls above 1,000 rows and nine otherwise. Relative Frobenius difference uses the sample result as denominator. Concurrent host activity affects these measurements. Smaller systems avoid the legacy bypass for 3,136 patches. At high condition numbers, prefer a float64 cross-check."
    )

    page(
        "11    Transfer to residual and attention models",
        "Small models inspired by residual learning [17], causal attention [18] and patch transformers [19]. None is a published reference architecture.",
    )
    h("Pilot results after 48 updates")
    cells = ["res10-48", "vit10-48", "res100-48", "vit100-48", "lm0-48"]
    table(
        ["Method", "R / 10", "V / 10", "R / 100", "V / 100", "LM CE"],
        [
            [labels[k]]
            + [score(c, k) for c in cells[:-1]]
            + [val(S[cells[-1], k], "ce", 3)]
            for k in modern
        ],
        [113, 78, 78, 84, 84, 79],
    )
    note(
        "R and V denote residual network and ViT. Numbers after the slash indicate CIFAR class count. Image scores are percent correct. LM reports mean negative log probability per character in nats. Three seeds follow one tuning seed with two rates per method."
    )
    p(
        "The residual network has a stride-four stem, two residual blocks and global pooling. The ViT uses sixteen nonoverlapping 8 × 8 patches. Both transformers use two pre-normalized blocks, four heads and feed-forward width 2d. The language model predicts the next character in 32-token blocks with a causal mask. Widths are 16 for the initial CNN and 64 for both initial transformers."
    )
    h("Protocol and implementation")
    p(
        "Use 45,000 CIFAR training images, 640 examples from the validation partition and the first 2,000 official test images [23]. The text split is chronological 80/10/10 on Tiny Shakespeare [24], with a corpus-wide character alphabet. Evaluate on 2,048 validation and 8,192 test targets. Draw batches of 16 images or eight snippets with replacement. No augmentation or dropout."
    )
    p(
        "Select rates by mean validation CE, then accuracy. Geometry and normalized momentum act on hidden linear and convolutional weights. PyTorch Muon uses momentum 0.95 and flat convolution views. Use AdamW on remaining parameters with a 0.1 rate ratio for Muon and 1 for the other hybrids. Pure AdamW and SGD update every parameter. These choices differ from the NumPy study."
    )
    note(
        "Accuracy on CIFAR-100 is close to chance. These runs test implementation and early learning. Their small validation sets and narrow grids make precise comparisons inappropriate."
    )

    page(
        "12    Larger pilots and longer schedules",
        "The wider CNN has 22,378 parameters. The language model at width 112 has 221,601. Image and text batches doubled to 32 and 16. The 256-step schedule was retuned.",
    )
    rc, lc, dc = "res10-256", "lm0-256", "lm0-1024"
    table(
        ["Method", "Image %", "Image CE", "LM CE", "LM CE, 1,024", "LM sec, 1,024"],
        [
            [
                labels[k],
                score(rc, k),
                val(S[rc, k], "ce", 3),
                val(S[lc, k], "ce", 3),
                val(S[dc, k], "ce", 3),
                val(S[dc, k], "train_s", 1),
            ]
            for k in modern
        ],
        [102, 69, 76, 64, 100, 105],
    )
    note(
        "Columns two through four use 256 updates. The final two use new seeds at 1,024 updates with frozen rates. Loop seconds exclude evaluation. Other local computation overlapped some runs, so times describe costs rather than controlled speed differences."
    )
    h("Paired differences against Muon")
    table(
        ["Candidate", "CIFAR-10 pp, 256", "LM CE, 256", "LM CE, 1,024"],
        [
            [
                labels[k],
                ci(pair(rc, k, "muon")),
                ci(pair(lc, k, "muon", "loss"), 3),
                ci(pair(dc, k, "muon", "loss"), 3),
            ]
            for k in [INPUT, J, "weak"]
        ],
        [78, 136, 151, 151],
        fs=8.1,
    )
    p(
        "On the wider residual network, weak reached the highest observed mean accuracy. In the 256-step language run, input and weak reached similar CE and both outperformed joint on the mean. Three paired seeds give only two degrees of freedom. Rates frequently won at a grid boundary. These are exploratory effect estimates."
    )
    p(
        f"At 1,024 updates, joint had the lowest mean CE. Its interval against Muon spans zero. Weak minus AdamW CE was {ci(pair(dc, 'weak', 'adamw', 'loss'), 3)}. The longer run sampled 524,288 character targets with replacement. It cannot determine whether any gain persists to convergence. Repeated use of the same evaluation segments further limits generalization."
    )
    h("What remains unresolved")
    p(
        "No CUDA device was present. A multi-epoch, augmented full-test vision comparison, a longer corpus run, GPU memory profiles, and a matched-time comparison of optimized framework kernels remain open. No model in this study supports a claim about frontier training."
    )

    page("13    Original conclusions and reproduction")
    h("Decision for further research")
    p(
        "Retain the input-only filter and unfiltered normalization as mandatory controls. The error penalty can improve short-horizon accuracy, but its raw probability estimates often suffer. Its extra cost matters when the deadline determines how many updates fit. A weaker or hidden-layer-only penalty is a hypothesis worth retesting. Neither is a general recommendation."
    )
    p(
        "A single fitted temperature shrank the difference in mean loss on the original three small datasets and the additional Optical Digits transfer in section 14. This does not imply identical distributions or establish that a scalar change caused the training dynamics."
    )
    h("Relationship to the original archive")
    p(
        "The original investigation used different models, grids, budgets and eight paired seeds per cell. Its strongest timing comparisons omitted a normalized control. Its broad CPU advantage over two baselines does not transfer automatically. The preserved study remains a separate experiment. In particular, its first convolution silently used the unfiltered gradient above 256 rows."
    )
    p(
        "Raw data and code live in v1. The audit regenerates tables in scratch storage, compares complete SQL rows and verifies digests. All 636 eligible fixed-step runs replayed within tolerance. The 24 superseded trials remain excluded. New replay checks cover 140 primary evaluations and one 48-step language seed for every method."
    )
    h("Reproduction path")
    eq(
        "python audit.py        python -m unittest -v test_geometry test_archive test_release\npython analysis.py records runs/check\npython datasets.py --fetch        python replay.py --all\npython verify_new.py        python reproduce.py runs/fresh"
    )
    note(
        "Use separate shell commands as listed in the README. Python 3.12.14, NumPy 2.3.5 and PyTorch 2.9.1+cpu on Linux, Intel Core i5-11300H. Direct records include per-seed endpoints and validation checkpoints. See the report for the trial inventory, known limitations, source provenance and the release follow-up."
    )

    def release_table(name, keys):
        with (Path("release/tables") / (name + ".csv")).open() as f:
            return {tuple(r[k] for k in keys): r for r in csv.DictReader(f)}

    digits = release_table("digits", ("dataset", "method"))
    rp = release_table("paired", ("cell", "method", "ref", "metric"))
    results = release_table("modern", ("cell", "method"))
    page(
        "14    A held-out transfer check",
        "Release follow-up    /    The preceding sections preserve the v2 measurements. This study tests a specific prediction on another dataset with the rates fixed before evaluation.",
    )
    h("Optical Recognition of Handwritten Digits")
    p(
        "Use the 64 features from UCI Optical Digits. The 30 training writers and 13 test writers are distinct. Of 3,823 training rows, use 3,200 for training and 623 for temperature fitting. Standardize with the training mean and standard deviation. Keep the 96-step NumPy schedule and evaluate 20 paired seeds on all 1,797 official test rows. Predict a positive joint-minus-input CE difference that shrinks after temperature fitting. Muon here uses the NumPy approximation."
    )
    table(
        ["Method", "Accuracy %", "Raw CE", "Scaled CE", "Temperature"],
        [
            [
                labels[k],
                val(a, "accuracy_pct"),
                val(a, "ce", 4),
                val(a, "scaled_ce", 4),
                val(a, "temperature"),
            ]
            for k in order + ["weak", "hidden"]
            for a in [digits["optical", k]]
        ],
        [116, 100, 92, 98, 110],
        step=17,
    )

    def q(metric):
        return rp["optical", J, INPUT, metric]

    p(
        f"Joint minus input was {ci(q('loss'), 4)} nats before scaling and {ci(q('scaled_loss'), 4)} after scaling. Raw CE increased in {q('loss')['wins']} of 20 pairs. The accuracy difference was {ci(q('pp'), 3)} percentage points. Muon had the highest mean accuracy and the lowest mean raw and scaled CE."
    )
    h("Removing overlap with validation")
    p(
        "The original KMNIST calibration split also informed rate selection. Refitting on a separate 1,500 examples gave a scaled CE difference of "
        + ci(rp["reserved", J, INPUT, "scaled_loss"], 5)
        + ". The paired t interval barely excludes zero. The two-sided sign test gives p = 0.115. This reuses the same test examples and fits. It is a sensitivity check."
    )
    note(
        "All intervals are nominal paired 95% t intervals. The prediction script regenerates logits and labels locally for 720 model runs across four datasets. The largest observed absolute metric deviation was below 5 × 10⁻¹⁶."
    )
    note(
        "E. Alpaydin and C. Kaynak (1998). Optical Recognition of Handwritten Digits. UCI Machine Learning Repository. doi.org/10.24432/C50P49. CC BY 4.0."
    )
    page(
        "15    Wider tuning and solver checks",
        "Release follow-up    /    The original two-rate search selected the higher rate in 28 of 35 pilot cells and 13 of 14 larger cells. We expanded each grid to five rates with two validation seeds per rate, followed by three fresh evaluation seeds.",
    )
    h("Early test performance under expanded search")
    cells = [
        "res10-48",
        "vit10-48",
        "res100-48",
        "vit100-48",
        "lm0-48",
        "res10-256",
        "lm0-256",
    ]
    table(
        ["Method", "R/10", "V/10", "R/100", "V/100", "LM", "R/10+", "LM+"],
        [
            [labels[k]]
            + [
                val(results[c, k], "ce", 3)
                if c.startswith("lm")
                else val(results[c, k], "accuracy_pct")
                for c in cells
            ]
            for k in modern
        ],
        [96, 60, 60, 60, 60, 60, 60, 60],
        fs=8.6,
    )
    note(
        "R and V give residual and ViT accuracy in percent by CIFAR class count. LM gives CE per character. The first five columns use 48 updates for both tuning and evaluation. The + columns tune for one CPU second per trial, then evaluate at 256 steps. Crossing updates count. Seeds, solver and tuning differ from sections 11 and 12."
    )
    targets = [
        sum(results[c, k]["edge"] != "interior" for c in group for k in modern)
        for group in [cells[:5], cells[5:]]
    ]
    failed = sum(int(r["tune_failures"]) for r in results.values())
    p(
        f"Endpoint choices numbered {targets[0]} of 35 and {targets[1]} of 14. All {failed} tuning failures were SGD at rate 1. Joint gained 3.73 image points over Muon at 256 steps but took 5.6 times as long. Joint minus input was +2.20 points [−1.61, +6.01], leaving its image advantage unresolved. On text the two methods used different rates."
    )
    h("Two changes to the PyTorch implementation")
    p(
        "The original filtered update could silently discard a direct weight penalty. The revised path compares each weight gradient with the gradient reconstructed from the captured factors before changing weights or momentum. Material mismatches raise an error. Small differences inside a relative tolerance can still pass."
    )
    eq("In normalized units, U = D − XR and R = XᵀU imply DᵀU = UᵀU + RᵀR.")
    p(
        "The feature solve now forms a sum of two Grams and uses double precision at 2,048 rows or more. Across six deliberately correlated cases up to 131,072 rows, worst relative error against a double-precision LU reference fell from 7.48% to below 0.000004%. Additional work and memory can be substantial."
    )
    note(
        "The planned 100-epoch SVHN study has a synthetic CPU test only. There is no full-training or CUDA result. No independent review of priority has been completed."
    )

    page(
        "16    Holding the language rate fixed",
        "Post-hoc sensitivity analysis    /    The wider language trial compared two recipes selected under a one-second CPU search. Its result cannot isolate the effect of the error term.",
    )
    h("Why the original comparison is ambiguous")
    p(
        "At 256 updates the search chose 0.004 for input and 0.016 for joint. Joint had 0.216 more nats of loss per character. By contrast, in the smaller 48-step model the two means were 2.570 for joint and 2.585 for input. Width, batch size, seeds and tuning budgets also differed."
    )
    p(
        "After reviewing those results, we ran the six missing method and rate combinations using the original 256-step code. Within seed we held the initial weights, sampled batches, model, schedule and evaluation prefix fixed. Both rates apply to the filtered weights and auxiliary AdamW group."
    )
    h("Mean cross-entropy per character")
    matched = release_table("matched", ("lr",))
    table(
        ["Shared rate", "Input", "Joint", "Joint minus input [95% interval]"],
        [
            [rate, val(r, "input_ce", 4), val(r, "joint_ce", 4), ci(r, 4)]
            for (rate,), r in matched.items()
        ],
        [100, 82, 82, 252],
    )
    h("Individual paired differences")
    table(
        ["Shared rate", "Seed 1411", "Seed 1412", "Seed 1413", "Sign p"],
        [
            [rate]
            + [val(r, "delta_" + str(seed), 4) for seed in range(1411, 1414)]
            + [val(r, "sign_p", 2)]
            for (rate,), r in matched.items()
        ],
        [100, 110, 110, 110, 86],
    )
    note(
        "Positive differences indicate higher loss with joint filtering. Intervals use the paired t statistic with two degrees of freedom. Exact two-sided sign tests exclude ties. No multiple-comparison adjustment."
    )
    h("What changes in the interpretation")
    p(
        "Input had lower loss for every seed at 0.004. Joint had lower loss for every seed at 0.016. The direction depended on the rate. Both comparisons reuse the same three seeds and the same 8,192 test targets. They cannot establish how frequently this reversal would occur elsewhere."
    )
    p(
        "A stronger test would vary only the error penalty across a prespecified rate grid and use an untouched evaluation corpus. The present results support reporting the calibration behavior and training cost together with each accuracy comparison."
    )
    note(
        "The prior records remain unchanged. The six additional runs are in release/matched.jsonl. See release/Matched-plan.md and the individual effects in release/tables/matched.csv."
    )
    for ix in (0, 12):
        page(
            "References and data sources"
            if not ix
            else "References and data sources, continued",
            "Follow a source link to inspect the publication, selected manuscript version, implementation or dataset.",
        )
        for j, (author, title, venue, url) in enumerate(sources[ix : ix + 12], ix + 1):
            text(48, t.y, f"[{j}]", 9, "b", teal)
            for ln in t.simpleSplit(author + ". " + title + ".", "s", 9.4, 482):
                text(76, t.y, ln, 9.4)
                t.y -= 13
            caption = venue + "    /    " + url.split("/")[0] + "    ↗"
            caption = caption.replace("↗", "→")
            text(76, t.y, caption, 8.5, "b", teal)
            t.c.linkURL(
                "https://" + url, (75, t.y - 3, 558, t.y + 10), relative=0, thickness=0
            )
            t.y -= 27
    t.finish()


if __name__ == "__main__":
    paper(sys.argv[1])
