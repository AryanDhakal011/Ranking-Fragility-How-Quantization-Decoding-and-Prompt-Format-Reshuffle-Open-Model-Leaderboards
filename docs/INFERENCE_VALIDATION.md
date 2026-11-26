# Synthetic inference checks

## v1.2 final repair and study mode

The paired scoring-label permutation was ineligible for the intended null. The offsetting scenario gives equal population reversal rates and nonexchangeable scoring arms because the magnitudes of their pair gaps differ. A label permutation would erase that difference along with any scoring signal.

The final attempt used BCa intervals on the original, matched strict-minus-constrained DPRR. It resampled whole paired item vectors within each benchmark, recomputed reference decisiveness with the shared reference, pooled over the three benchmarks, and estimated acceleration using a delete-one-item jackknife stratified by benchmark. On the full 5-model design with planned item counts of 400, 300, and 300, 1,000 offsetting-null simulations used 399 resamples and seed 20261134. BCa rejected 969/1,000 at its one-sided 0.05 threshold. The same 969 passed the 3-point magnitude rule. The remaining 31 bounds were undefined. Among finite bounds, 969/969 rejected. This fails the 3–7% acceptance band even if undefined trials are counted as non-rejections. Power simulations cannot qualify a test that has already failed the null gate.

The repair time-box is closed. Use the v1.2 preregistered estimation design. None of the tested procedures qualifies for a confirmatory claim or Holm testing. Retain DPRR as a descriptive estimate, with its primary or secondary role selected from the aligned pilot. Weighted reversal, rank agreement, regret and top-choice agreement are already implemented. Explain the limited interpretation of intervals for discontinuous ranking statistics near ties.

```powershell
.venv/Scripts/python.exe scripts/simulate_bca_v12.py --scenario offsetting
```

Run from the repository root with the project environment.

```powershell
$env:PYTHONPATH = 'src'
$env:OPENBLAS_NUM_THREADS = '1'
.venv/Scripts/python.exe scripts/simulate_inference.py
.venv/Scripts/python.exe scripts/simulate_inference.py --tier1-h2 --seed 20261124
```

Each scenario used 200 independent synthetic datasets of 300 paired items with 399 item bootstrap replicates. Items share a latent difficulty draw across cells part of the time. The H2 alternatives plant an orthogonal model-by-quantization interaction while holding the neutral effects fixed. The Tier 1 H2 shape is five models, four quantization levels, four templates, and three scoring methods. These exercises precede preregistration.

## H2 variance threshold

In the Tier 1 simulation, the ordinary percentile interval for the squared-effect ratio had a lower endpoint above five percent in all 200 trials at zero true interaction and in all 200 trials at the five-percent boundary. It therefore cannot be used as the H2 interval. The raw cell-mean decomposition remains descriptive.

The corrected contrast estimates the interaction sum of squares and the remaining sum of squares using only cross-item products, then subtracts five percent of the latter from the former. This removes the diagonal contribution of item-sampling noise from squared effects. With a positive population denominator, a positive contrast is equivalent to a ranking-relevant share over five percent. In the Tier 1 exercise, the corrected basic interval lower bound exceeded zero in 0/200 trials in each null case and 200/200 in the 25-percent case. In the smaller design, corresponding counts were 0/200, 0/200, and 128/200. The test may be conservative, and additional calibration covers weaker signals and benchmark-specific dependence before the freeze. Corrected components can be negative in finite samples. Report them as calculated.

## H3 scoring contrast

The centered bootstrap p-value was below 0.05 in 13/200 and 14/200 sparse equal-scoring trials under the two seeds. The uncentered 95% interval lower endpoint exceeded zero in 1/200 and 0/200 of those trials. The large planted scoring difference was detected in both settings. Near ties and thresholded decisive-pair counts make this a nonregular problem. Treat single-rule p-values as candidates and assess the joint decision rule further before registration.

An additional 200-trial simulation per scenario used shared item difficulty, matched prompts and nested strict and lenient correctness. In the offsetting-reversal null, strict and constrained scoring had equal population reversal counts in different prompts. Strict reversals had larger accuracy gaps. The bootstrap point estimate, positive lower endpoint and nominal p-value gates all passed in 191/200 trials. The jointly applied gates passed in 0/200 ordered near-tie nulls and 200/200 large-alternative trials.

The offsetting case reproduces the mechanism with one strong G-strict reversal context and one weak L reversal context. Both invert the same six model pairs, so their population reversal counts are equal. The two scores use the identical decisive reference set in each resample, and the whole item vector is resampled jointly. At 300 items, the 11-point adjacent margins in the strong context are detected much more often than the 1-point margins in the weak context. The resulting difference in detectability drives the positive sample DPRR contrast. This rules out separate reference selection and independent resampling as explanations for this reproduction. Swapping scoring labels tests exchangeability of the paired outcomes, a stronger null than equality of reversal counts. The offsetting case does not satisfy exchangeability.

Under v1.1, calibrate type I error at each hypothesis's actual null boundary and also report behavior under interior nulls. In particular, zero model-by-condition interaction lies strictly below an RRV threshold of 5%. At zero interaction, a rate below 3% can be appropriate even for a well-calibrated test at the 5% boundary. Retain the requested zero-interaction check as a separate scenario.

The v1.1 scoring stress harness uses five models, four precisions, four templates, three scoring methods and the planned 400/300/300 core item counts. It shares item difficulty across models and contexts and nests strict and lenient correctness. With 450 matched pair-context comparisons, the near-3-point alternative uses 14 planted reversals (3.11 points) and the six-point alternative uses 27. The synthetic stress runs use seed 20261127. Pilot-fitted inference is pending the matched GPU pilot.

On the v1.1 offsetting-reversal scenario, all 1,000 trials returned finite estimates. The centered bootstrap rejected 1,000/1,000 equal-rate null trials. The simultaneous direction test rejected 0/1,000. Both fail the addendum's nominal rejection band. Keep the matched contrast and interval exploratory under the tested procedures. The power runs characterize the candidates and do not override this null failure.

At the discrete near-3-point alternative, the bootstrap's magnitude, interval and nominal p-value gates jointly passed in 286/1,000 trials, rising to 933/1,000 at six points. The simultaneous direction procedure passed in 0/1,000 at either effect. Both procedures rejected 0/1,000 in the aligned-order null.

The 1,000-trial H2 extension reproduced the raw interval failure at zero interaction and at the 5% boundary. The corrected basic interval passed neither boundary trial and passed 0/1,000 at 10% RRV. A studentized U-statistic uses the same unbiased cross-item contrast with a standard error estimated from pair products with two, three, or four distinct items. In the three-benchmark intersection null with true RRV values of 25%, 5%, and 5%, the partial conjunction rejected 18/1,000. It rejected 911/1,000 with all three benchmarks at 10% RRV. The candidate falls below the 3–7% band at the tested boundary despite higher simulated power. Keep H2 exploratory under the procedures tested so far.

The H1 v1.1 synthetic boundary has ordered reference accuracies and tied deployment accuracies, except for the matched reference setting. The conservative reversal-existence p-value rejected 11/1,000 trials at 0.05. Adding the operational DPRR magnitude and paired interval gates left 2/1,000. The nominal test fell below the required calibration band in this scenario. The final H1 decision requires the pilot-fitted decisiveness check and a valid test for the selected definition.

The H4 screen shuffles model vertices within each held-out benchmark, retaining the overlapping pair graph in each synthetic panel. The two signal scenarios share context-level and model-level latent effects. The share of point gains of at least 0.05 bounds success for a rule that also requires an interval and multiplicity correction, within each simulated scenario. It does not establish H4 type I error or qualifying power.

```powershell
.venv/Scripts/python.exe scripts/simulate_scoring_v11.py --scenario offsetting --trials 1000
.venv/Scripts/python.exe scripts/simulate_reversal_v11.py --scenario boundary
.venv/Scripts/python.exe scripts/simulate_prediction_v11.py --scenario shuffled
.venv/Scripts/python.exe scripts/simulate_inference.py --h2-only --tier1-h2 --items 300 --trials 1000 --seed 20261128
```

A candidate population test simultaneously bounds the reference and deployment directions using Bonferroni-adjusted, one-sided paired conditional sign tests. Its lower numerator counts strict reversals that are forced by the available directions and subtracts every feasible constrained reversal. For each unresolved reference direction it takes the minimum over both directions and a tie. A positive lower numerator certifies a positive population contrast because both methods share the same reference pairs and matched deployment cells. Invert that bound to obtain the candidate p-value. The sample DPRR and its paired interval still quantify how often comparisons meet the operational decisiveness rule.

Replacing the centered bootstrap p-value with the simultaneous direction test, while retaining the sample magnitude and interval gates, passed in 0/200 trials for each null and 133/200 for the large alternative. This alternative requires additional checks for the larger Tier 1 grid and benchmark sampling assumptions before any confirmatory decision.

```powershell
.venv/Scripts/python.exe scripts/simulate_inference.py --h3-paired --seed 20261125
```

## v1.3 descriptive estimand checks

The independent context-noise generator used shared item difficulty, identical latent model ability across conditions, and 1,000 trials per benchmark at the planned core counts. Strict-minus-constrained DPRR bias ranged from −0.006 to +0.003 percentage points across matched references, and tau-b bias ranged from −0.001 to +0.002. A stress scenario sharing 70% of scoring noise within each scorer shifted fixed-reference weighted reversal by +0.15 to +0.44 percentage points. The matched-reference values ranged from −0.10 to +0.27 points.

The unequal-margin scenario retained equal population reversal rates. Strict-minus-constrained operational DPRR averaged +5.69 to +5.71 percentage points across benchmarks for both reference policies. The tau-b contrast averaged −0.035 to −0.032 despite equal population tau. References matched by scoring method address scorer-specific reference sharing. These simulations show that unequal detection of narrow versus wide margins persists after matching. The preregistration uses matched-reference scoring point contrasts with a sensitivity range across reference policies. It assigns no interval to those contrasts.

The two JSONL records in results/calibration use seed 20261135. Run scripts/check_estimand_bias_v13.py with and without --offset-only to regenerate them. The cases characterize estimand behavior before the core evaluation.

## v1.4 laptop coverage stress check

The two synthetic populations for each of MMLU, ARC and HellaSwag represent clearer and near-tied margins. Each uses five model outcome vectors per context, shared item difficulty, and correlated responses across the reference and deployed context. The probabilities come from simulated finite populations. The check used 1,000 independent trials and 2,000 paired item resamples per trial at the draft item counts of 400, 300 and 300. Sampling the frequencies of intact outcome vectors retains the same item-bootstrap distribution. These results characterize the interval procedure under the simulated conditions.

| Dataset | Margins | Tau-b | Regret | Top-1 | DPRR | Weighted reversal | Any flip |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MMLU | Clearer | 99.9% | 94.9% | 99.8% | 26.7% | 97.4% | 99.9% |
| MMLU | Near ties | 97.5% | 98.1% | 100.0% | 86.5% | 93.9% | 98.3% |
| ARC | Clearer | 91.6% | 100.0% | 100.0% | 100.0% | 95.0% | 95.0% |
| ARC | Near ties | 90.6% | 100.0% | 100.0% | 24.5% | 86.2% | 96.6% |
| HellaSwag | Clearer | 100.0% | 99.6% | 99.6% | 24.1% | 99.8% | 100.0% |
| HellaSwag | Near ties | 96.8% | 98.1% | 100.0% | 24.8% | 92.5% | 96.6% |

Coverage is across all trials. The largest undefined-draw fraction was 27.7%. The DPRR intervals frequently miss the known target and tau-b, regret, and weighted reversal also fall outside the 92–98% band in some scenarios. The registered reporting rule keeps intervals with measured coverage and labels out-of-band intervals approximate. Determine the primary rank estimands from the decisive-pair audit. Keep scoring contrasts descriptive with a reference-policy sensitivity band. The pilot-fitted coverage estimate remains a separate audit deliverable.

Regenerate the records with `python scripts/check_synthetic_coverage_v14.py`. The committed report is `results/calibration/interval-coverage-synthetic-v14.jsonl`.

## Audited pilot fit at the registered counts

The feasibility simulations projected 6.622, 7.814, and 8.562 decisive reference pairs for MMLU, ARC-Challenge and HellaSwag. The prespecified four-pair rule retains DPRR as the primary rank estimand. Pilot-fitted DPRR interval coverage was 27.9%, 100%, and 100% respectively. All three are outside the prespecified 92–98% band. These intervals are approximate. Report the smoother rank and decision measures alongside DPRR, together with their measured coverage and the scope of the simulator.

The coverage record is `results/calibration/interval-coverage-v13.jsonl`. Each benchmark uses 1,000 simulated samples and 2,000 paired item resamples. The audit builds its outcome-vector population from 60 matched calibration items and six matched guarded-arm outcome vectors for the headline contrast. These are diagnostics for the interval procedure under that fit. They are not validation against unseen core outcomes.
