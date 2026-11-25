# Draft registration

This v1.2 protocol draft precedes calibration sign-off. The signed-off version will be committed as PREREGISTRATION.md and tagged prereg-v1 before the main-grid runs.

Study mode is **estimation**. No tested procedure met the null-calibration and power gate. The preregistration sets estimands, uncertainty procedures and practical thresholds. It does not designate any confirmatory hypothesis test.

## Question and design

The main campaign covers MMLU, ARC-Challenge and HellaSwag. The design uses five models from at least three families, four precisions (F16, Q8_0, Q4_K_M and Q3_K_M), four templates (T0, T1, T4 and T5), and all three multiple-choice scores. The run uses CUDA and one slot with one fixed generation stop policy. All conclusions are conditional on the final roster.

The study asks how often decisive comparisons reverse under deployment, which interactions describe reordering, how scoring changes observed fragility, whether targeted probes predict reversals, and how configuration budget affects consensus agreement. Quantization, prompt and scoring levels, dataset hashes and pinned artifact checksums will be materialized in a frozen plan and manifest. Greedy decoding is primary. The reference and headline contexts are defined in configs/grid.yaml.

## Planned estimands and practical thresholds

1. H1. The pooled MC or headline DPRR has a positive lower interval bound and a point estimate of at least five percentage points.
2. H2 (exploratory under the tested procedures). The lower interval bound for ranking-relevant variance exceeds five percent in at least two of the three multiple-choice benchmarks. The tested procedures have yet to meet the predeclared null calibration requirement.
3. H3a (exploratory under the tested procedures). The matched strict-versus-constrained DPRR is higher by at least three percentage points, with positive interval support. Neither candidate met the null calibration requirement.
4. H3b. At least four of five models have a positive Spearman format-failure trend as bit-width decreases.
5. H4 (exploratory pending qualifying validation). Held-out AUROC gain versus the strongest reference-only baseline is at least 0.05 with positive interval support. Confirmatory status requires calibrated power of at least 0.80.

Estimate the expected number of decisive reference pairs per benchmark with aligned pilot outcomes and prospective core sample sizes. Keep 95% interval-based DPRR as the primary descriptive estimand if every benchmark has at least four decisive reference pairs in expectation. If any benchmark is below four, use probability-weighted reversal, Kendall's tau-b, leaderboard-choice regret and top-1 agreement as primary estimands and DPRR as secondary. The probability-weighted rate weights every non-tied observed reference order by its posterior probability under a Jeffreys beta prior on discordant wins. A tied reference order has no weight. A deployment tie counts as no reversal. Recompute directions and weights on shared item resamples. Regret uses the first model in the frozen lexicographic order when reference scores tie. Top-1 agreement credits that choice if it shares the deployment maximum.

Report any-flip rate and the split-half reference noise floor as secondary measures. For the excess-flip diagnostic, compare reference and deployment on opposite halves, average the two half assignments, and subtract the reference-versus-reference flip rate on the same partition. Report split quantiles as resplit variability.

## Evidence required for labels

- The tested H1 reversal-existence, H2 variance-share and H3a scoring procedures are ineligible for confirmatory use. The final paired BCa trial rejected 969 of 1,000 equal-reversal null simulations. No candidate cleared the prespecified requirements of 3–7% null rejection at alpha 0.05 and at least 80% power. The repair is closed. Report descriptive estimates with intervals and disclose null-calibration failures. Do not apply Holm to unqualified tests.
- Use the synthetic validation record before selecting H2 and H3 inference. The raw percentile interval for the squared variance share failed synthetic coverage. The candidate H2 test instead subtracts item-sampling variance using cross-item products and evaluates the five-percent contrast. H2 requires a partial-conjunction test. Under equal population reversal counts with different accuracy gaps, the candidate H3 bootstrap gates had inflated rejection. The simultaneous direction test is a conservative candidate for population support alongside the sample DPRR contrast. H3b is an additional directional criterion. Exclude F16/T0 from both scoring arms.
- Use shared item weights for every outcome in a benchmark. Pool DPRR by summing reversal and eligible pair-context counts. Track the number of finite bootstrap replicates. Report reference ties and deterministic tie handling for regret.
- Use only training benchmarks to choose predictor regularization. The binary reference-decisiveness baseline is constant for selected pairs. Report the mean gain across the three held-out benchmarks over the strongest reference-only baseline. Refit in up to 399 shared-item resamples for a descriptive interval conditional on the model roster. One-class splits are inconclusive. Any confirmatory H4 decision would also require calibrated cluster-resampling evidence.
- Recompute per-model strict-failure Spearman trends in the shared-item resamples. Quantization levels use the same benchmark and template mix. Uniform failure rates have no defined rank trend.
- Run and record balanced-factorial, exact-bootstrap, paired-metric and null-simulation checks. Apply Holm only to tests eligible under the calibration and power gate. Freeze all decisions before reading any core responses.
- The decoding, Q2_K, budget curve, subject/family analyses and CPU/GPU parity are exploratory. A non-significant H1 can coexist with uncertainty about practically relevant fragility.

## Exclusions and gate checks

The stop decision uses both parsers jointly on exactly 1,440 matched pilot pairs. Adopt the guarded policy if at least 99.5% match and truncations decrease. Otherwise use the no-stop 64-token arm, which doubles the earlier 32-token cap. The one-slot repeat target is 98% per scoring method. Use the largest F16 and smallest Q3_K_M timing cells to project GPU hours, including a 25% reserve, before deciding budget cuts. Inspect cells above 20% empty or truncated responses. Log exceptions and quota cuts. The analysis requires the intended paired item set and consistent artifact and execution provenance. Pilot data are disjoint by dataset IDs. No registration tag exists yet.

Core execution requires a public GitHub tag and the corresponding public Zenodo snapshot before the first core item. Each model/template/benchmark block runs its four precisions in one Kaggle session on one GPU type. Randomize the block order prospectively. Record GPU model, driver, session ID and slots on each row. Monitor only operational metrics until the complete confirmatory set passes integrity checks.

Record the public repository, reserved archive locator and planned tag in the frozen document. Record verified publication URLs and timestamps in the accompanying receipt after each service publishes the immutable snapshot.
