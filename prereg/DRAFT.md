# Draft registration

This v1.3 protocol draft precedes calibration sign-off. The signed-off version will be committed as PREREGISTRATION.md and published at prereg-v1 before the main-grid runs.

Study mode is **estimation**. No tested procedure met the null-calibration and power gate. The preregistration sets estimands, uncertainty procedures and practical thresholds. It does not designate any confirmatory hypothesis test.

## Question and design

The main campaign covers MMLU, ARC-Challenge and HellaSwag, subject to the documented budget fallback. The design uses five models, llama.cpp GGUF F16, Q8_0, Q4_K_M and Q3_K_M without an importance matrix, templates T0, T1, T4 and T5, and all three scores. It uses one CUDA slot and one fixed stop policy. Estimates are conditional on this roster, these benchmark subsets and templates, and the registered backend.

The study asks how often decisive comparisons reverse under deployment, which interactions describe reordering, how scoring changes observed fragility, whether targeted probes predict reversals, and how configuration budget affects consensus agreement. Quantization, prompt and scoring levels, dataset hashes and pinned artifact checksums will be materialized in a frozen plan and manifest. Greedy decoding is primary. The reference and headline contexts are defined in configs/grid.yaml.

## Planned estimands and practical thresholds

1. H1. The pooled MC or headline DPRR has a positive lower interval bound and a point estimate of at least five percentage points.
2. Ranking-relevant variance shares (exploratory). Quantify the contribution of model-by-condition interactions. Describe the full decomposition without a decision threshold.
3. H3a (exploratory under the tested procedures). The matched strict-versus-constrained DPRR is higher by at least three percentage points, with positive interval support. Neither candidate met the null calibration requirement.
4. H3b. At least four of five models have a positive Spearman format-failure trend as bit-width decreases.
5. H4 (exploratory pending qualifying validation). Held-out AUROC gain versus the strongest reference-only baseline is at least 0.05 with positive interval support. Confirmatory status requires calibrated power of at least 0.80.

Estimate the expected number of decisive reference pairs per benchmark with aligned pilot outcomes and prospective core sample sizes. Keep 95% interval-based DPRR primary when all included benchmarks expect at least four decisive reference pairs. Otherwise use probability-weighted reversal, Kendall's tau-b, and leaderboard-choice regret as primary, with DPRR secondary. Always report top-1 agreement. The probability-weighted rate weights every non-tied observed reference order by its posterior probability under a Jeffreys beta prior on discordant wins. A tied reference order has no weight. A deployment tie counts as no reversal. Recompute directions and weights on shared item resamples. Regret uses the first model in lexicographic order when reference scores tie. Top-1 agreement credits that choice if it shares the deployment maximum.

Report any-flip rate and the split-half reference noise floor as secondary measures. For the excess-flip diagnostic, compare reference and deployment on opposite halves, average the two half assignments, and subtract the reference-versus-reference flip rate on the same partition. Report split quantiles as resplit variability.

Use Q4_K_M/T4/G-lenient as the headline. Report Kendall, regret, top-1, and reversal estimates by context and benchmark. Compare each model’s lower-precision accuracy to F16 on the same template, scoring rule and items. Estimate strict parse failure by model, precision and template and estimate the direction of the trend across precision levels. Report CPU–GPU and one-slot repeat agreement alongside aggregate accuracy differences.

For scoring contrasts, compare each method to its own F16/T0 reference and use the same deployed quantization/template contexts. Retain the shared F16/T0/L leaderboard-practice estimate. Report contrasts as points and the range across reference policies as sensitivity. The offsetting scenario showed persistent bias after matching, so the contrast carries no interval claim.

Use 2,000 paired percentile item resamples, drawing one index vector within each benchmark for all models and contexts. Recompute decisive pairs and model selection within each replicate. Drop undefined replicates, preserve undefined point estimates, and report dropped fractions and denominators. Use the pilot-fitted coverage report to label intervals outside 92–98% coverage approximate. Treat fitted coverage as a diagnostic conditional on the simulator.

Recompute headline rank estimates at 50%, 75%, and 100% nested prefixes, at 90% and 95% decisiveness, and omitting each model in turn. From matched pilot stop pairs, compare behavior under both decoding policies. If a second GPU type is required, run the registered 200-item overlap before interpreting hardware-sensitive comparisons.

## Evidence required for labels

- The tested H1 reversal-existence, H2 variance-share and H3a scoring procedures are ineligible for confirmatory use. The final paired BCa trial rejected 969 of 1,000 equal-reversal null simulations. No candidate cleared the prespecified requirements of 3–7% null rejection at alpha 0.05 and at least 80% power. The repair is closed. Report descriptive estimates with intervals and disclose null-calibration failures. Do not apply Holm to unqualified tests.
- Use the synthetic validation record before selecting H2 and H3 inference. The raw percentile interval for the squared variance share failed synthetic coverage. The candidate H2 test instead subtracts item-sampling variance using cross-item products and evaluates the five-percent contrast. H2 requires a partial-conjunction test. Under equal population reversal counts with different accuracy gaps, the candidate H3 bootstrap gates had inflated rejection. The simultaneous direction test is a conservative candidate for population support alongside the sample DPRR contrast. H3b is an additional directional criterion. Exclude F16/T0 from both scoring arms.
- Use shared item weights for every outcome in a benchmark. Pool DPRR by summing reversal and eligible pair-context counts. Track the number of finite bootstrap replicates. Report reference ties and deterministic tie handling for regret.
- Use only training benchmarks to choose predictor regularization. The binary reference-decisiveness baseline is constant for selected pairs. Report the mean gain across the three held-out benchmarks over the strongest reference-only baseline. Refit in up to 399 shared-item resamples for a descriptive interval conditional on the model roster. One-class splits are inconclusive. Any confirmatory H4 decision would also require calibrated cluster-resampling evidence.
- Recompute per-model strict-failure Spearman trends in the shared-item resamples. Quantization levels use the same benchmark and template mix. Uniform failure rates have no defined rank trend.
- Run and record balanced-factorial, exact-bootstrap, paired-metric and null-simulation checks. Apply Holm only to tests eligible under the calibration and power gate. Freeze all decisions before reading any core responses.
- The decoding, Q2_K, budget curve, subject/family analyses and CPU/GPU parity are exploratory. A non-significant H1 can coexist with uncertainty about practically relevant fragility.

## Exclusions and gate checks

The stop decision uses both parsers jointly on exactly 1,440 matched pilot pairs. Adopt the guarded policy if at least 99.5% match and truncations decrease. Otherwise use the no-stop 64-token arm. The one-slot repeat target is 98% per scoring method, with one settings investigation if it falls below that threshold. Record the measured disagreement and proceed after that review. Use the largest F16 and smallest Q3_K_M timing cells to project GPU hours with a 25% reserve. Inspect cells above 20% empty or truncated responses. Log exceptions and quota cuts. Pilot items are disjoint from the main grid.

Core execution requires a public GitHub tag and the corresponding public Zenodo snapshot before the first core item. Each model/template/benchmark block runs its four precisions in one Kaggle session on one GPU type. Randomize the block order prospectively. Record GPU model, driver, session ID and slots on each row. Monitor only operational metrics until the complete confirmatory set passes integrity checks.

Enable GitHub integration in Zenodo before creating the GitHub release. Record the repository and planned tag in the frozen document. Verify the release-triggered archive and DOI, then append only the URLs and public timestamps to the protocol in the receipt commit.
