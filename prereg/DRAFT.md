# Draft registration

This document is a protocol draft. The signed-off version will be committed as PREREGISTRATION.md and tagged prereg-v1 after calibration and validation. No main-grid data are available.

## Question and design

The study asks how often decisive comparisons reverse under deployment, which interactions describe reordering, how scoring changes observed fragility, whether targeted probes predict reversals, and how configuration budget affects consensus agreement. Quantization, prompt and scoring levels, dataset hashes and pinned artifact checksums will be materialized in a frozen plan and manifest. Greedy decoding is primary. The reference and headline contexts are defined in configs/grid.yaml.

## Confirmatory targets

1. H1. The pooled MC or headline DPRR has a positive lower interval bound and a point estimate of at least five percentage points.
2. H2. The lower interval bound for ranking-relevant variance exceeds five percent in at least two included multiple-choice benchmarks.
3. H3. The matched strict-versus-constrained DPRR is higher by at least three percentage points, with positive interval support, and at least four included models have positive format failure trend as bits decrease.
4. H4. Held-out AUROC gain versus the strongest reference-only baseline is at least 0.05 with positive interval support. H4 is exploratory if the design stops at Tier 1.

## Inference choices to finish before freeze

- H1 is a boundary problem. A bootstrap DPRR lower bound is descriptive evidence of stability under resampling, with uneven behavior at zero. Use a separate conservative p-value for the existence of a population reversal. For each paired comparison and direction, take the maximum of two one-sided exact conditional sign-test p-values (reference superiority and deployment inferiority), then apply Bonferroni over the prespecified benchmark, pair, context and direction family. Use the resulting global p-value for Holm. Measure DPRR and its proposed five-point practical threshold separately.
- Use the synthetic validation record before selecting H2 and H3 inference. The raw percentile interval for the squared variance share failed synthetic coverage. The candidate H2 test instead subtracts item-sampling variance using cross-item products and evaluates the five-percent contrast. H3 requires further checks near ties. H2 requires a partial-conjunction test. H3b is an additional directional criterion. Matched contexts must exclude F16/T0 from both scoring arms when estimating the strict-versus-constrained contrast.
- Use shared item weights for every outcome in a benchmark. Pool DPRR by summing reversal and eligible pair-context counts. Track the number of finite bootstrap replicates. Report reference ties and deterministic tie handling for regret.
- Use only training benchmarks to choose predictor regularization. The binary reference-decisiveness baseline is constant in the target population. Use training base-rate calibration for Brier scoring. Estimate uncertainty by item resampling and cluster resampling over model pairs before claiming H4. One-class splits are inconclusive. Benchmark identity cannot support a coefficient for an unseen benchmark, so use it as the split variable.
- Run and record balanced-factorial, exact-bootstrap, paired-metric and null-simulation checks. Finalize Holm and decisions before reading any core responses.
- The split-half analysis, decoding, Q2_K, budget curve, subject/family analyses and CPU/GPU parity are exploratory. A non-significant H1 can coexist with uncertainty about practically relevant fragility.

## Exclusions and gate checks

Inspect cells above 20% empty or truncated responses. Log all exceptions and quota-driven cuts. The analysis requires the intended paired item set and consistent artifact and execution provenance. Pilot data are disjoint by dataset IDs. No registration tag exists yet.
