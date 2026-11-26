# Ranking Fragility preregistration v1.3


Study mode is **estimation**. No tested procedure met the null-calibration and power gate. The preregistration sets estimands, uncertainty procedures and practical thresholds. It does not designate any confirmatory hypothesis test.

## Question and design

The main campaign covers MMLU, ARC-Challenge and HellaSwag, subject to the documented budget fallback. The design uses five models, llama.cpp GGUF F16, Q8_0, Q4_K_M and Q3_K_M without an importance matrix, templates T0, T1, T4 and T5, and all three scores. It uses one CUDA slot and one fixed stop policy. Estimates are conditional on this roster, these benchmark subsets and templates, and the registered backend.

The study asks how often decisive comparisons reverse under deployment, which interactions describe reordering, how scoring changes observed fragility, whether targeted probes predict reversals, and how configuration budget affects consensus agreement. Quantization, prompt and scoring levels, dataset hashes and pinned artifact checksums will be materialized in a frozen plan and manifest. Greedy decoding is primary. The reference and headline contexts are defined in configs/grid.yaml.

## Estimands and reporting

- Estimate Kendall tau-b between the reference and each deployed ranking by benchmark and across benchmarks.
- Estimate leaderboard-choice regret and top-1 agreement. The headline deployment is Q4_K_M/T4/G-lenient.
- Measure decisive-pair, probability-weighted, and any-flip rates and report their denominators. Anchor the any-flip estimate with the split-half noise floor.
- Estimate paired accuracy changes from F16 to each lower precision on matched items.
- Estimate strict-parse failure by model, precision and template, and the Spearman trend as bit-width decreases. Uniform failure rates have undefined trends.
- Describe ranking-relevant and ranking-neutral variance components on the balanced design. Label this decomposition exploratory.
- Compare scoring rules using matched references, with the fixed reference-L practice analysis as sensitivity.
- Report CPU–GPU and one-slot repeat agreement, with aggregate accuracy deltas.
- If run, label the probe predictor and configuration-budget curve exploratory. The predictor's practical effect size is an AUROC gain of 0.05 against the strongest reference-only baseline.

Estimate the expected number of decisive reference pairs per benchmark with aligned pilot outcomes and prospective core sample sizes. Keep 95% interval-based DPRR primary when all included benchmarks expect at least four decisive reference pairs. Otherwise use probability-weighted reversal, Kendall's tau-b, and leaderboard-choice regret as primary, with DPRR secondary. Always report top-1 agreement. The probability-weighted rate weights every non-tied observed reference order by its posterior probability under a Jeffreys beta prior on discordant wins. A tied reference order has no weight. A deployment tie counts as no reversal. Recompute directions and weights on shared item resamples. Regret uses the first model in lexicographic order when reference scores tie. Top-1 agreement credits that choice if it shares the deployment maximum.

Report any-flip rate and the split-half reference noise floor as secondary measures. For the excess-flip diagnostic, compare reference and deployment on opposite halves, average the two half assignments, and subtract the reference-versus-reference flip rate on the same partition. Report split quantiles as resplit variability.

Use Q4_K_M/T4/G-lenient as the headline. Report Kendall, regret, top-1, and reversal estimates by context and benchmark. Compare each model’s lower-precision accuracy to F16 on the same template, scoring rule and items. Estimate strict parse failure by model, precision and template and estimate the direction of the trend across precision levels. Report CPU–GPU and one-slot repeat agreement alongside aggregate accuracy differences.

For scoring contrasts, compare each method to its own F16/T0 reference and use the same deployed quantization/template contexts. Retain the shared F16/T0/L leaderboard-practice estimate. Report contrasts as points and the range across reference policies as sensitivity. The offsetting scenario showed persistent bias after matching, so the contrast carries no interval claim.

Use 2,000 paired percentile item resamples, drawing one index vector within each benchmark for all models and contexts. Recompute decisive pairs and model selection within each replicate. Drop undefined replicates, preserve undefined point estimates, and report dropped fractions and denominators. Use the pilot-fitted coverage report to label intervals outside 92–98% coverage approximate. Treat fitted coverage as a diagnostic conditional on the simulator. Report both coverage across all trials and conditional on a defined interval. Label intervals using coverage across all trials.

Recompute headline rank estimates at 50%, 75%, and 100% nested prefixes, at 90% and 95% decisiveness, and omitting each model in turn. From matched pilot stop pairs, compare behavior under both decoding policies. If a second GPU type is required, run the registered 200-item overlap before interpreting hardware-sensitive comparisons.

## Validation and aggregation

The final paired BCa procedure rejected 969 of 1,000 equal-reversal null simulations and produced 31 undefined intervals. The offsetting scenario had equal population reversal counts at different accuracy margins, and the operational reversal statistics detected the larger margins more frequently. The hypothesis-test repair is closed. The estimation protocol uses paired percentile intervals with diagnostic coverage measured on calibrated simulated data.

Pool DPRR by summing reversals and eligible pair-context counts. For other rank summaries, report the benchmark-level estimates and their equally weighted average. Exclude F16/T0 from every scoring arm's contrast. Keep the underlying direction, estimates, and unavailability flags so ties and undefined replicates are auditable.

Constrained scoring permits only a complete answer letter per token under `letter_token_ids_v1`. The pinned tokenizer supplies candidate IDs whose decoded form is verified. The space-prefixed letter is allowed where the template permits it. The upper token limit for L is one.

Fit predictor regularization only on training benchmarks and evaluate on held-out benchmarks. A fold needs both outcome classes to estimate AUROC. If reported, give a descriptive roster-conditional uncertainty interval and mark one-class folds as undefined.

## Exclusions and gate checks

The stop decision uses both parsers jointly on exactly 1,440 matched pilot pairs. Adopt the guarded policy if at least 99.5% match and truncations decrease. Otherwise use the no-stop 64-token arm. The one-slot repeat target is 98% per scoring method, with one settings investigation if it falls below that threshold. Record the measured disagreement and proceed after that review. Use the largest F16 and smallest Q3_K_M timing cells to project GPU hours with a 25% reserve. Inspect cells above 20% empty or truncated responses. Log exceptions and quota cuts. Pilot items are disjoint from the main grid.

Core execution requires a public GitHub tag and the corresponding public Zenodo snapshot before the first core item. Each model/template/benchmark block runs its four precisions in one Kaggle session on one GPU type. Randomize the block order prospectively. Record GPU model, driver, session ID and slots on each row. Monitor only operational metrics until the complete registered core set passes integrity checks. After each session, compare independently re-run predictions on a seeded 2% sample of each cell with their source rows and record agreement against the measured one-slot repeat. Preserve whole quantization blocks and report missing blocks explicitly. If the recorded quota is exhausted, keep all output for the operational audit and analyze rank effects only on benchmark-template comparisons with a complete block for every model. A benchmark without a complete reference is unavailable for rank analysis. Report excluded contexts and label any reduced-scope analysis.

Enable GitHub integration in Zenodo before creating the GitHub release. Record the repository and planned tag in the frozen document. Verify the release-triggered archive and DOI, then append only the URLs and public timestamps to the protocol in the receipt commit.

Reserve 0.5 GPU hours per quota window and apply a 25% reserve to measured generation cost. Schedule whole blocks over this and the next quota window. Keep MMLU and ARC ahead of HellaSwag. Seed the order of model-by-benchmark groups within each pass and the order of templates within each group. Consider item-count cuts only when the measured two-window allocation cannot accommodate the complete grid.

## Locked decisions and audit record

The primary rank estimand is the decisive-pair reversal rate (DPRR). Its pilot-fitted interval coverage is 27.9% on MMLU and 100% on ARC-Challenge and HellaSwag. Label all three DPRR intervals approximate. Report tau-b, regret, weighted reversal, and their diagnostic coverage alongside it.
Expected decisive reference pairs at the registered item counts are mmlu 6.62, arc 7.81, hellaswag 8.56.
The audited 1440 stop pairs retained both parsed predictions on 1433 items. The guarded arm had 115 cap hits and the no-stop arm had 540. The selected policy is `guarded_blank_line` with a 64-token cap.
One-slot GPU repeat agreement by scoring rule is L_pred 100.0%, strict_pred 100.0%, lenient_pred 100.0%.
The conservative inference estimate including the 25% reserve is 29.26 GPU hours. Available quota after the safety margin is 23.98 hours before 2026-11-28T00:00:00+00:00. Use the next quota window for the remaining whole blocks before reducing the design.

## Frozen files

The manifest identifies every cell, model revision and GGUF SHA-256. The artifact registry provides the full checkpoint list. The frozen plan binds the manifest and the ordered core item IDs by SHA-256. Published supporting evidence includes the calibration and inference validation records.

## Public timestamp

GitHub repository: https://github.com/AryanDhakal011/Ranking-Fragility-How-Quantization-Decoding-and-Prompt-Format-Reshuffle-Open-Model-Leaderboards
Zenodo archive: GitHub-integrated archive of the prereg-v1 release. The version-specific DOI is recorded in the verified receipt.
Registration tag: `prereg-v1`. Record both verified timestamps in the public receipt.

## Verified public timestamp

- GitHub repository https://github.com/AryanDhakal011/Ranking-Fragility-How-Quantization-Decoding-and-Prompt-Format-Reshuffle-Open-Model-Leaderboards
- GitHub release https://github.com/AryanDhakal011/Ranking-Fragility-How-Quantization-Decoding-and-Prompt-Format-Reshuffle-Open-Model-Leaderboards/releases/tag/prereg-v1
- GitHub timestamp 2026-11-26T14:18:56Z
- Zenodo DOI 10.5281/zenodo.24562939
- Zenodo record https://zenodo.org/records/24562939
- Zenodo timestamp 2026-11-26T14:19:03.203258+00:00
