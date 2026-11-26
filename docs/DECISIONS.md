# Research decisions

## Final wrap-up v1.3

- Keep estimation as the locked study mode. Use the four explicitly enumerated variants, including Q3_K_M, and name all four in the manuscript instead of describing the set with a bit-width floor.
- Compare scoring arms to their own F16/T0 references on the same deployed settings. Retain the fixed L reference as a leaderboard-practice comparison. Equal population reversal counts with unequal margins still induced a roughly 5.7-point observed contrast under either reference, so report scoring contrasts as points with a reference-policy sensitivity range.
- Four templates are already required. If the measured budget needs cuts, reduce HellaSwag first, preserve the four-template floor, then reduce MMLU and ARC-Challenge counts. Use complete Tier 1 as the last allowed fallback.
- Publish the immutable freeze via a GitHub Release after the author enables the repository in Zenodo. Verify the archived tagged contents and append the verified URLs and timestamps in a second commit.

## Finish-line handoff v1.2

- Fix CUDA and one slot across the main grid. Use the 1,440 matched stop pairs to select the 64-token guarded or no-stop policy. Preserve T4 as the calibrated GPU and run each model/template/benchmark block in one session across all four precisions.
- Keep DPRR primary as a descriptive estimate only if every benchmark expects at least four decisive reference pairs. Otherwise make the posterior-weighted reversal rate, Kendall agreement, regret and top-choice agreement primary, with DPRR secondary. Keep matched split-half excess flips in either case.
- Freeze as an estimation study after Gate 1. Paired scoring-label permutations test a stronger null than intended. The final paired BCa candidate rejected 969 of 1,000 equal-reversal null trials and produced 31 undefined bounds. End inference repair without confirmatory tests.

## 2026-11-22

- Start a separate Git repository in the empty Ranking Fragility Research folder. The PMForge workspace serves a different project.
- Keep the handoff's title question and use a descriptive subtitle. The audit supports a tightly scoped joint design. Position the project as building on existing uncertainty, prompt-perturbation and answer-scoring work.
- Pin llama.cpp build b12631 to commit e300919cc704ddde3a8a8346a8714f57eeeee71b. Using its prebuilt Windows CPU binary avoids an immediate compiler install and preserves the planned CPU/CUDA source lineage. The CUDA build remains to be tested.
- Prepare ungated fallback models SmolLM2 and Granite for Llama and Gemma if approvals are unavailable at the end of Phase C. Prefer them over an additional Qwen-family model with a separate research license. Retain the six intended candidates pending the access and conversion checks.
- Generate fixed subsets from repository-revision row indices. For MMLU, shuffle within subject and use round-robin ordering. Stratification means the estimand refers to the study's subject-balanced item mixture. Consider stratified-resampling sensitivity before preregistration.
- Use tokenizer IDs for all native completion calls. For chat prompts, parse special tokens from the template output and skip implicit BOS insertion. Validate template-specific start tokens on candidate models during the pilot.
- Preserve the handoff's S1 parser semantics. A leading capital A followed by whitespace can count as an answer even when it starts an English sentence. Measure this limitation in an extractor sensitivity audit or report it explicitly.
- For descriptive decisive-pair intervals, evaluate the exact discrete paired bootstrap distribution at zero inside each outer item resample. Conditional on the number of sampled discordances, the count favoring one model is binomial. This avoids unstable inner Monte Carlo decisions at the confidence threshold.
- Use orthogonal sums of squares on a complete balanced subgrid, explicitly including the highest interaction as a descriptive term. This avoids treating that term as an independently measured error and permits all model interactions to be counted. For a cut that removes selected quant-template combinations, restrict H2 to complete shared quant levels and report the restriction prospectively.
- Treat no decisive reference pairs and one-class predictor folds as undefined. A null or inconclusive result cannot support a robustness certificate without a prespecified practical margin and sufficiently small upper uncertainty bound.
- Reserve 200 additional MMLU items for backend parity and batch-repeat validation. Choose the next block after the core and calibration IDs in the same seeded subject-balanced sequence. This resolves the different requested sizes for the calibration subset and parity check without exposing core rows before registration.

## 2026-11-23

- Apply pre-freeze addendum v1.1. The confirmatory grid is five models from at least three distinct families, MMLU, ARC-Challenge and HellaSwag, four precisions (F16, Q8_0, Q4_K_M, Q3_K_M), four prompts (T0, T1, T4, T5) and all three MC scoring methods. GSM8K remains exploratory. Inference is conditional on this roster and its overlapping pairs.

- Test H2 in at least two of three benchmarks, and retain H3b's positive Spearman trend threshold for four of five models. Decide H3a and H4 after calibration, with at least 0.80 power required for H4. Validate H1 decisiveness with aligned pilot outcomes and projected item counts. Evaluate 90% paired intervals if a benchmark projects fewer than four decisive pairs, and retain any-flip and the split-half reference noise floor.

- Require an exact public GitHub registration tag and a matching public Zenodo archive before core execution. Randomize the order of model/template/benchmark blocks, run all four precisions of each block in one GPU session, and reject mixed session, device or driver within a block when validating the core grid. Quarantine an incomplete block before starting it again in a different session.

- Use nested seeded context prefixes for the configuration budget curve, with a separate spread-across-quantizations strategy. Compute Kendall tau-b on exact cumulative correct counts across a common benchmark item set. This preserves accuracy ties and avoids repeatedly ranking configurations at each budget.
- A same-slot CPU repeat reproduced all labels, while changing the slot count altered some predictions. Calibrate the CUDA slot policy separately and keep it fixed across study cells.

- The four paired CPU T0 checks qualify a first-paragraph stop as a candidate for calibration. A draft manifest can encode it with the t0_stop_at_blank_line YAML boolean. The core runner and analysis verify matching per-cell provenance. The registration must still choose the policy after CUDA validation.

- Audit v3 row provenance and timing separately from device layer placement. The pinned server emits layer placement at trace verbosity, so the parity notebook enables trace logging and checks actual offload before treating its outputs as CUDA evidence. Rebuild the pinned runtime and compare regenerated checkpoint hashes against the CPU registry because the nested artifacts were unavailable through the v3 download endpoint.

- Keep the paired H3 bootstrap interval as a measure of the sample operational contrast. Equal population reversal rates with unequal accuracy gaps produced substantial false rejection when the candidate centered bootstrap was interpreted as a population test. Evaluate the simultaneous direction bound on realistic grid sizes before selecting confirmatory inference.

- Mark the H3a contrast exploratory under the tested procedures. On the three-benchmark, five-model grid, the bootstrap and simultaneous-direction candidates returned 1,000 and zero rejections, respectively, in 1,000 trials of the equal-rate offsetting null. Both lie outside the v1.1 acceptance band. Keep the 3-point threshold for interpreting the exploratory estimate and retain the separate H3b direction criterion.

- Keep H2 exploratory under the tested procedures. The studentized contrast preserved the cross-item point estimator and exceeded 0.8 simulated power at 10% RRV, but the tested composite null boundary rejected 1.8% of the time. Its candidate results do not qualify for Holm.

### One-token scoring correction

The pre-freeze pilots reproduced a whitespace-only answer under the character-level optional-space grammar. Rule `letter_token_ids_v1` uses IDs whose single-token decoded form is one of A, B, C, or D, with an optional accompanying leading space allowed where the template permits it. The guarded-stop and throughput audits rerun under that rule. The updated repeat compares two corrected one-slot runs and retains the earlier-run comparison separately.

- Working manuscript title selected under v1.3 is “Does Your Leaderboard Survive the Laptop? Estimating Rank Stability of Small Open Models Under Quantization, Prompting and Scoring”. Both ACL-format drafts use estimation language and generated placeholders for the pending core outcomes.

- Under v1.4 retain a 0.5-hour account margin per quota window and a 25% reserve on measured generation time. Use this and the next quota windows before considering any cuts. Run MMLU and ARC first, then HellaSwag. Seed the order of model-by-benchmark groups and their templates. Use a 180-minute Kaggle request and a 150-minute campaign limit. Publish the verified pilot runtime to a private dataset for reuse.
- Keep the synthetic coverage diagnostic alongside the pending pilot-fitted coverage report. Synthetic results do not select the final primary estimand. Continue reporting the matched-reference contrasts as descriptive points with sensitivity to the reference policy.

- Final audit selects one-slot CUDA, guarded blank-line stopping and the 64-token cap. The two parsers agreed jointly on 1,433 of 1,440 pairs, with cap hits falling from 540 to 115. The one-slot repeat agreed on every prediction. Preserve the full three-benchmark design across the quota reset.
- Feasibility retains DPRR as primary. Label all three primary DPRR intervals approximate based on the audited pilot fit. The manuscript preprint will use a separate Zenodo deposit in place of arXiv, subject to final author approval and the venue's preprint policy.
