# Defense pack draft

## Statement of purpose drafts

### 150-word version

I designed this project around a practical deployment decision: whether a model selected from a leaderboard remains a good choice after quantization, a new prompt template, or a different answer parser. The study compares five open-weight models on shared benchmark items. It estimates rank agreement, reversals, and the accuracy cost of choosing the reference winner. I use a preregistered estimation framework because the proposed testing procedure failed a synthetic equal-reversal check. That failure also showed how unequal margins can make the same number of true reversals appear different across scoring methods. The project records backend and batching variability, ties, and undecidable comparisons alongside the estimates. Its conclusions apply to the observed models and experimental settings. This work connects statistical reasoning with deployment engineering and emphasizes that a reproducible protocol should make uncertainty, failure modes, and limits visible. I want to extend that approach to other evaluation systems where measurement choices affect decisions.

### 300-word version

I chose this project to study a common deployment decision: a practitioner reads a leaderboard, picks a model, and then changes its weight precision, prompt format, or answer parser to fit a local application. A small accuracy shift can reorder close models, while a shared shift can leave the decision unchanged. The project evaluates five open-weight instruction-tuned models on the same English multiple-choice items. It varies four GGUF precisions and prompt templates and compares three scoring procedures. I focus on rank agreement, reversals, and the deployment accuracy gap incurred by keeping the reference winner.

A central methodological lesson came from an equal-reversal simulation. Two scoring conditions had the same true reversal count but different accuracy margins, so a procedure detected the larger reversals more readily. The final attempted test produced many false rejections and some undefined intervals. I switched to preregistered estimation, paired the item resamples across settings, separated scorer-matched comparisons from a shared-reference analysis, and treated the scoring difference as a descriptive estimate with sensitivity to the reference definition. I also use simulated coverage to qualify intervals for discrete rank statistics.

The engineering work makes the comparison auditable. Checkpoints are rebuilt from pinned revisions and checked by hash. Matched backend and slot-count runs measure execution variability, and the core protocol requires a publicly timestamped registration before any core evaluation. The release plan contains item IDs and parsed per-item records for reproducibility while excluding benchmark question text and checkpoint weights.

The result is a bounded study of specific models and deployment settings. It demonstrates a way to connect inference to an operational model-selection decision and to report when evidence becomes weak near ties. The experience motivates follow-up questions about tokenization efficiency across languages and whether transcription errors predict how well downstream systems recover meaning. In each case I want to test how a measurement maps to a decision.

## Glossary

| Term | Meaning |
| --- | --- |
| Context | A particular precision, prompt template and scoring rule on one benchmark |
| Reference | F16 with the canonical prompt and constrained scoring. Scorer-matched references use the corresponding scorer |
| Headline | Q4_K_M, chat-wrapped T4 and lenient scoring |
| Decisive pair | Models whose paired reference-accuracy interval excludes a tie |
| DPRR | Strong reversals divided by decisive reference pairs |
| Regret | Deployment accuracy gap between the best observed model and the reference choice |
| Coverage | Fraction of simulated intervals containing the known target |
| Noise floor | Variability measured through controlled repeats or split-half comparisons |

## Questions to practice

1. **Why compare ranks?** Deployment requires a choice among models. A uniform accuracy change can leave that choice intact.
2. **What is quantization?** An encoding of model weights with fewer bits, often mixed across tensors.
3. **What is GGUF?** A file format for model tensors and metadata used by llama.cpp.
4. **Why self-quantize?** It controls source weights, conversion version and quantizer settings across variants.
5. **What is paired evaluation?** Each model and condition is tested on the same items, preserving shared item difficulty.
6. **What is a decisive pair?** Its paired reference accuracy interval excludes zero.
7. **What counts as a strong reversal?** A deployment interval lies entirely on the opposite side of zero.
8. **How is DPRR calculated?** Divide strong reversals by decisive reference comparisons.
9. **What if there are no decisive pairs?** The rate is undefined and the denominator is reported.
10. **What is an item bootstrap?** Resample item indices with replacement and reuse those indices across models and contexts.
11. **What is Kendall tau-b?** A tie-adjusted measure of pairwise rank agreement.
12. **What is regret?** The deployment accuracy gap between its best observed model and the model selected in the reference.
13. **Does measured regret answer performance on new items?** It is descriptive on the observed items, with potential selection optimism.
14. **What is an interaction?** A condition changes the relative performance of models when its effect varies by model.
15. **What does strict versus lenient identify?** The effect of applying two parsers to identical generated responses.
16. **What else changes under constrained scoring?** Decoding and, for some chat prompts, the assistant prefix.
17. **Can parseable errors identify knowledge loss?** The experiment measures observable response categories. Latent knowledge is unobserved.
18. **Why include a noise floor?** Estimated orders can differ across item samples even when the evaluation setup is fixed.
19. **Why split pilot and core?** A disjoint pilot supports calibration before the registered core evaluation.
20. **Why estimation?** Tested reversal procedures failed calibration. Effect sizes, denominators and coverage checks describe the evidence within the roster.
21. **What is AUROC?** The probability that a random reversal receives a higher score than a random non-reversal, with half credit for ties.
22. **Why hold out benchmarks?** It evaluates transfer to an unseen task family within the tested set.
23. **Why measure CPU/GPU parity?** Numerical and batching differences can change greedy outcomes and limit how directly GPU measurements transfer to a laptop.
24. **What if the result is null?** Report uncertainty and observed coverage. Practical robustness requires a sufficiently tight bound.
25. **What if funding permits more compute?** Expand the models, templates, languages and item sets, then replicate on actual laptop backends.
26. **What does 969 of 1,000 mean?** The BCa candidate rejected equality in 969 simulations with equal latent reversal counts. This is a calibration failure of the procedure.
27. **Why did the repair fail?** Strong reversals cleared decisiveness more often than weak reversals in the unequal-margin challenge. The common reference and joint item resampling were already in place.
28. **Why GPU-only core runs?** CPU and GPU differed on matched predictions. One registered backend and fixed slots keep that source of variation out of the core comparisons.
29. **What can generalize?** The protocol can be reused. These estimates are conditional on the five models, GGUF variants, prompts, benchmarks and backend evaluated.
30. **Why check matched scoring references?** It reduces a scorer's privileged sharing with the common reference. Unequal-margin bias can persist, so the paper reports the point contrast and its sensitivity band.

## Five-minute talk draft

- Start with the decision to pick one small model and use a quantized copy.
- Show the crossed design and identify the reference and headline deployment settings.
- Explain rank comparisons using one hypothetical pair and two paired intervals.
- Present the headline estimates and uncertainty by benchmark after the main grid passes integrity checks.
- Show what the parser comparison and probe results can support, and close with the measured scope.

## What the author did and what automation did

The author supplied the research handoff and approved the move to estimation, the roster scope and publication rules. Codex assisted with implementation, private GPU runs, simulations, source checks, manuscript drafts and reproducibility tooling. Before using either statement of purpose draft, the author should verify and personalize every first-person statement, record their direct contributions, and review the claims ledger. Authorship, disclosure approval and submission remain author responsibilities.

## Follow-up projects

- **Tokenization inequity.** Compare tokens per character and per human-annotated unit across aligned multilingual meaning groups. Control for script, normalization and source mix. Report context occupancy and prefix truncation alongside uncertainty.
- **WER and downstream understanding.** Compare transcription hypotheses that share word error rates but differ in errors on entities, negation or intent. Pair downstream question answering and retrieval with the corresponding reference transcripts to quantify what WER predicts.
