# Defense pack draft

## Summary

Leaderboards compare language models under a standardized evaluation configuration. Laptops often run quantized copies of the same models with different prompts and response parsing. This project asks whether a clearly better benchmark model can become clearly worse after those deployment choices change. It evaluates the same items in all configurations so that differences are paired. A reversal counts only when the models are distinguishable in both settings and the direction changes. The study also measures the accuracy gap incurred by selecting the reference winner, tests how different scoring procedures affect apparent reversals, and explores whether a few deployment evaluations can flag comparisons that need more testing.

The paper is a preregistered estimation study of five specific models. The final scoring repair failed its synthetic calibration, so the analysis reports effect sizes, denominators and uncertainty. The primary estimand depends on the predeclared pilot feasibility rule. If decisiveness is too sparse, explain the posterior-weighted reversal rate and why rank agreement and regret still address deployment decisions. Keep observed execution noise and model-roster scope visible when presenting the results.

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
19. **Why split pilot and core?** Calibration should precede outcome inspection on confirmatory items.
20. **What is Holm correction?** A step-down method for controlling familywise error across valid hypothesis p-values.
21. **What is AUROC?** The probability that a random reversal receives a higher score than a random non-reversal, with half credit for ties.
22. **Why hold out benchmarks?** It evaluates transfer to an unseen task family within the tested set.
23. **Why measure CPU/GPU parity?** Numerical and batching differences can change greedy outcomes and limit how directly GPU measurements transfer to a laptop.
24. **What if the result is null?** Report uncertainty and observed coverage. Practical robustness requires a sufficiently tight bound.
25. **What if funding permits more compute?** Expand the models, templates, languages and item sets, then replicate on actual laptop backends.

## Five-minute talk draft

- Start with the decision to pick one small model and use a quantized copy.
- Show the crossed design and identify the reference and headline deployment settings.
- Explain rank comparisons using one hypothetical pair and two paired intervals.
- Present the headline estimates and uncertainty by benchmark after the main grid passes integrity checks.
- Show what the parser comparison and probe results can support, and close with the measured scope.

The author should document their own contributions after reviewing the work. This draft reflects AI assistance with literature discovery, implementation, validation and writing. Claim, contribution and presentation details require author review and empirical results.
