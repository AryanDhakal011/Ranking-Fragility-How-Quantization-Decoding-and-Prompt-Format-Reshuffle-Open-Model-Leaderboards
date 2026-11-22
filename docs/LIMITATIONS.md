# Limitations to carry into the manuscript

- Study models, prompts, quantizer, precision levels, greedy sampling and backends bound external validity. Measured ranks do not automatically transfer to runtime or hardware outside the design.
- Benchmark item selection, possible training contamination, public test familiarity and MMLU subject weighting limit what accuracy and uncertainty represent.
- Paired confidence intervals capture item sampling under the specified target and design. Model families and tested contexts are a fixed set.
- Constrained scoring and free generation vary both decoding and, for selected chat prompts, the assistant prefix. Strict versus lenient comparison holds output constant.
- Parse failure and error on a parseable output are observable categories. A latent knowledge change is unidentified.
- Pair selection and a small number of strong reversals can make interval estimates unstable. Indeterminate folds and undefined rates remain visible.
- Failure to establish a meaningful reversal rate can coexist with wide uncertainty. Any robustness claim needs a defensible upper bound within the specified practical tolerance.
