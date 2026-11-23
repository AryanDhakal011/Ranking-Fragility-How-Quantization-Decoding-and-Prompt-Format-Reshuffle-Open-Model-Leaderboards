# Research status

Updated 2026-11-23, Nepal time. The latest account check reported 1.03 GPU hours used and 28.97 hours remaining of 30.00. Spend $0.

| Gate | State | Evidence needed next |
| --- | --- | --- |
| 0 Literature, venues, model selection | Audit, venue review and candidate registry complete | Resolve gated access or confirm ungated substitutes after conversion checks |
| 1 Pilot validation | Eight Kaggle pilot cells audited. Both v1.1 calibration and the prior CUDA parity job submitted. All 20 local checkpoints verified. | Aligned five-model pilot, GPU artifact comparison, tokenizer checks, fixed settings, calibrated tests and decisive-pair feasibility |
| 2 Registration | v1.1 protocol draft in prereg/DRAFT.md | Complete freeze package, public GitHub tag and matching Zenodo archive |
| 3–4 Main campaign | Pending | Frozen design, complete Tier 1 and calibrated Tier 2 |
| 5 Paper, release and submission | ACL-format protocol PDFs compiled and visually checked | Audited results, final figures and tables, manuscript conclusions, release and author approval |

## Local evidence

- All four benchmarks loaded at recorded revisions. Eight tracked subset files contain 1,200 core and 240 pilot IDs. Core and pilot are disjoint per benchmark.
- The CPU integration check generated 18 rows across the six multiple-choice templates. A second pass added zero duplicate rows.
- Qwen3-1.7B F16 was converted from the pinned source checkpoint, then quantized locally to Q4_K_M. Both artifacts passed sanity generation and SHA-256 checks.
- The constrained-token check agreed on 100 of 100 tested CPU pilot examples.
- Both 60-item MMLU cells finished for T0 and T4 in each of F16 and Q4_K_M. Both 200-item CPU T4 baselines finished. Paired T0 stop diagnostics are recorded in docs/CALIBRATION.md.
- Granite 3.3 2B Instruct and SmolLM2-1.7B Instruct F16 and Q4_K_M converted and passed CPU generation checks. Artifact hashes are in configs/artifacts.json.
- On 200 Qwen3-1.7B Q4_K_M MMLU T4 items, one-slot and four-slot CPU runs agreed on 191 constrained, 189 strict, and 190 lenient predictions. One-slot repeats matched all 200 by each scoring method.
- 98 local tests passed and lint passed. Core execution requires a verified public registration. Synthetic testing invalidated the raw variance-share interval and supports evaluating a cross-item correction.

## Critical path

Kaggle pilot v3 completed on a two–Tesla T4 worker in 39m33s. Its 480 paired outputs passed ID, row-key, checkpoint and engine provenance checks. The default server verbosity omitted layer placement. The private parity notebook v1 launched with trace logging and full layer-offload verification, a one-slot versus four-slot comparison, a fresh repeat and paired T0 stop checks.

The v1.1 confirmatory benchmarks are MMLU, ARC-Challenge and HellaSwag. GSM8K is exploratory. The confirmatory grid, hypothesis outcomes, public timestamp and submission remain pending.
