# Research status

Updated 2026-11-25, Nepal time. The latest account check reported 2.09 GPU hours used and 27.91 hours remaining of 30.00. Spend $0.

| Gate | State | Evidence needed next |
| --- | --- | --- |
| 0 Literature, venues, model selection | Audit, venue review and candidate registry complete | Resolve gated access or confirm ungated substitutes after conversion checks |
| 1 Pilot validation | Eight original pilot cells audited. T4 parity verified with full GPU offload. All 20 local checkpoints and 40 tokenizer BOS checks verified. | Five-model GPU pilot v2, single-slot repeat, guarded stopping, inference validation and pilot-fitted decisive-pair feasibility |
| 2 Registration | v1.2 estimation protocol draft in prereg/DRAFT.md | Complete Gate 1, stage audited evidence, publish public GitHub tag and matching Zenodo archive |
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
- 104 local tests passed and lint passed. Core execution requires a verified public registration. The final inference-repair time-box is closed.

## Critical path

The completed private parity notebook supplied eight full-offload logs. Four-slot Q4_K_M agreement with one slot fell below 98% for each scoring method. The corrected five-model calibration notebook v2 and the guarded-stop pilot are running privately at one slot. H2 and H3a are exploratory under the tested procedures because their candidates failed null calibration.

The v1.2 main benchmarks are MMLU, ARC-Challenge and HellaSwag. The final BCa repair failed the null gate. The main study is a preregistered estimation design. Model ranking results, the public timestamp and submission remain pending.
