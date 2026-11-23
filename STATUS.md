# Research status

Updated 2026-11-23, Nepal time. Kaggle reported approximately 0.29 GPU hours used and 29.71 hours remaining of 30.00. Spend $0.

| Gate | State | Evidence needed next |
| --- | --- | --- |
| 0 Literature, venues, model selection | Audit, venue review and candidate registry complete | Resolve gated access or confirm ungated substitutes after conversion checks |
| 1 Pilot validation | Windows CPU smoke and first study checkpoint verified | Private CUDA pilot v3 engine compiled. Remaining checkpoints, GPU throughput, tokenization and cross-backend parity pending. |
| 2 Registration | Protocol draft in prereg/DRAFT.md | Calibration-informed grid, validated confirmatory tests, full artifact hashes and prereg-v1 tag |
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
- 80 local tests passed and lint passed. Core execution is gated on the registration tag. Synthetic testing invalidated the raw variance-share interval and supports evaluating a cross-item correction.

## Critical path

Kaggle authentication, private data attachment and T4 device detection succeeded. Version 1 stopped at its bundle checkout. Version 2 checked out the repository and installed dependencies, then CMake failed to link the optional CUDA virtual memory component. Version 3 uses the pinned engine with the supported GGML_CUDA_NO_VMM build option and built both the CUDA server and quantizer. The server printed the pinned source revision. Retrieval of the private run requires fresh Kaggle CLI authorization.

The confirmatory grid, hypothesis outcomes, release DOI and submission remain pending.
