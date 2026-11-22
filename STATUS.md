# Research status

Updated 2026-11-22, Nepal time. Kaggle reported approximately 0.01 GPU hours used and 29.99 hours remaining of 30.00. Spend $0.

| Gate | State | Evidence needed next |
| --- | --- | --- |
| 0 Literature, venues, model selection | Audit, venue review and candidate registry complete | Resolve gated access or confirm ungated substitutes after conversion checks |
| 1 Pilot validation | Windows CPU smoke and first study checkpoint verified | Private CUDA pilot v2 queued. Remaining checkpoints, throughput, tokenization and parity validation pending. |
| 2 Registration | Protocol draft in prereg/DRAFT.md | Calibration-informed grid, validated confirmatory tests, full artifact hashes and prereg-v1 tag |
| 3–4 Main campaign | Pending | Frozen design, complete Tier 1 and calibrated Tier 2 |
| 5 Paper, release and submission | ACL-format protocol PDFs compiled and visually checked | Audited results, final figures and tables, manuscript conclusions, release and author approval |

## Local evidence

- All four benchmarks loaded at recorded revisions. Eight tracked subset files contain 1,200 core and 240 pilot IDs. Core and pilot are disjoint per benchmark.
- The CPU integration check generated 18 rows across the six multiple-choice templates. A second pass added zero duplicate rows.
- Qwen3-1.7B F16 was converted from the pinned source checkpoint, then quantized locally to Q4_K_M. Both artifacts passed sanity generation and SHA-256 checks.
- The constrained-token check agreed on 100 of 100 tested CPU pilot examples.
- Two 60-item MMLU T0 cells finished. Two T4 cells preserved partial shards at the runner deadlines. Initial T0 cap rates and the paired stop diagnostic are recorded in docs/CALIBRATION.md.
- 77 local tests passed. Lint passed. Core execution refused to start before the registration tag.

## Critical path

The phone-verified Kaggle account is authenticated in the local CLI. The private first pilot detected two Tesla T4s. Version 1 stopped at checkout because the branch-only bundle omitted a remote HEAD. Version 2 explicitly checks out main. The corrected checkout was also verified locally. The cloud run is queued. A 200-item MMLU reserve is disjoint from the core and calibration subsets and is used for parity checks only.

The confirmatory grid, hypothesis outcomes, release DOI and submission remain pending.
