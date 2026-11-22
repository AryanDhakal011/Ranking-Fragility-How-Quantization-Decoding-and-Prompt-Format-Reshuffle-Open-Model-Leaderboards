# Research status

Updated 2026-11-22, Nepal time. GPU-hours used 0. Spend $0.

| Gate | State | Evidence needed next |
| --- | --- | --- |
| 0 Literature, venues, model selection | Audit, venue review and candidate registry complete | Resolve gated access or confirm ungated substitutes after conversion checks |
| 1 Pilot validation | Windows CPU smoke and first study checkpoint verified | Remaining checkpoints, authenticated CUDA smoke, tokenization coverage, deterministic reruns, backend parity and measured CUDA throughput |
| 2 Registration | Protocol draft in prereg/DRAFT.md | Calibration-informed grid, validated confirmatory tests, full artifact hashes and prereg-v1 tag |
| 3–4 Main campaign | Pending | Frozen design, GPU access, complete Tier 1 and calibrated Tier 2 |
| 5 Paper, release and submission | ACL-format protocol PDFs compiled and visually checked | Audited results, final figures and tables, manuscript conclusions, release and author approval |

## Local evidence

- All four benchmarks loaded at recorded revisions. Eight tracked subset files contain 1,200 core and 240 pilot IDs. Core and pilot are disjoint per benchmark.
- The CPU integration check generated 18 rows across the six multiple-choice templates. A second pass added zero duplicate rows.
- Qwen3-1.7B F16 was converted from the pinned source checkpoint, then quantized locally to Q4_K_M. Both artifacts passed sanity generation and SHA-256 checks.
- The constrained-token check agreed on 100 of 100 tested CPU pilot examples.
- Two 60-item MMLU T0 cells finished. Two T4 cells preserved partial shards at the runner deadlines. Initial T0 cap rates and the paired stop diagnostic are recorded in docs/CALIBRATION.md.
- 77 local tests passed. Lint passed. Core execution refused to start before the registration tag.

## Critical path

Provide a phone-verified Kaggle account and authenticate the local CLI. The Windows host has Intel Arc and lacks a detected NVIDIA CUDA device. Once authenticated, run the private notebook and record account quota before choosing the core grid. The first GPU notebook is prepared and awaits live validation.

The confirmatory grid, hypothesis outcomes, release DOI and submission remain pending.
