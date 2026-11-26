# Research status

Updated November 26, 2026, Nepal time. The authenticated Kaggle account reported 5.52 GPU hours used and 24.48 hours remaining of 30.00 after the replacement pilot completed. The account reports its next reset on **Saturday, November 28 at 05:45 Nepal time** (00:00 UTC). The campaign will preserve whole blocks across quota weeks and retain a 0.5-hour safety margin per week.

| Gate | State | Next evidence |
| --- | --- | --- |
| 0 Literature, venues, model selection | Initial audits complete. Five-model roster selected. | Refresh the novelty and venue audits before submission |
| 1 Pilot validation | Pilot audit passed. Guarded stop and 64-token cap selected. DPRR feasibility and pilot-fitted coverage measured. | Include calibration evidence in the public release |
| 2 Registration | Public freeze verified. GitHub release and Zenodo record contain the same tagged file set and bytes. | Gate 2 complete |
| 3–4 Main campaign | First private GPU session running. No completed core blocks recorded yet. | Sync and validate the SmolLM3-3B MMLU blocks before advancing |
| 5 Paper, release and submission | Manuscript draft and result-generation tooling are local. | Add observed estimates, reproduce from the released files, and obtain author sign-off |

The legacy calibration and stop jobs failed because a one-token grammar accepted a standalone space. Both failure items reproduced on the pinned CPU engine. The corrected token-ID rule returned valid answers across all five checkpoints in the local screen. Its score matched the highest allowed pre-sampling logit on 100 of 100 Qwen pilot items when checked against the logits from the same call. The new private Kaggle notebook reruns the full five-model pilot without combining incompatible score definitions.

CPU–GPU item agreement on the held-out Qwen Q4_K_M diagnostic was 87.5–91.5% across scoring rules. GPU minus CPU aggregate accuracy moved by +0.5, −2.5 and −1.0 percentage points for constrained, strict and lenient scoring. These are pilot diagnostics.

The matched-reference simulation reproduced an upward strict-minus-constrained reversal contrast of about 5.7 percentage points in the equal-reversal scenario with unequal margins. Scoring contrasts are therefore registered as descriptive points with a sensitivity range. The study uses estimation and reports paired uncertainty without hypothesis tests.

The laptop coverage diagnostics finished for all six scenarios. A fresh clone reproduced all 17 generated figure, table and macro files byte-for-byte on an explicitly synthetic, three-benchmark fixture. Both synthetic PDFs compiled. The corrected Kaggle audit and pilot-fitted coverage are complete. The full core is forecast at 29.26 GPU hours including reserve, with 47 blocks in the first planned quota window and 13 in the second. Check account quota again at launch. The upcoming EACL and NAACL SRW venue routes remain conditional on the measured campaign schedule and author approval.

## Publication and campaign

The GitHub release and DOI were verified before the first core session was submitted. The archived commit covers 240 cells in 60 hardware-blocked groups. [GitHub release](https://github.com/AryanDhakal011/Ranking-Fragility-How-Quantization-Decoding-and-Prompt-Format-Reshuffle-Open-Model-Leaderboards/releases/tag/prereg-v1) · [Zenodo DOI](https://doi.org/10.5281/zenodo.24562939)
