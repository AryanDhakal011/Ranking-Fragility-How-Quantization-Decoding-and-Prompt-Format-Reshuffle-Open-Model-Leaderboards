# Calibration record

## Host and artifacts

The Windows CPU build identifies itself as llama.cpp b12631 from the pinned source commit. Qwen3-1.7B was downloaded at its pinned Hugging Face revision, converted to an F16 GGUF, and quantized locally to Q4_K_M. Both checkpoints passed a brief generation check. Checksums are in configs/artifacts.json.

Constrained greedy scoring matched the highest-ranked allowed single-token letter on 100 of 100 CPU pilot comparisons for the F16 artifact. The check used 50 MMLU T0 items and 50 ARC T4 items. Token ranks came from an unconstrained pass. This checks those configurations on one CPU model.

## MMLU CPU runs

| Precision | Template | Rows | Token-cap hits | Strict rejects |
| --- | --- | ---: | ---: | ---: |
| F16 | T0 | 60 | 60 | 7 |
| Q4_K_M | T0 | 60 | 60 | 1 |
| F16 | T4 | 37 of 60 | 6 | 6 |
| Q4_K_M | T4 | 43 of 60 | 11 | 10 |

Each T0 cell ran at approximately 0.12 items per second under concurrent CPU loads. These timings describe the local engineering run. CUDA duration and isolated CPU/GPU throughput remain to be measured. Both T4 sessions stopped at the runner time limit and retain resumable shards.

T0 frequently continued the benchmark format past the first answer and sometimes reproduced pieces of item text. A separate paired diagnostic on the first six Q4_K_M T0 pilot items added a blank-line stop. Cap hits fell from six to three, with matching strict and lenient predictions on all six. The small diagnostic validates the code path and motivates a wider pilot comparison. The study protocol still needs a predeclared stop and cell-review rule.

## Outstanding measurements

- Measure prefill, decode and end-to-end throughput on a verified CUDA device. Record the model, quantization, slot count, runtime and driver, GPU model and usage.
- Run the disjoint pilot across the final candidate roster, validate tokenizer behavior and measure backend parity and within-backend batch agreement.
- Record cell quality and context-specific stop behavior. Convert throughput into a tiered projection with a rerun reserve.
- Select and record the final grid and cuts, validate the planned inferential tests and freeze the registration.

## November 23 follow-up

The 60-item Qwen3-1.7B Q4_K_M MMLU T0 stop comparison used matching pilot IDs. A blank-line stop reduced cap hits from 60 to 12 and generated tokens from 1,920 to 516. Constrained, strict, and lenient labels agreed on all 60 pairs. Strict rejection stayed at one item. Replication across model families and raw prompt templates is pending before a protocol decision.

Both 200-item MMLU T4 CPU parity baselines completed for Qwen3-1.7B. CUDA comparisons will require the same GGUF hashes, engine revision, template and item IDs.

The equivalent 60-item F16 comparison reduced cap hits from 60 to 21 and generated tokens from 1,920 to 901. Constrained, strict, and lenient predictions matched on all 60 ordered pairs. Strict rejection stayed at seven items. The full T4 pilot shards subsequently resumed to 60/60 at both precisions.

With the same Qwen3-1.7B Q4_K_M weights and T4 prompt, one-slot and four-slot CPU runs agreed on 191/200 constrained, 189/200 strict and 190/200 lenient predictions. A fresh one-slot run matched all 200 under each scoring rule. This isolates a change associated with slot configuration or the batching it induces in this test. It does not identify a CUDA effect. Preserve a fixed slot policy in the study and validate CUDA agreement independently before choosing it.

Granite 3.3 2B Instruct F16 and Q4_K_M were created from its pinned checkpoint and passed local sanity generation. The model remains an ungated candidate.

A 60-item MMLU T0 repeat on Granite Q4_K_M reproduced the token-saving pattern. Cap hits fell from 60 to 1 and generated tokens fell from 1,920 to 432. Constrained, strict, and lenient labels were identical for all 60 pairs. Both arms had zero strict rejects.

SmolLM2-1.7B Instruct Q4_K_M gave the same result on labels in the 60-item MMLU T0 stop comparison. Cap hits fell from 13 to 1 and generated tokens fell from 585 to 342. Strict rejection stayed at 29/60. Across the four paired CPU runs, the blank-line stop retained every observed prediction. It remains a candidate for canonical T0, with CUDA, additional models and additional benchmarks to check.

## Kaggle pilot v3

The worker reported two Tesla T4 devices with driver 580.178.04 and CUDA toolkit 13.0.88. The engine was built at the pinned revision with `GGML_CUDA_NO_VMM=ON`. Qwen3-1.7B F16 and Q4_K_M matched the hashes of the locally converted checkpoints. All 480 rows passed the reserved-ID, unique-key and provenance checks. The server used four slots and requested full offload. Default server logging omitted actual layer placement, so no offloaded layer count is recorded for v3.

| Precision | Benchmark | Template | Rows | Cap hits | Strict rejects | Items/s |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| F16 | MMLU | T0 | 60 | 60 | 7 | 5.18 |
| F16 | MMLU | T4 | 60 | 8 | 8 | 6.65 |
| F16 | ARC | T0 | 60 | 60 | 2 | 5.25 |
| F16 | ARC | T4 | 60 | 2 | 2 | 9.46 |
| Q4_K_M | MMLU | T0 | 60 | 60 | 1 | 7.30 |
| Q4_K_M | MMLU | T4 | 60 | 18 | 14 | 7.37 |
| Q4_K_M | ARC | T0 | 60 | 60 | 0 | 8.33 |
| Q4_K_M | ARC | T4 | 60 | 5 | 5 | 9.84 |

Items/s measures the wall span of generation and constrained scoring together, excluding build and download time. Median per-request prefill and decode rates across the four F16 cells ranged from 49.66 to 50.52 and 48.55 to 54.36 tokens/s, respectively. The Q4_K_M ranges were 76.68 to 81.50 and 86.39 to 89.86 tokens/s. These are request-level server timings under concurrency.

None of the eight cells had empty responses. T0 exceeded the protocol draft's review threshold in all four cells. Q4_K_M MMLU T4 also exceeded it, with 18 of 60 cap hits. The v1 parity notebook includes fresh T0 baseline and blank-line stop arms, sends layer-placement logs to the archive and fails if full offload is missing. A stop policy and slot count are pending paired results.

In Q4_K_M MMLU T4, four of the 18 capped generations retained a strict label and six retained a lenient label. Eight capped generations contained a blank line. Cutting the saved T4 text at its first blank line preserved strict and lenient labels for all 240 T4 generations across both quants and benchmarks. This offline check motivates a prospective diagnostic. It does not measure the effects of a live stop, especially on subsequent decoding batches.

## Addendum v1.1

The five pilot candidates passed CPU sanity generation at all four required precisions. The 20 binary hashes were independently recomputed and are recorded in `configs/artifacts.json`. GPU artifact generation and the aligned three-benchmark pilot were submitted separately. On two Qwen Q4_K_M MMLU T0 items, the prospective guarded stream reduced the 64-token-cap hits from two to zero, with both strict and lenient predictions unchanged. This checks implementation only. The broad 99.5% agreement threshold and net truncation reduction remain to be evaluated.

## November 25 parity audit

The downloaded parity and stop archives held eight llama-server logs. All eight report 29/29 layers offloaded and positive CUDA model buffer allocation. Each T4 parity shard contains the same 200 reserved MMLU IDs, and matching comparisons use identical checkpoint hashes.

| Matched T4 comparison | Constrained | Strict | Lenient |
| --- | ---: | ---: | ---: |
| CPU vs CUDA, F16, one slot | 197/200 | 200/200 | 200/200 |
| CPU vs CUDA, Q4_K_M, one slot | 183/200 | 175/200 | 176/200 |
| CUDA Q4_K_M, one vs four slots | 194/200 | 194/200 | 195/200 |
| CUDA Q4_K_M, independent four-slot repeat | 197/200 | 193/200 | 193/200 |

Q4_K_M T4 throughput rose from 4.66 to 6.74 items/s at four slots. Agreement fell below the addendum's 98% threshold for every score in the one-versus-four comparison. Use one slot for subsequent calibration and verify a fresh one-slot GPU repeat. At matched slot count, CPU-to-CUDA Q4_K_M accuracy changed by +0.5 points for constrained scoring, −2.5 for strict and −1.0 for lenient. The three F16 accuracies were unchanged. The Q4_K_M disagreement is a threat to transferring findings across backends. The confirmatory grid uses GPU data throughout.

In the four-slot legacy T0 stop check, the cap count fell from 240/240 to 79/240. Strict and lenient predictions jointly matched in 239/240 pairs. This policy used an unguarded stop and one template. The v1.1 guarded multi-template check remains pending.

The local tokenizer audit checked two MMLU pilot items on each of the four proposed templates per model. All 40 leading-BOS checks passed and none of the generations contained a residual thinking marker. The Qwen3 and SmolLM3 chat prompts rendered closed, empty thinking blocks. SmolLM2 uses its BOS token ID for turn delimiters, which may recur after the initial prefix. The audit distinguishes those occurrences from duplicated leading BOS.

## Final single-slot CUDA audit

The corrected GPU audit verified the five-model roster, the 20 registered GGUF hashes, complete GPU offload, and agreement on all 100 single-token scorer checks. The matched replay agreed on all 200 held-out predictions under each scoring rule. Across 1,440 paired pilot items, the guarded stop preserved both parsed predictions on 1,433 pairs, or 99.51%. Cap hits decreased from 540 to 115. The registered setting uses one Tesla T4 slot with the guarded blank-line stop and a 64-token cap.

In the timing corners, the largest checkpoint at F16 ran 0.94–3.53 items/s, with median prefill of 26.96–30.98 tokens/s and median decode of 27.65–32.26 tokens/s across timed cells. The smallest checkpoint at Q3_K_M ran 3.63–16.79 items/s and median prefill of 74.61–138.82 tokens/s. Median decode ranged from 0 to 155.45 tokens/s, including cells with single-token completions. The measured conservative cost with 25% reserve was 29.26 GPU hours. The full 60-block grid remains in scope. The audited schedule fits 47 blocks before reset and 13 after, given the quota snapshot and 0.5-hour margin.

See `results/calibration/audit-v13.json` for paired diagnostics, per-cell timings and backend-noise measurements. The verified pinned CUDA runtime is available as a private Kaggle dataset for reuse.
