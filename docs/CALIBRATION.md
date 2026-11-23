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
