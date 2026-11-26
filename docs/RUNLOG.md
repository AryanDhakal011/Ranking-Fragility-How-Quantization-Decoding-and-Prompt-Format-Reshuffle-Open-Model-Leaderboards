# Run log

## 2026-11-22

- Created the isolated repository, installed Python tools in the project virtual environment and verified model and dataset metadata. The first subset invocation preceded dependency installation and failed with a missing module. Restarted after installation and generated all eight ID files.
- Downloaded the official Qwen2.5 0.5B Q4_K_M artifact for the CPU integration check. Its SHA-256 is 74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db. Ran 18 synthetic questions-by-template rows across T0–T5, then verified zero additional rows on rerun. Smoke shards are under results/smoke.
- The first Kaggle CLI check exposed a missing six dependency. Adding it restored CLI version and help commands. The authentication check found no local Kaggle credential. CUDA notebook execution is pending.
- Downloaded the Qwen3-1.7B source checkpoint, converted it to F16 and generated Q4_K_M. Both artifacts returned a nonempty answer to a short sanity prompt. Recorded checksum, size and engine lineage.
- Qwen3-1.7B F16 CPU grammar check agreed on 100/100 examples. The first 60-item T0 cells finished for F16 and Q4_K_M. T4 deadlines preserved 37 F16 and 43 Q4_K_M rows. Initial raw outputs were flagged for heavy truncation and preserved.
- Ran six paired Q4_K_M pilot items with a blank-line stop in a separate shard. Cap hits fell from six to three with all parsed labels matching. The six-item T4 smoke produced zero cap hits. These are pilot diagnostics.
- Confirmed 77 passing local tests and a clean lint pass. Verified that core execution fails before the registration tag and leaves no raw core directory. Notebook JSON and Python cells passed static validation.
- Built and visually checked both three-page protocol PDFs. A duplicate BibTeX style declaration was removed and the builds were rerun successfully. Three explicit result placeholders remain. The final asset gate rejected the incomplete build.

## 2026-11-22 evening

- Authenticated the Kaggle CLI and created a private pilot source dataset. A relative forward-slash upload directory triggered a Windows CLI staging-path error. Using the resolved native path succeeded.
- Launched private notebook version 1 on the T4 accelerator. The runtime detected two Tesla T4 devices with driver 580.178.04. Version 1 stopped during environment setup when the branch-only bundle left the worktree empty. Preserved the log in .local/kaggle-output/v1.
- Added and locally tested an explicit main checkout against the same uploaded bundle. Submitted version 2. The account quota endpoint reported 30.00 weekly GPU hours, about 0.01 used, with a reset at 05:45 Nepal time on November 28.
- Reserved and verified 200 additional MMLU parity IDs. Started the Qwen3-1.7B Q4_K_M T4 CPU baseline on those IDs.

## 2026-11-23 morning

- Completed both 200-item MMLU T4 CPU baselines for Qwen3-1.7B at F16 and Q4_K_M. CUDA parity still requires matching artifacts and cells.
- Kaggle v2 checked out the source and installed dependencies. Its CUDA 13.0 CMake configuration failed at an optional direct driver link. Preserved the full log in .local/kaggle-pilot-v2.log. Enabled the pinned engine's GGML_CUDA_NO_VMM option, created the next private dataset version and submitted pilot v3. The current account reported 29.98 of 30 GPU hours remaining.
- Used paired synthetic data to reject the naive percentile interval for ranking-relevant variance share. Added and unit-tested a cross-item correction. Documented H2 and H3 candidate calibration in docs/INFERENCE_VALIDATION.md.

- Version 3 was assigned a worker and passed CMake configuration with the CUDA VMM option disabled. The private source bundle was downloaded back and matched the uploaded bundle by SHA-256. The build logs showed CUDA object compilation.
- Repeated the Qwen MMLU T4 CPU cell on all 200 parity IDs. Slot-count comparison was 191/200 constrained, 189/200 strict and 190/200 lenient. A fresh one-slot repeat matched all responses after parsing.
- Validated pinned F16 and Q4_K_M checkpoint generation for Granite and SmolLM2. Expanded the paired T0 stop diagnostic to these two families and F16 Qwen. The analysis entry point recovered a planted reversal from synthetic JSONL input and passed all 80 repository tests.

## 2026-11-23 evening

- The version 3 live log reached successful CUDA server and quantizer builds. The server identified commit e300919, and the Kaggle worker reported two Tesla T4 devices.
- The local log reader hit a Windows code-page encoding error during checkpoint download. Use PYTHONIOENCODING=utf-8 for Kaggle log retrieval. The private run status endpoint requires refreshed CLI authorization before outputs can be inspected.
- Verified that a draft registration can encode canonical T0 stopping with consistent core runner and analysis metadata. All 80 tests passed.
- Restored authenticated CLI access. The Kaggle pilot v3 completed in 39m33s. Downloaded the 197,000-byte private archive through the path-specific Kaggle API. Its SHA-256 is `b6107d853400720495356ccbbcd05f6d974eab9ecc0c41905440dafff3390211`. The local archive and audit are under `.local/kaggle-output/v3`.
- Audited all eight complete cells after confirming that the pinned engine's model-layer info messages require trace verbosity. Both checkpoint hashes matched the CPU registry. Device and engine logs were present. Full layer offload remains unverified for v3.
- The path-specific Kaggle API did not return the nested v3 runtime or weight files. The private CUDA parity job therefore rebuilds the same pinned engine and weights in temporary storage and verifies the weight hashes before running. Submitted `rankfrag-private-cuda-parity/1` on Tesla T4 and observed it running. The notebook adds a full-offload assertion and paired T0 stop verification.
- Started the matching CPU T0 parity baselines at one slot, on the 200-item MMLU reserve for Q4_K_M and F16. These complement the completed CPU T4 baselines. The current CUDA job covers the T4 reserve and the separate 60-item T0 stop pairs.
- Added a CUDA startup check to the shared runner for future sessions. It requires full reported layer placement and a positive device model buffer from the current server invocation. Added a one-model campaign launcher driven by the frozen manifest and confirmed that the missing registration tag stops it before creating core outputs.
- Reviewed all 240 T4 pilot generations and checked strict and lenient parsing after retrospective blank-line text truncation. Ran paired-parser H3 stress simulations and added a conservative candidate population test. The paired offsetting-reversal null exposed severe bias in the previous candidate. Full repository tests passed, 90 in total.

## Pre-freeze addendum v1.1

- Recorded the three-benchmark confirmatory grid, five-model roster scope, inference and publication gates, and human account prerequisites. Core items have not run.
- Verified local F16 and Q4_K_M sanity generation for SmolLM3 and Phi-4-mini at the pinned revisions. Started the remaining local precision conversions.
- The Kaggle file listing confirmed that v3 saved the CUDA binaries and weights, even though direct requests for nested files returned 404. Submitted the private v1.1 calibration notebook with v3 output as a cache and a pinned rebuild fallback. Its disjoint T0 pilot is designed to provide matched F16 and Q4_K_M outcomes for all five candidates and three benchmarks.
- Verified all 20 local GGUF checksums and sanity records and staged a 240-cell draft manifest in the ignored local staging directory. Implemented session blocking, a public registration gate, and a prospective paired guarded-stop check. The CPU smoke passed on both items and the local test suite passed 98 tests. Built both manuscript drafts with the v1.1 scope and author-review AI disclosure.

## 2026-11-25

- Retrieved both CUDA parity archives and verified eight offload logs and four matched T4 comparisons. The one-versus-four-slot comparison failed the 98% agreement threshold. Recorded the backend accuracy shifts and legacy stop outcomes in the calibration record. Both CPU T0 reserve baselines reached 200/200.
- The first v1.1 five-model notebook exited in Papermill before running any cells because the notebook omitted its kernelspec. Added explicit Python 3 metadata, validated the notebook with nbformat, and submitted v2 as a private run. Added the two one-slot GPU T0 reserves and a fresh one-slot T4 repeat. The CLI reported v2 running.
- Submitted a separate private guarded-stop pilot using one slot, a 64-token cap in both arms and six disjoint pilot items per cell. It tests all 240 planned cells and yields 1,440 matched stop pairs. Re-downloaded the new private source bundle and verified its checksum against the uploaded copy. Both Kaggle jobs reported running.
- Added a matched split-half excess-flip diagnostic and a post-session monitor that validates registration, item coverage and hardware provenance. The monitor prints only completion, empty-output and truncation numbers.

## Finish-line handoff v1.2

- Set one-slot CUDA in the draft settings. Built a combined audit for the two private jobs and started a local watcher to retrieve and validate their outputs through the Kaggle CLI. The audit estimates inference cost from measured largest-F16 and smallest-Q3 timing cells, with the 25% reserve.
- Rejected scoring-label swaps for the nonexchangeable equal-reversal null. Ran the last paired BCa repair on 1,000 full-grid null simulations. It rejected 969, with 31 undefined intervals. Closed inference repair and designated the study as estimation.
- Implemented the posterior-weighted fallback, gated protocol staging, private campaign worker, paper result macros, and a parsed-output release exporter. The core grid remains locked until the public GitHub and Zenodo receipt matches the tagged protocol.

## Wrap-up handoff v1.3

- The two private prereq notebooks stopped on invalid constrained answers at Q3_K_M. The saved Kaggle logs identify Qwen3-1.7B and SmolLM2-1.7B, and a replay with the same checkpoints on the pinned CPU engine reproduced a standalone space token on both flagged items. The character grammar admitted a space as an unfinished answer, which exceeds the one-token scoring definition. Constraining to verified token IDs returned complete letters on both items.
- Recovered the legacy Qwen pilot archive and reserve before resubmission. The new private combined job rebuilds one CUDA runtime, runs fresh pilots using the corrected scoring rule, and writes validation and timing artifacts. Legacy outputs remain separate. No core items ran.

### Corrected pilot (November 26, 2026)

The private replacement is `rankfrag-private-v13-pilot/1`. It uses a single pinned CUDA build and recomputes the five-model and stop pilots under the same token-ID rule. The source bundle was downloaded from Kaggle and matched the uploaded SHA-256. The notebook asserts the exact source commit. The corrected CPU check matched the maximum accepted pre-sampling logit for 100 of 100 pilot examples. An earlier validator differed on two examples when it evaluated logits in a separate request with a different prompt-cache history. The repeated local computation showed that cache reuse changes logits and that disabling reuse in both calls preserved agreement on the affected items. The revised validator extracts unmasked logits from the same request. GPU validation is pending.

### v1.4 laptop work

- Verified the November 28 quota reset and implemented two-window, whole-block scheduling. The laptop tasks used no additional GPU sessions.
- Completed the six synthetic coverage scenarios and retained all 36 metric records. The same paired resampling distribution is evaluated via frequencies of intact item vectors, with posterior weights cached by paired count.
- In a fresh clone of `da127e0`, ran 3,360 explicitly synthetic item rows through analysis, release export, and GNU Make 4.4.1 reproduction using the project Python environment. The 17 generated PDF figure, LaTeX table and macro files matched the direct analysis output by SHA-256. Tectonic compiled both test manuscript PDFs. The test harness supplied a fixture plan only to analysis and export commands. The actual public core gate was unchanged.
- A separate preregistration dry run found that manifest preparation expected per-model evidence directories while staging passed the consolidated registry file. Staging now checks both inputs. A repeat produced a 240-cell local plan and carried complete blocks into the second quota window without cuts. No actual protocol was published or frozen.
- The active pilot built the pinned CUDA server and quantizer on Tesla T4 with driver 580.178.04. Its log recorded the archive SHA-256. Private cache publication awaits the downloadable notebook output.
