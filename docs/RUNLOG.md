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
