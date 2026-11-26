# Private Kaggle campaign

Use `kaggle quota --format json` to confirm remaining GPU time. Keep the source dataset and every working notebook private. Keep local credentials, weight files, and benchmark text outside the source bundle.

## Calibration

The combined [v1.3 pilot notebook](notebook_pilot_v13.ipynb) uses the pinned CUDA build on Tesla T4. It regenerates all twenty GGUF artifacts from pinned model revisions, checks their hashes, runs five-model calibration and the paired stop trial, and packages a reusable CUDA runtime. Download the exact completed notebook version and run `scripts/audit_calibration_v12.py` on the outputs. Retain earlier pilot output separately for the legacy parity comparison.

## Public registration before core items

After the author enables the public repository in Zenodo, publish a GitHub Release tagged `prereg-v1`. Verify that the release-triggered Zenodo record is public and matches the tagged tree. Use `scripts/record_publication.py` for the verified receipt and commit its appended URLs and timestamps. The campaign worker enforces this gate.

## Core blocks

1. Bundle the `main` branch with its receipt and the registration tag using `git bundle create rankfrag.bundle main refs/tags/prereg-v1`. Upload it beside `rankfrag-job.json` in the private input dataset. The job specifies `model` and `max_minutes`.
2. Use `kaggle/stage_core_notebook.py` with the private v1.3 pilot runtime as the notebook source. Verify the private metadata and submit to the registered accelerator. Model sessions follow seeded order. Within each model, the launcher executes the pre-shuffled blocks across all four precisions on the same device and session, using one GPU slot.
3. Retrieve the exact completed version's archive. Use `scripts/monitor_campaign.py` on the merged shards and inspect the operational replay report. It binds a seeded 2% replay sample to each source cell by hash and compares predictions with the pilot repeat. Update STATUS.md with quota and shard counts. Use `--require-complete` when checking the core gate.
4. Resume from reviewed complete quantization blocks. Keep an interrupted block in quarantine and rerun all four precisions for that block. Preserve logs and report any cells left missing.
