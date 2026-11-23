# Private GPU pilot runbook

1. Confirm Kaggle CLI authentication and the account's remaining GPU budget. In a private test notebook verify GPU and Internet are enabled.
2. Package the local Git repo with `git bundle create rankfrag.bundle --all`. Place the bundle in a private dataset. Inspect the bundle before uploading. The repo excludes local checkpoints, credentials, raw results and cache files.
3. Copy kernel-metadata.example.json to kernel-metadata.json, set the private Kaggle username and dataset source, and submit from the project environment with `kaggle kernels push -p kaggle`. Keep the metadata copy local. The same notebook can be uploaded in the notebook UI.
4. The notebook builds the pinned CUDA engine and runs representative F16 and Q4_K_M pilot cells on the same item IDs as local validation. Check GPU visibility, engine startup, fit in memory and row provenance before scaling.
5. Use `kaggle kernels status OWNER/NOTEBOOK` and `kaggle kernels output OWNER/NOTEBOOK -p .local/kaggle-output` to retrieve the private result bundle and logs. Verify provenance before merging shards. Keep removed jobs or conflicting records in quarantine.
6. Tune parallel slots and expand the pilot across representative precisions and models. Record throughput, CUDA/driver details and effective quota. Persist verified artifact datasets and a reusable build when possible. Choose the calibrated draft grid before freezing.

The notebook is prepared for the first authenticated test run. Persistent build/model caches and automated dataset-version merging are unfinished. The core campaign must use the final manifest, tagged analysis and verified artifact hashes.

On Windows, use an absolute native path from `Resolve-Path` for private dataset publication. The CLI uses the dataset directory name in its upload staging files. The notebook explicitly checks out `main` from the Git bundle, so the bundle need only export that ref.

`kaggle quota --format json` reports the account-specific remaining GPU time. Use the per-version reference for status and logs, for example `OWNER/NOTEBOOK/2`.

After the pilot output passes provenance and GPU offload checks, attach that completed notebook output as a private source for calibration. Run kaggle/restore_cuda_runtime.py with the mounted output path and a fresh writable destination. The helper verifies the copied runtime files and pinned engine commit. Prepend the destination to LD_LIBRARY_PATH before invoking the restored binaries. This reuse path awaits validation against the published pilot output under the private notebook.

For `notebook_cuda_parity.ipynb`, attach the private repository bundle and use the same T4 accelerator. The notebook builds in temporary storage and checks the regenerated GGUF hashes against the CPU registry. It runs the reserved Qwen3-1.7B T4 cells at one or four slots, including a fresh four-slot repeat, then tests paired T0 stopping for MMLU and ARC. Trace logging exposes layer placement. Each run requires full CUDA layer offload. Only the parity and stop-check archives go into Kaggle working output.

After registration, use `scripts/run_campaign_shard.py` inside the tagged checkout to run all registered prompts for one model on its registered GPU and slot count. Pass an artifact root containing the model's pinned GGUF checkpoints and a verified server binary. Set a deadline with `--max-minutes` and optionally select a single registered precision with `--quant`. To resume, restore the earlier `results/raw` shards before invoking it. The cell runner validates row provenance, skips completed keys, and requires a new startup log with full CUDA offload and an allocated GPU model buffer.
