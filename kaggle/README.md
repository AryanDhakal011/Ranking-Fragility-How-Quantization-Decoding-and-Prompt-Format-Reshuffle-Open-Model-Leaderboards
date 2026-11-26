# Private Kaggle campaign

Use `kaggle quota --format json` to confirm remaining GPU time. Keep the source dataset and every working notebook private. Keep local credentials, weight files, and benchmark text outside the source bundle.

## Calibration

The combined [v1.3 pilot notebook](notebook_pilot_v13.ipynb) uses the pinned CUDA build on Tesla T4. It regenerates all twenty GGUF artifacts from pinned model revisions, checks their hashes, runs five-model calibration and the paired stop trial, and packages a reusable CUDA runtime. Download the exact completed notebook version and run `scripts/audit_calibration_v12.py` on the outputs. Retain earlier pilot output separately for the legacy parity comparison.

## Public registration before core items

After the author enables the public repository in Zenodo, publish a GitHub Release tagged `prereg-v1`. Verify that the release-triggered Zenodo record is public and matches the tagged tree. Use `scripts/record_publication.py` for the verified receipt and commit its appended URLs and timestamps. The campaign worker enforces this gate.

## Core blocks

1. Bundle the `main` branch with its receipt and the registration tag using `git bundle create rankfrag.bundle main refs/tags/prereg-v1`. Upload it beside `rankfrag-job.json` in the private input dataset. The job specifies `model` and `max_minutes`.
2. Use `kaggle/stage_job.py` against the audited two-window schedule, attaching the verified private CUDA runtime dataset. Verify the private metadata and submit to the registered accelerator. Complete the seeded MMLU and ARC groups before HellaSwag. A job covers its scheduled templates for a single model and benchmark, with all four precisions on the same device and session.
3. Retrieve the exact completed version's archive. Use `scripts/monitor_campaign.py` on the merged shards and inspect the operational replay report. It binds a seeded 2% replay sample to each source cell by hash and compares predictions with the pilot repeat. Update STATUS.md with quota and shard counts. Use `--require-complete` when checking the core gate.
4. Resume from reviewed complete quantization blocks. Keep an interrupted block in quarantine and rerun all four precisions for that block. Preserve logs and report any cells left missing.

## Operator commands after Gate 2

From the repository root on Windows, with the verified quota-window and job numbers substituted:

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:PYTHONIOENCODING = 'utf-8'
$python = (Resolve-Path .venv/Scripts/python.exe).Path
$kaggle = (Resolve-Path .venv/Scripts/kaggle.exe).Path
& $kaggle quota --format json
& $python kaggle/stage_job.py --schedule results/calibration/registration-decisions.json --week 1 --job 1 --owner OWNER --runtime-dataset OWNER/rankfrag-v14-cuda-t4-cache --out .local/core-w1-01
& $kaggle datasets create -p (Resolve-Path .local/core-w1-01/dataset).Path
& $kaggle datasets status OWNER/rankfrag-core-w1-01-source
& $kaggle kernels push -p (Resolve-Path .local/core-w1-01/notebook).Path -t 10800 --accelerator NvidiaTeslaT4
& $kaggle kernels status OWNER/rankfrag-core-w1-01/1
& $kaggle kernels output OWNER/rankfrag-core-w1-01/1 -p .local/core-download/w1-01
& $python scripts/sync_campaign.py .local/core-download/w1-01/MODEL-ARCHIVE.zip
& $python scripts/monitor_campaign.py
& $kaggle quota --format json
```

Create a private dataset per scheduled job. Wait until its source is ready before pushing the notebook. The scheduled worker runs `scripts/run_campaign_shard.py --model MODEL --benchmark BENCHMARK --templates TEMPLATE ... --artifacts CHECKPOINT_ROOT --server SERVER --session-id SESSION_ID --max-minutes 150`. The notebook request allows 180 minutes, leaving 30 minutes for setup and output. It uses the archive from `kaggle/stage_runtime_cache.py` and preserves both item rows and replay evidence. Verify downloaded rows and sync complete blocks before proceeding.

## Calibration retry limits

The current combined pilot is the authorized calibration run. Start additional calibration only if Gate 1 fails. Cap retries at two and additional account GPU use at two hours in total. Keep a quota snapshot before and after each retry.

If the CUDA build fails, the pinned [llama.cpp b12631 asset list](https://github.com/ggml-org/llama.cpp/releases/expanded_assets/b12631) includes Ubuntu x64 CUDA 12.8 server and runtime archives. Check their release hashes and validate the exact commit, T4 load and full offload before using the result. The installed Kaggle driver and device still need a short runtime verification for this fallback. If the prebuilt native runtime fails, check a compatible CUDA wheel and record any engine or scoring change. If that route is incompatible, use the free backup environment only for diagnostic work or whole registered blocks after checking hardware parity and provenance.
