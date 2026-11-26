# Local setup and compute

Use PowerShell from the research repo. The tested host uses Python 3.13 and a project virtual environment.

```powershell
uv venv --python 3.13 .venv
uv pip sync --python .venv/Scripts/python.exe requirements.lock
$env:PYTHONPATH = 'src'
$env:HF_HOME = Join-Path (Get-Location) '.local/hf'
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe scripts/prepare_subsets.py mmlu arc hellaswag gsm8k
```

Use the Windows CPU archive from [llama.cpp b12631](https://github.com/ggml-org/llama.cpp/releases/tag/b12631). Unpack it to .local/llama-cpu. The executable must report commit e300919cc. Optional Windows source builds use CMake and Visual Studio Build Tools with the Desktop development with C++ workload. The prebuilt validation path avoids installing those system packages on this machine.

For a pinned CPU smoke artifact, download [Qwen2.5 0.5B Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf) to .local/smoke/qwen-smoke.gguf.

```powershell
.venv/Scripts/python.exe scripts/smoke_cpu.py --server .local/llama-cpu/llama-server.exe --gguf .local/smoke/qwen-smoke.gguf
```

Use kaggle/build_llama.sh from a private Kaggle GPU notebook to build the identical source commit with CUDA. Read HUMAN_TODO.md for the required account setup and verify the session quota before calibration. The authenticated Kaggle workflow has reproduced the pinned runtime and checkpoints and recorded full CUDA offload. Check the latest audit and remaining quota before requesting a new session.

In a fresh Windows clone, set `git config --local core.autocrlf input` and `$env:PYTHONUTF8 = "1"` before verifying the Zenodo archive. This preserves the tagged newline bytes for archive comparison and reads the registered protocol as UTF-8. [Evidence checksums](EVIDENCE_HASHES.md)
