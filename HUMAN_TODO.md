# Author checklist

## Accounts and credentials

- [ ] Create or sign in to [Kaggle](https://www.kaggle.com/), complete phone verification, and open [Settings](https://www.kaggle.com/settings). In PowerShell from this repo, run `.venv\Scripts\kaggle.exe auth login` and finish browser sign-in, or generate an API credential using the option the account shows. For a legacy JSON credential, store it at `C:\Users\aryan\.kaggle\kaggle.json`. For a modern token, use Kaggle's local credential setup or the `KAGGLE_API_TOKEN` environment variable. Share the available GPU quota or record it in STATUS.md. Keep the credential local.
- [ ] Create a [Hugging Face read token](https://huggingface.co/settings/tokens) and set `HF_TOKEN` in the project's ignored `.env` if using gated checkpoints. Request access from the [Llama](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) and [Gemma](https://huggingface.co/google/gemma-3-4b-it) model pages. For gated downloads in Kaggle, add the same token to the private notebook's Secrets panel. Ungated candidates can be prepared in the interim.
- [ ] Optional extractor audit. Set `JUDGE_API_KEY` and `JUDGE_PROVIDER` in the ignored `.env` if using a verified zero-cost provider.
- [ ] Prepare [GitHub](https://github.com/) and [Zenodo](https://zenodo.org/) accounts for the eventual archive.
- [ ] Create or verify the [arXiv account](https://arxiv.org/). Start cs.CL [endorsement](https://info.arxiv.org/help/endorsement.html) early if required.

## Local setup

- [x] Python and Git installed. Verified a pinned prebuilt CPU engine and sufficient local disk.
- [ ] C/C++ toolchain and CMake if a Windows source build proves necessary. The current CPU smoke path uses a prebuilt release.
- [ ] Choose local LaTeX or Overleaf only if needed to review the manuscript source.

## Author-only decisions

- [ ] Confirm authorship, affiliations and acknowledgments.
- [ ] Read the manuscript and defense pack and own every claim.
- [ ] Confirm the target venue's current AI-assistance policy, approve the disclosure, approve the public data and code release, and approve and submit the manuscript.
