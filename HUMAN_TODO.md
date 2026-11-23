# Author checklist

## Accounts and credentials

- [x] Kaggle account signed in and phone verified. Local CLI authentication and private GPU submission verified. The account reported a 30-hour GPU allocation.
- [ ] Create a [Hugging Face read token](https://huggingface.co/settings/tokens) and set `HF_TOKEN` in the project's ignored `.env` if using gated checkpoints. Request access from the [Llama](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) and [Gemma](https://huggingface.co/google/gemma-3-4b-it) model pages. For gated downloads in Kaggle, add the same token to the private notebook's Secrets panel. Ungated candidates can be prepared in the interim.
- [ ] Optional extractor audit. Set `JUDGE_API_KEY` and `JUDGE_PROVIDER` in the ignored `.env` if using a verified zero-cost provider.
- [ ] Create a public GitHub repository for the preregistration and send its URL. Create a Zenodo account using GitHub sign-in. An OSF account is optional.
- [ ] Start the [arXiv cs.CL endorsement request](https://info.arxiv.org/help/endorsement.html) now if required.

## Local setup

- [x] Python and Git installed. Verified a pinned prebuilt CPU engine and sufficient local disk.
- [ ] C/C++ toolchain and CMake if a Windows source build proves necessary. The current CPU smoke path uses a prebuilt release.
- [ ] Choose local LaTeX or Overleaf only if needed to review the manuscript source.

## Author-only decisions

- [ ] Confirm authorship, affiliations and acknowledgments.
- [ ] Before submission, read the complete manuscript and Defense Pack and approve the AI-assistance disclosure.
- [ ] Confirm the target venue's current AI-assistance policy, approve the disclosure, approve the public data and code release, and approve and submit the manuscript.
