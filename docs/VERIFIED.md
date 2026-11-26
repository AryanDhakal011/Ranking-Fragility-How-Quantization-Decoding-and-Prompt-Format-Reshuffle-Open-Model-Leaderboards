# Verification record

## November 26, 2026

- Opened the primary landing pages of all 16 entries already in `paper/refs.bib`. Matched titles and author records across arXiv, ACL Anthology and NeurIPS. Added and verified the closer harness-grid preprint. [Parupudi, 2026](https://arxiv.org/abs/2608.21382)
- Re-ran the novelty search and narrowed the related-work framing to the quantization, reference and regret design. Venue routes were checked against the organizers' published dates and instructions. [EACL SRW](https://2027.eacl.org/calls/srw/) · [NAACL SRW](https://2027.naacl.org/calls/srw/) · [Responsible NLP guidance](https://aclrollingreview.org/responsibleNLPresearch/)
- The authenticated Kaggle account reported the next GPU quota reset at 00:00 UTC on November 28, 2026. See STATUS.md for the Nepal-time conversion and the quota reading.

Checked 2026-11-22.

- HF repository metadata and revisions for the nine model candidates and substitutes are recorded in configs/models.yaml. Llama and Gemma API metadata showed manual gating. No HF credentials were present. Architecture registration in the pinned converter is source evidence, while successful artifact conversion must be logged per model. [llama.cpp pinned source](https://github.com/ggml-org/llama.cpp/tree/e300919cc704ddde3a8a8346a8714f57eeeee71b)
- Four benchmark sources were loaded at the pinned revisions. MMLU and GSM8K report MIT and ARC reports CC BY-SA 4.0. The HF HellaSwag repository API did not declare a license in its card metadata. Verify governing upstream terms before distributing any derived output that could reproduce dataset text. [MMLU](https://huggingface.co/datasets/cais/mmlu) · [ARC](https://huggingface.co/datasets/allenai/ai2_arc) · [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag) · [GSM8K](https://huggingface.co/datasets/openai/gsm8k)
- Windows Python 3.13.5 and Git 2.47.1 installed. CMake and NVIDIA tools absent from PATH. Intel Arc and approximately 16 GB RAM detected. The Windows CPU server identified b12631 and commit e300919cc at runtime. [Release](https://github.com/ggml-org/llama.cpp/releases/tag/b12631)
- The Kaggle documentation pages did not expose an authoritative account-specific quota to this session. Weekly GPU allocation, session and output limits remain unverified. The planned 18-hour budget is a study cap, subject to calibration and available account quota. [Kaggle notebook documentation](https://www.kaggle.com/docs/notebooks)
- arXiv first submissions and entry into a new category can require endorsement. Institutional email may expedite account endorsement. [Endorsement help](https://info.arxiv.org/help/endorsement.html)
