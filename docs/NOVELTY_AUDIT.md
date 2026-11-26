# Novelty audit

Search date 2026-11-22. Scope covers small open-weight LLM comparisons across GGUF quantization, prompt templates and answer-scoring methods. The overlap columns refer to the handoff's five proposed contributions. P means partial overlap and an em dash means no overlap identified. Findings are bounded by the sources retrieved.

| Primary source | What overlaps and where the design differs | C1 | C2 | C3 | C4 | C5 |
| --- | --- | --- | --- | --- | --- | --- |
| [Alzahrani et al., ACL 2024](https://aclanthology.org/2024.acl-long.744/) | Shows leaderboard reordering under question, choice-order and answer-selection changes. Direct rank-level precedent. Precision is outside its tested perturbation set. | P | — | — | P | — |
| [Hua et al., EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1006/) | Shows that likelihood-style scoring and rigid extraction affect apparent prompt sensitivity and model rank correlations. Quantization is outside the design. | P | — | — | P | — |
| [Romanou et al., Brittlebench, 2026 preprint](https://arxiv.org/abs/2603.13285) | Measures model rank changes and decomposes task- versus prompt-induced variability for frontier models. The proposed split is over model-by-deployment-condition effects in a crossed precision grid. | P | — | P | — | — |
| [Neuhof and Benjamini, 2026 preprint](https://arxiv.org/abs/2607.16259) | Uses directional paired tests to construct rank confidence intervals in MMLU and finds material subject variability. This is prior art for uncertainty-aware ranks. The reference-to-deployment reversal and regret estimands differ. | — | P | — | — | — |
| [Zhuang, Li and Fan, 2026 preprint](https://arxiv.org/abs/2605.28873) | Develops a paired minimum-detectable-effect planning bound. The empirical pilot is unpaired and compares NF4/FP16 score shifts with a separate prompt study. It motivates cautious feasibility claims. | P | P | — | — | — |
| [Singh, 2026 preprint](https://arxiv.org/abs/2608.15046) | Paired audit and prospective margin for compression equivalence. Its calibration experiment reverses the order of compression methods at fixed bit width. The comparison unit differs here. | P | P | — | — | — |
| [Barhate et al., IJERT 2026, Resilio](https://www.ijert.org/behavioral-stability-of-quantized-large-language-models-under-prompt-drift-the-resilio-evaluation-framework-ijertv15is042474) | Crosses prompt drift and quantization using behavioral stability outcomes. Uses BitsAndBytes and does not center model rank reversal or a scoring-method comparison. | P | — | — | — | — |
| [Movva and Loke, GroundLM 2026](https://aclanthology.org/2026.groundlm-1.16/) | Crosses seven GGUF precisions, three prompts and two small models with a paired analysis of grounding. This is a direct quantization-by-prompt precedent, with a different task and outcome. | P | P | — | P | — |
| [Quantization Breaks the Format, EMNLP Industry 2026](https://aclanthology.org/2026.emnlp-industry.37/) | Crosses compression and chat format with alternative safety outcome metrics and tests a deployment probe. The measured outcomes are refusal and safety behavior. | P | — | — | P | P |
| [Sclar et al., ICLR 2024](https://arxiv.org/abs/2310.11324) | Evaluates sensitivity to meaning-preserving changes in prompt formatting. Tests few-shot formatting instead of a deployment precision and scoring grid. | P | — | — | — | — |
| [Mizrahi et al., 2024](https://arxiv.org/abs/2401.00595) | Evaluates models over multiple prompt variants and documents ranking implications. This establishes multi-prompt evaluation as prior art. | P | — | — | — | P |
| [Efficient Multi-Prompt Evaluation, NeurIPS 2024](https://proceedings.nips.cc/paper_files/paper/2024/hash/28236482f64a72eec43706b6f3a6c511-Abstract-Conference.html) | Estimates a distribution over prompt variants under a reduced evaluation budget. The proposed curve instead measures model-rank recovery across deployment configurations. | — | — | — | — | P |
| [Li et al., 2024](https://arxiv.org/abs/2402.18158) and [Jin et al., 2024](https://arxiv.org/abs/2402.16775) | Broad evaluations of quantization methods and model capabilities. Establish evaluation of quantized instruction-tuned models as prior art. | P | — | — | — | — |

## Gate decision

No screened source fully covers the proposed joint small-model GGUF design with a scoring factor and rank-level outcomes. No two contributions were found to be fully covered. Proceed with a narrowly positioned measurement study. Treat multi-prompt evaluation, rank uncertainty, variance decomposition, quantization-by-prompt effects, and answer-scoring artifacts as established foundations. The possible contribution is their combination in a fixed deployment setting, the specific paired reversal and regret estimands, and any supported out-of-benchmark probe result. Re-run the audit before submission.

## November 26, 2026 refresh

The closest lead is Parupudi's paired evaluation-harness grid. It crosses prompt, option-order and scoring changes on MMLU, ARC and HellaSwag, with an additional benchmark, and documents model-rank and winner changes. The weights stay fixed. Claims about first observing rank or winner changes from prompt and scoring variation would overlap this work. Position this study around self-quantized small GGUF checkpoints, matched scoring references, leaderboard-choice regret, and measured execution variability in the same evaluation protocol. [Parupudi, 2026](https://arxiv.org/abs/2608.21382)

Sarkar follows rank uncertainty in a different task using a cluster bootstrap over prompts. Du et al. measure prompt-rank uncertainty across item subsets and seeds. An adjacent embedding study documents leaderboard instability under prompt variation. Treat prompt-dependent ranking and uncertainty as established concerns. [Sarkar, 2026](https://arxiv.org/abs/2609.30074) · [Du et al., 2026](https://arxiv.org/abs/2606.24381) · [Kostiuk and Enevoldsen, 2026](https://aclanthology.org/2026.findings-emnlp.919/)

Queries combined GGUF, quantization, evaluation harness, prompt format, answer extraction, rank reversal, and regret. Search covered arXiv, ACL Anthology and OpenReview, plus web-indexed Semantic Scholar discovery. Retrieved work was checked on its author or publisher page. The search identified a closer neighboring study and narrowed the manuscript; the final review remains due just before submission.

## Search log

Web search queries included the indexes by name and targeted site searches. Google Scholar and Semantic Scholar discovery here used web-indexed searches. Neither service provided a comprehensive catalog export.

1. arXiv small language models quantization GGUF prompt sensitivity ranking reversal leaderboard scoring
2. arXiv joint evaluation quantization prompt templates score rank small LLM llama.cpp
3. arXiv 2603.13285 Brittlebench 2509.01790 Flaw Artifact
4. arXiv 2605.28873 quantization paired MDE 2608.15046 certifying compressed
5. ACL Anthology prompt sensitivity evaluation format compliance rankings
6. ACL Anthology leaderboard rank stability model pair bootstrap
7. ACL Anthology quantization LLM evaluation prompt format GGUF
8. ACL Anthology answer extraction heuristics scoring rank language models
9. OpenReview rank stability prompt perturbations quantized models
10. OpenReview evaluating prompts multiple-choice ranking Sclar Mizrahi
11. OpenReview leaderboard model ranking paired bootstrap language models
12. OpenReview quantized language models benchmark scoring comparison
13. Semantic Scholar small quantized models ranking stability prompt drift
14. Semantic Scholar ranking reversal model benchmark uncertainty paired bootstrap
15. Semantic Scholar LLM answer extraction prompt sensitivity quantization scoring
16. Behavioral Stability of Quantized LLMs Under Prompt Drift Resilio Zenodo
17. Google Scholar rank reversal benchmark measurement small quantized LLMs
18. Google Scholar language model leaderboard ranking confidence regret
19. Google Scholar multi prompt quantization answer scoring robustness
20. Google Scholar LLM evaluation meaningful confidence intervals rank instability
21. quantization LLM leaderboard rank reversals generative likelihood multiple choice 2026
22. GGUF llama.cpp K quantization small models ranking benchmarks evaluation
23. predicting model rank reversals cheap probe prompt leaderboard LLM
24. configuration budget multi prompt language models ranking stability
25. LLM evaluation paired bootstrap ranking confidence intervals reliable benchmark item sampling
26. quantized LLM rank stability prompt template constrained decoding study
27. model leaderboard ranking variance decomposition model prompt interaction factorial
28. site:openreview.net Efficient multi-prompt evaluation LLMs few prompts
29. site:semanticscholar.org When Benchmarks are Targets
30. site:scholar.google.com leaderboard evaluation prompt rank quantization

## Numerical reproducibility follow-up

Checked 2026-11-23 after observing a slot-count effect in CPU calibration.

- [Yuan et al., NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/hash/f80094a824ba5912d4a2de169c404a40-Abstract-Conference.html) evaluate the sensitivity of greedy outputs to batch size, GPU hardware and arithmetic precision. Numerical reproducibility is established prior art. Our batching checks characterize the execution conditions for the rank experiment.
- [Pape, Evertz and Schönherr, 2026 preprint](https://arxiv.org/abs/2605.19537) hold model, decoding and hardware fixed and compare multiple inference backends. Their examples include llama.cpp. We identify the engine and batch policy for the precision, prompt and scoring grid.
