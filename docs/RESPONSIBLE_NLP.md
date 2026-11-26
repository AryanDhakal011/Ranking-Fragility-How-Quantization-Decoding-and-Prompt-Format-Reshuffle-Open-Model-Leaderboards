# Responsible NLP checklist draft

Mapped to the current [ARR form guidance](https://aclrollingreview.org/responsibleNLPresearch/). Review the selected venue’s live form before entering these answers.

| Item | Draft answer and supporting material |
| --- | --- |
| A1 Limitations | Yes. Limitations describes model and backend scope, benchmark subsets, prompt selection, parsing, contamination, and interval coverage. |
| A2 Risks | Yes. Responsible research discusses reliance on English multiple-choice results for deployment decisions, and the risk of releasing reproduced benchmark text. Add the final measured compute. |
| B1 Artifact attribution | Yes for the benchmarks, with benchmark papers cited in Experimental design. Add model-card and software references alongside the final revision table. |
| B2 Terms and licenses | Use the exact licenses in the final model and artifact tables. The release contains code and derived records under their documented licenses. Confirm benchmark-source terms before release. |
| B3 Intended use | The assets support reproduction of scoped measurements. See DATASHEET.md and Limitations. |
| B4 Identifying or offensive material | The study uses existing benchmark text and collects no new text from participants. No comprehensive text screening was performed. Public records use item IDs and parsed labels, and free-form generations remain private. |
| B5 Artifact documentation | Yes. DATASHEET.md and Experimental design describe the dataset domains, English coverage, split source, and record schema. |
| B6 Dataset statistics | Add the registered item counts, pilot counts, and retained outcome counts by benchmark after the audit. |
| C1 Infrastructure and budget | List model sizes, GPU, driver, backend and planned slots. Use the measured final GPU hours, including failed calibration. |
| C2 Setup | Experimental design and the registration describe roster selection, prompt and parsing setup, generation settings, and the disjoint pilot. |
| C3 Descriptive statistics | Results and coverage appendix report paired item intervals, denominators, undefined draws and diagnostic coverage. Fill after the core run. |
| C4 Software | List the pinned llama.cpp revision, Python lockfiles, registered parser, and analysis code. |
| D Human participants | Not applicable. No new human participants, annotators, or crowdsourced tasks were recruited. |
| E1 AI assistance | Yes. Use the author-approved disclosure below and the corresponding Responsible research paragraph. |

## Disclosure for author review

OpenAI Codex assisted with literature discovery, implementation and testing of evaluation and analysis software, private GPU job operation, simulations, and editing and drafting of the text. The human author must review the sources, design, code, results and claims, and approve the disclosure before submission.
