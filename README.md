# Ranking Fragility

A research project on whether small language-model comparisons survive changes in deployment precision, prompt format and answer scoring. See [current status](STATUS.md), [literature audit](docs/NOVELTY_AUDIT.md), [calibration record](docs/CALIBRATION.md), [registration draft](prereg/DRAFT.md), and [manuscript source](paper/main.tex).

The repository contains benchmark subset builders, prompt and answer parsers, private Kaggle workers, analysis and release tooling. Start with [setup](docs/SETUP.md). Local validation covers the five-model, 20-checkpoint roster and synthetic planted effects.

The main campaign requires a matching public GitHub tag and published Zenodo snapshot. See the [author checklist](HUMAN_TODO.md) for publication account actions. The protocol drafts use placeholders for pending empirical results.

After analysis, regenerate the paper figure and macros with `python scripts/make_paper_assets.py --processed results/processed`. This command uses the processed estimates and the audited calibration summaries under `results/calibration`.
