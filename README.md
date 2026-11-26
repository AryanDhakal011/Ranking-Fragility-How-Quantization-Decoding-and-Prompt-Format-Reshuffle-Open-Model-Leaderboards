# Ranking Fragility

This paired estimation study measures rank changes among five open-weight models across GGUF precision, prompt template, and answer scoring. See [study status](STATUS.md), [calibration](docs/CALIBRATION.md), and the [preregistered protocol](prereg/PREREGISTRATION.md).

Leaderboards usually describe one evaluation configuration. A deployment can change quantization, prompts, and how generated answers are scored. The study estimates how often those choices change model comparisons and what happens when a practitioner keeps the reference winner.

## Quickstart

Create a Python 3.13 environment, synchronize [requirements.lock](requirements.lock), and run `make test`. The [setup guide](docs/SETUP.md) describes how to rebuild benchmark item lists and GGUF artifacts from their original sources.

Once results are archived, unpack the release as `release/` alongside this README. Run `make reproduce` from a clone that includes the public preregistration tag. This reads the per-item parsed results, checks their provenance against the registered design, and regenerates analysis tables, figures and manuscript macros in `reproduced/`. Use `RELEASE=/path/to/release` to select another release directory.

The public release will contain item IDs and parsed per-item outputs. Free-text generations, checkpoint weights and benchmark question text remain private. Code is available under the [MIT license](LICENSE). The derived results will carry [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Registration and publication

The core runner requires a public GitHub release tagged `prereg-v1` and the corresponding verified Zenodo archive. [HUMAN_TODO.md](HUMAN_TODO.md) lists the author account steps. The manuscript draft uses placeholders for results that depend on the core evaluation.
