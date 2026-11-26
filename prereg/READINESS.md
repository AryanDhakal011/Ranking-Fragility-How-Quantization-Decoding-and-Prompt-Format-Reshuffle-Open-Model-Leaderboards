# Preregistration release checklist

The design, estimands, exclusions, seeds and robustness analyses are in [DRAFT.md](DRAFT.md). The five model revisions and twenty GGUF checksums are in [the artifact registry](../configs/artifacts.json). The ordered, disjoint pilot and core item lists are in [data/subsets](../data/subsets). Prompt templates, the one-token scoring rule and generation parsers are frozen with the source. The estimates condition on this roster, these subsets, four precision formats, the fixed template set and one GPU backend.

## Audit fields to resolve

| Field | Rule |
| --- | --- |
| Stop and cap | Require both parsers to agree on 99.5% of the 1,440 pilot pairs with fewer truncations. Otherwise keep no stop and the larger cap. |
| Fixed runtime and repeat | One GPU slot is selected. Record runtime audit and the 98% repeat check, with the single permitted settings investigation if it fails. |
| Item counts and quota | Preserve the full paired design across the current and next quota windows first. Apply ordered cuts only if that schedule is infeasible. |
| Rank estimand role | At least four expected decisive pairs for every included benchmark keeps DPRR primary. Otherwise use weighted reversal, tau and regret. |
| Validation evidence | Attach pilot-fitted coverage alongside the completed null-bias and synthetic coverage records. Preserve approximate labels for coverage outside 92–98%. |

## Prepare the single freeze commit

Run `scripts/audit_calibration_v12.py`, `scripts/simulate_decisiveness.py` and `scripts/check_interval_coverage_v13.py` on the verified private output. Stage the plan with `scripts/stage_registration_v13.py`. Pass the tracked artifact registry and the directory containing the local model sanity records. Pass the current account quota, projected next allocation and observed reset timestamp. Verify dependencies and do a clean test run.

Install the staged `PREREGISTRATION.md` and `frozen_plan.json` in this directory and the staged `manifest.csv` and `run_settings.yaml` under `configs/`. Compare the staged artifact checksums to the tracked roster. Copy the audited aggregate JSON, the decisive-pair and interval reports, and the account quota snapshot into `results/calibration/`. Write the decisions in `docs/DECISIONS.md`. Keep raw prompt generations in private storage. Include the final schedule in the freeze evidence.

## Publish and open the gate

The author creates the public GitHub repository and enables it in Zenodo first. Push the signed-off branch and release tag, then create the GitHub Release for `prereg-v1`. Verify the Zenodo record against the release and the exact tagged tree. Use `scripts/record_publication.py` to create the receipt and append the public URLs, DOI and timestamps. Commit and push the receipt. The private core worker must independently pass the gate before evaluating any core items.
