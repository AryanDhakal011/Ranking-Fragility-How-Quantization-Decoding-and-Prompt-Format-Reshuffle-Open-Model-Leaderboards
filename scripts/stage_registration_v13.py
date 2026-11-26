import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

from rankfrag.budget import allocate, available_hours, block_groups, block_minutes, budget_scope
from rankfrag.design import file_sha256

BENCHMARKS = ("mmlu", "arc", "hellaswag")
QUANTS = ("F16", "Q8_0", "Q4_K_M", "Q3_K_M")
TEMPLATES = ("T0", "T1", "T4", "T5")
FALLBACK = ["weighted_reversal", "tau", "regret"]


def main():
    parser = argparse.ArgumentParser(
        description="Stage the v1.3 estimation protocol from audited evidence."
    )
    parser.add_argument("audit", type=Path)
    parser.add_argument("feasibility", type=Path)
    parser.add_argument("repair", type=Path)
    parser.add_argument("--bias", type=Path, nargs="+", required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--synthetic-coverage", type=Path, required=True)
    parser.add_argument("--repeat-investigation", type=Path)
    parser.add_argument(
        "--gpu-hours",
        type=float,
        required=True,
        help="Current remaining quota, verified at staging",
    )
    parser.add_argument("--artifacts", type=Path, required=True, help="Tracked artifact registry")
    parser.add_argument(
        "--artifact-root", type=Path, required=True, help="Directory of per-model sanity records"
    )
    parser.add_argument("--next-gpu-hours", type=float, required=True)
    parser.add_argument(
        "--quota-reset", required=True, help="Timestamp shown on the Kaggle account"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--github-url")
    parser.add_argument("--zenodo-locator", help="Reserved DOI or stable Zenodo locator")
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text(encoding="utf-8-sig"))
    repair = json.loads(args.repair.read_text(encoding="utf-8-sig"))
    if not audit["repeat_passed"] and (
        not args.repeat_investigation
        or not args.repeat_investigation.read_text(encoding="utf-8").strip()
    ):
        raise RuntimeError("Document the single flash-attention, KV and batching review.")
    if repair["scenario"] != "offsetting" or repair["trials"] < 1000:
        raise ValueError("Record the completed, full-design BCa null challenge.")
    stop = audit["stop"]
    if stop["pairs"] != 1440:
        raise ValueError("The paired stop trial does not cover all planned pairs.")
    guarded = (
        stop["matching"] / stop["pairs"] >= 0.995
        and stop["guarded_truncations"] < stop["baseline_truncations"]
    )
    selected = "guarded_blank_line" if guarded else "none"
    if selected != stop["selected_rule"] or stop["cap"] != 64:
        raise ValueError("Stop decision and recorded pilot evidence disagree.")
    registry = json.loads(args.artifacts.read_text(encoding="utf-8"))["models"]
    models = list(registry)
    measured = audit["projected_inference_gpu_hours"]
    quotas = [args.gpu_hours, args.next_gpu_hours]
    sizes, cuts, estimate = budget_scope(measured, *quotas, models)
    minutes = block_minutes(measured, sizes, len(models))
    weeks, unassigned = allocate(block_groups(models, sizes, 20261122), minutes, quotas)
    if unassigned:
        raise ValueError("The proposed grid leaves unscheduled blocks across two quota windows.")
    bias = [
        json.loads(line)
        for path in args.bias
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if {"independent_context_noise", "offsetting_equal_reversals"} - {
        row["scenario"] for row in bias
    }:
        raise ValueError("Both the no-effect and the offsetting-reference checks are required.")
    design_rows = [
        json.loads(line)
        for line in args.feasibility.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    expected = {}
    for row in design_rows:
        if row["interval"] == 0.95 and row["model_specific_stress"] == 0:
            if row["benchmark"] in expected or row["n"] != sizes.get(row["benchmark"]):
                raise ValueError("Feasibility must use the exact planned item counts.")
            expected[row["benchmark"]] = row["expected_decisive_pairs"]
    if set(expected) != sizes.keys():
        raise ValueError("One aligned feasibility result is required for every benchmark.")

    primary = ["dprr"] if min(expected.values()) >= 4 else FALLBACK
    coverage = [
        json.loads(line)
        for line in args.coverage.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    stress = [
        json.loads(line)
        for line in args.synthetic_coverage.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    stress_cells = {
        (row["benchmark"], row["scenario"], row["metric"])
        for row in stress
        if row["trials"] >= 1000 and row["replicates"] == 2000
    }
    if any(
        (benchmark, scenario, metric) not in stress_cells
        for benchmark in BENCHMARKS
        for scenario in ("clear_margins", "near_ties")
        for metric in ("dprr", "weighted_reversal", "tau", "regret")
    ):
        raise ValueError("The two laptop coverage scenarios are required for each benchmark.")
    validated = {
        (row["benchmark"], row["metric"])
        for row in coverage
        if row.get("source") == "audited_pilot"
        and row.get("audit_sha256") == file_sha256(args.audit)
        and row["n"] == sizes.get(row["benchmark"])
        and row["trials"] >= 1000
        and row["replicates"] == 2000
    }
    if {(benchmark, metric) for benchmark in sizes for metric in primary} - validated:
        raise ValueError("Coverage must use the registered counts and at least 1,000 trials.")
    settings = {
        "backend": "cuda",
        "slots": 1,
        "gpu_name": "Tesla T4",
        "L_rule": "letter_token_ids_v1",
        "stop_rule": selected,
        "mc_generation_cap": stop["cap"],
    }
    design = {
        **settings,
        "decisiveness_interval": 0.95,
        "study_mode": "estimation",
        "primary_rank_estimands": primary,
        "budget_cuts": cuts,
        "replay_min_agreement": audit["parity"]["one_slot_repeat"]["agreement"],
        "minimum_block_minutes": minutes,
        "models": models,
        "benchmarks": {
            bench: {
                "n": sizes[bench],
                "quants": list(QUANTS),
                "templates": list(TEMPLATES),
            }
            for bench in sizes
        },
    }
    args.out.mkdir(parents=True, exist_ok=False)
    design_path = args.out / "design.yaml"
    design_path.write_text(yaml.safe_dump(design, sort_keys=False), encoding="utf-8")
    (args.out / "run_settings.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            "scripts/prepare_manifest.py",
            design_path,
            "--artifacts",
            args.artifact_root,
            "--out",
            args.out,
        ],
        check=True,
    )
    manifest_artifacts = json.loads((args.out / "artifacts.json").read_text(encoding="utf-8"))
    for model, record in registry.items():
        verified = manifest_artifacts["models"][model]["artifacts"]
        if any(
            verified[quant]["sha256"] != artifact["sha256"]
            for quant, artifact in record["artifacts"].items()
        ):
            raise ValueError(f"Staged artifact checksums differ from the registry for {model}.")
    report = {
        "study_mode": "estimation",
        "primary_rank_estimands": primary,
        "expected_decisive_pairs": expected,
        "settings": settings,
        "available_gpu_hours": available_hours(args.gpu_hours),
        "projected_next_window_hours": available_hours(args.next_gpu_hours),
        "quota_reset": args.quota_reset,
        "weekly_schedule": weeks,
        "estimated_gpu_hours_with_reserve": estimate,
        "budget_cuts": cuts,
        "evidence_sha256": {
            path.name: file_sha256(path)
            for path in (
                args.audit,
                args.feasibility,
                args.repair,
                args.coverage,
                args.synthetic_coverage,
                *args.bias,
            )
        },
    }
    (args.out / "registration_decisions.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    protocol = Path("prereg/DRAFT.md").read_text(encoding="utf-8")
    protocol = protocol.replace(
        "# Draft registration", "# Ranking Fragility preregistration v1.3", 1
    )
    protocol = "\n".join(
        line
        for line in protocol.splitlines()
        if not line.startswith("This v1.3 protocol draft precedes calibration sign-off.")
    ).replace(" No registration tag exists yet.", "")
    details = [
        "## Locked decisions and audit record",
        "",
        "The primary rank estimands are " + ", ".join(primary) + ".",
        "Expected decisive reference pairs at the registered item counts are "
        + ", ".join(f"{bench} {expected[bench]:.2f}" for bench in sizes)
        + ".",
        (
            f"The audited {stop['pairs']} stop pairs retained both parsed predictions on "
            f"{stop['matching']} items. The guarded arm had {stop['guarded_truncations']} cap hits "
            f"and the no-stop arm had {stop['baseline_truncations']}. "
            f"The selected policy is `{selected}` with a {stop['cap']}-token cap."
        ),
        "One-slot GPU repeat agreement by scoring rule is "
        + ", ".join(
            f"{scoring} {value:.1%}"
            for scoring, value in audit.get("parity", {})
            .get("one_slot_repeat", {})
            .get("agreement", {})
            .items()
        )
        + ".",
        (
            f"The conservative inference estimate including the 25% reserve is "
            f"{estimate:.2f} GPU hours. "
            f"Available quota after the safety margin is {available_hours(args.gpu_hours):.2f} "
            f"hours before {args.quota_reset}. Use the next quota window for the remaining "
            "whole blocks before reducing the design."
        ),
        "",
        "## Frozen files",
        "",
        (
            "The manifest identifies every cell, model revision and GGUF SHA-256. The artifact "
            "registry provides the full checkpoint list. The frozen plan binds the manifest and "
            "the ordered core item IDs by SHA-256. Published supporting evidence includes the "
            "calibration and inference validation records."
        ),
        "",
        "## Public timestamp",
        "",
        f"GitHub repository: {args.github_url or '[Author repository URL pending]'}",
        f"Zenodo archive: {args.zenodo_locator or '[Reserved locator pending]'}",
        "Registration tag: `prereg-v1`. Record both verified timestamps in the public receipt.",
    ]
    (args.out / "PREREGISTRATION.md").write_text(
        protocol + "\n\n" + "\n".join(details) + "\n", encoding="utf-8"
    )
    print("Staged estimation decisions. GitHub and Zenodo publication remain separate steps.")


if __name__ == "__main__":
    main()
