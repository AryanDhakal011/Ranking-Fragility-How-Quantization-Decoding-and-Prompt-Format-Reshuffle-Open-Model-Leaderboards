"""Supply a local fixture to the real reproduction commands without opening the core gate."""

import json
import runpy
import sys
from itertools import product
from pathlib import Path

from rankfrag import design
from rankfrag.runner import key_for
from rankfrag.server import LLAMA_COMMIT

ROOT = Path(".synthetic")
BENCHMARKS = ("mmlu", "arc", "hellaswag")
QUANTS = ("F16", "Q8_0", "Q4_K_M", "Q3_K_M")
TEMPLATES = ("T0", "T1", "T4", "T5")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def build():
    if ROOT.exists():
        raise FileExistsError("Build the fixture in a fresh disposable clone.")
    roster = json.loads(Path("configs/artifacts.json").read_text(encoding="utf-8"))["models"]
    plan = {
        "benchmarks": {},
        "slots": 1,
        "gpu_name": "synthetic",
        "stop_rule": "none",
        "mc_generation_cap": 64,
        "study_mode": "estimation",
        "primary_rank_estimands": ["weighted_reversal", "tau", "regret"],
        "L_rule": "letter_token_ids_v1",
        "hardware_blocking": True,
        "decisiveness_interval": 0.95,
        "bootstrap_replicates": 100,
        "seed": 20261122,
    }
    manifest = []
    for benchmark in BENCHMARKS:
        ids = [f"{benchmark}:synthetic:{i}" for i in range(14)]
        subset = Path(f"data/subsets/{benchmark}_core.json")
        write(subset, {"partition": "core", "item_ids": ids})
        plan["benchmarks"][benchmark] = {"n": len(ids), "subset_sha256": design.file_sha256(subset)}
        for (i, model), (q, quant), (t, template) in product(
            enumerate(roster), enumerate(QUANTS), enumerate(TEMPLATES)
        ):
            revision = roster[model]["revision"]
            digest = roster[model]["artifacts"][quant]["sha256"]
            cell = {
                "model": model,
                "benchmark": benchmark,
                "quant": quant,
                "template": template,
                "revision": revision,
                "gguf_sha256": digest,
            }
            manifest.append(cell)
            rows = []
            for index, item in enumerate(ids):
                hits = 3 + ((2 * i + 3 * q + t * (i + 1)) % 10)
                correct = ((index * 3 + i) % len(ids)) < hits
                choice = "A" if correct else "B"
                parsed = None if (index + i + q + t) % 17 == 16 else choice
                rows.append(
                    {
                        "key": key_for(model, quant, template, benchmark, item, "greedy", None),
                        "model_id": model,
                        "model_revision": revision,
                        "benchmark": benchmark,
                        "quant": quant,
                        "template": template,
                        "item_id": item,
                        "arm": "greedy",
                        "seed": None,
                        "gold": "A",
                        "L_pred": choice,
                        "L_correct": correct,
                        "strict_pred": parsed,
                        "strict_correct": parsed == "A",
                        "lenient_pred": choice,
                        "lenient_correct": correct,
                        "gen_text": choice,
                        "truncated": False,
                        "slots": 1,
                        "backend": "cuda",
                        "llamacpp_commit": LLAMA_COMMIT,
                        "stop_rule": "none",
                        "mc_generation_cap": 64,
                        "L_rule": "letter_token_ids_v1",
                        "gpu_name": "synthetic",
                        "session_id": "synthetic",
                        "gpu_driver": "synthetic",
                        "gguf_sha256": digest,
                    }
                )
            path = ROOT / "raw" / model / quant / benchmark / f"{template}__greedy.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    write(ROOT / "gate.json", {"synthetic": True, "plan": plan, "manifest": manifest})
    write(Path("prereg/frozen_plan.json"), plan)
    agreement = {method: 1.0 for method in ("L_pred", "strict_pred", "lenient_pred")}
    write(
        Path("results/calibration/audit-v13.json"),
        {"parity": {"one_slot_repeat": {"agreement": agreement}}},
    )
    # This line exercises rendering. It is fixture metadata and carries no study evidence.
    Path("results/calibration/interval-coverage-v13.jsonl").write_text(
        json.dumps(
            {
                "benchmark": "mmlu",
                "metric": "tau",
                "coverage_given_defined": 0.95,
                "coverage_all_trials": 0.95,
                "undefined_draw_fraction": 0,
            }
        )
        + "\n",
        encoding="utf-8",
    )


def run(path, arguments):
    allowed = {"run_analysis.py", "export_release.py", "make_paper_assets.py"}
    entry = Path(path)
    if entry.parent != Path("scripts") or entry.name not in allowed:
        raise ValueError("This fixture is limited to the analysis, release and paper commands.")
    gate = json.loads((ROOT / "gate.json").read_text(encoding="utf-8"))
    if gate["synthetic"] is not True or any(
        ":synthetic:" not in item
        for bench in gate["plan"]["benchmarks"]
        for item in design.read_subset(bench, "core")
    ):
        raise ValueError("The reproduction fixture requires explicitly synthetic item IDs.")
    design.check_freeze = lambda: (gate["plan"], gate["manifest"])
    sys.path.insert(0, str(entry.parent.resolve()))
    sys.argv = [path, *arguments]
    runpy.run_path(path, run_name="__main__")


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
    elif sys.argv[1:2] == ["run"]:
        run(sys.argv[2], sys.argv[3:])
    else:
        raise SystemExit("Use: fixture_reproduce.py build | run scripts/COMMAND [ARGUMENTS]")
