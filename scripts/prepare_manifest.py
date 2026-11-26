import argparse
import csv
import json
import re
from itertools import product
from pathlib import Path

import yaml

from rankfrag.design import file_sha256, read_subset
from rankfrag.server import LLAMA_COMMIT

parser = argparse.ArgumentParser(description="Stage a draft campaign manifest after calibration.")
parser.add_argument(
    "design", type=Path, help="YAML selecting the calibrated model and benchmark grid"
)
parser.add_argument(
    "--artifacts", type=Path, required=True, help="Verified per-model artifact root"
)
parser.add_argument("--out", type=Path, default=Path(".local/freeze-staging"))
args = parser.parse_args()
design = yaml.safe_load(args.design.read_text(encoding="utf-8"))
t0_stop = design.get("t0_stop_at_blank_line", False)
if type(t0_stop) is not bool:
    raise ValueError("t0_stop_at_blank_line must be a YAML boolean.")
registry = yaml.safe_load(Path("configs/models.yaml").read_text(encoding="utf-8"))
models = {model["id"]: model for model in registry["candidates"] + registry["substitutes"]}
if len(design["models"]) != 5 or len(set(design["models"])) != 5:
    parser.error("Select five unique registered model IDs for the confirmatory roster.")
if len({models[model]["family"] for model in design["models"]}) < 3:
    parser.error("Select models from at least three families.")
if set(design["benchmarks"]) != {"mmlu", "arc", "hellaswag"} and not (
    set(design["benchmarks"]) == {"mmlu", "arc"} and design.get("budget_cuts")
):
    parser.error("Use the three planned benchmarks, or document the Tier 1 budget fallback.")
if design["slots"] < 1 or not design["gpu_name"].strip():
    parser.error("Record the calibrated GPU and slot count.")

args.out.mkdir(parents=True, exist_ok=True)
rows = []
model_records = {}
subsets = {}
for benchmark, selection in design["benchmarks"].items():
    if set(selection["quants"]) != {"F16", "Q8_0", "Q4_K_M", "Q3_K_M"} or set(
        selection["templates"]
    ) != {"T0", "T1", "T4", "T5"}:
        parser.error(f"Use all four registered precisions and templates for {benchmark}.")
    context = list(product(selection["quants"], selection["templates"]))
    if len(context) != len(set(context)):
        parser.error(f"Duplicate quantization or template level for {benchmark}")
    if benchmark in {"mmlu", "arc"} and not {
        ("F16", "T0"),
        ("Q4_K_M", "T1"),
        ("Q4_K_M", "T4"),
    }.issubset(context):
        parser.error(f"{benchmark} is missing the reference or probe contexts")
    path = Path(f"data/subsets/{benchmark}_core.json")
    read_subset(benchmark, "core", prefix=selection["n"])
    subsets[benchmark] = {"n": selection["n"], "subset_sha256": file_sha256(path)}
    for model_id in design["models"]:
        if model_id not in model_records:
            file = args.artifacts / model_id / "artifacts.json"
            record = json.loads(file.read_text(encoding="utf-8"))
            if (record["model_id"], record["revision"], record["llamacpp_commit"]) != (
                model_id,
                models[model_id]["revision"],
                LLAMA_COMMIT,
            ):
                raise ValueError(f"Artifact provenance differs in {file}")
            model_records[model_id] = record
        record = model_records[model_id]
        for quant, template in context:
            artifact = record["artifacts"][quant]
            if not re.fullmatch("[0-9a-f]{64}", artifact["sha256"]) or (
                not artifact.get("sanity_text", "").strip()
            ):
                raise ValueError(f"Missing checksum or sanity evidence for {model_id} {quant}")
            rows.append(
                {
                    "model": model_id,
                    "quant": quant,
                    "benchmark": benchmark,
                    "template": template,
                    "revision": record["revision"],
                    "gguf_sha256": artifact["sha256"],
                    "arm": "greedy",
                    "seed": "",
                }
            )

manifest = args.out / "manifest.csv"
with manifest.open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
plan = {
    "hardware_blocking": True,
    "L_rule": design.get("L_rule"),
    "stop_rule": design.get("stop_rule"),
    "mc_generation_cap": design.get("mc_generation_cap"),
    "decisiveness_interval": design.get("decisiveness_interval"),
    "study_mode": design.get("study_mode"),
    "primary_rank_estimands": design.get("primary_rank_estimands"),
    "budget_cuts": design.get("budget_cuts", []),
    "replay_min_agreement": design.get("replay_min_agreement", {}),
    "minimum_block_minutes": design.get("minimum_block_minutes", {}),
    "t0_stop_at_blank_line": t0_stop,
    "gpu_name": design["gpu_name"],
    "slots": design["slots"],
    "benchmarks": subsets,
    "manifest_sha256": file_sha256(manifest),
    "seed": 20261122,
    "bootstrap_replicates": 2000,
}
(args.out / "frozen_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
(args.out / "artifacts.json").write_text(
    json.dumps(
        {
            "llamacpp_commit": LLAMA_COMMIT,
            "models": model_records,
        },
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)
print(f"Staged {len(rows)} draft cells in {args.out}. Registration remains pending.")
