import argparse
import csv
import json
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
if len(set(design["models"])) != len(design["models"]) or len(design["models"]) < 5:
    parser.error("Select at least five unique registered model IDs.")
if not {"mmlu", "arc"}.issubset(design["benchmarks"]):
    parser.error("Tier 1 requires both MMLU and ARC-Challenge.")
if design["slots"] < 1 or not design["gpu_name"].strip():
    parser.error("Record the calibrated GPU and slot count.")

args.out.mkdir(parents=True, exist_ok=True)
rows = []
model_records = {}
subsets = {}
for benchmark, selection in design["benchmarks"].items():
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
            rows.append(
                {
                    "model": model_id,
                    "quant": quant,
                    "benchmark": benchmark,
                    "template": template,
                    "revision": record["revision"],
                    "gguf_sha256": record["artifacts"][quant]["sha256"],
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
