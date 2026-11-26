import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import yaml

from rankfrag.data import DATASETS, load_items
from rankfrag.design import check_freeze, file_sha256, read_subset
from rankfrag.runner import run_cell, score_item
from rankfrag.server import engine
from rankfrag.templates import GSM_TEMPLATES, MC_TEMPLATES

parser = argparse.ArgumentParser(description="Run pilot, parity, or preregistered core cells.")
parser.add_argument("--partition", choices=["pilot", "parity", "core"], default="pilot")
parser.add_argument("--server", required=True, type=Path)
parser.add_argument("--gguf", required=True, type=Path)
parser.add_argument("--model", required=True)
parser.add_argument("--quant", required=True, choices=["F16", "Q8_0", "Q5_K_M", "Q4_K_M", "Q3_K_M"])
parser.add_argument("--benchmarks", nargs="+", required=True, choices=DATASETS)
parser.add_argument(
    "--templates", nargs="+", required=True, choices=tuple(MC_TEMPLATES | GSM_TEMPLATES)
)
parser.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
parser.add_argument("--gpu-name")
parser.add_argument("--gpu-driver")
parser.add_argument("--session-id")
parser.add_argument("--slots", type=int, default=1)
parser.add_argument("--max-minutes", type=float, default=60)
parser.add_argument("--pilot-items", type=int, choices=range(1, 61))
parser.add_argument("--pilot-stop-at-blank-line", action="store_true")
parser.add_argument("--pilot-mc-stop", choices=("none", "guarded_blank_line"))
parser.add_argument("--pilot-mc-cap", type=int, default=64)
parser.add_argument("--parity-repeat")
args = parser.parse_args()
if args.slots < 1 or args.max_minutes <= 0:
    parser.error("Slots and time limit must be positive.")
if args.parity_repeat is not None and (
    args.partition != "parity"
    or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", args.parity_repeat) is None
):
    parser.error("Use an alphanumeric label for an isolated parity repeat.")
if args.backend == "cuda" and not args.gpu_name:
    parser.error("Record the GPU name for CUDA runs.")
if bool(args.gpu_driver) != bool(args.session_id):
    parser.error("Provide the GPU driver and session ID together.")

registry = yaml.safe_load(Path("configs/models.yaml").read_text("utf-8"))
models = {entry["id"]: entry for entry in registry["candidates"] + registry["substitutes"]}
model = models[args.model]
cells = [
    (bench, template)
    for bench in args.benchmarks
    for template in args.templates
    if (bench == "gsm8k") == (template in GSM_TEMPLATES)
]
if not cells:
    parser.error("The selected benchmarks and templates have no compatible cells.")
if args.pilot_stop_at_blank_line and (
    args.partition != "pilot" or any(t not in {"T0", "T1", "T2", "T3"} for _, t in cells)
):
    parser.error("Blank-line stopping is exploratory and applies only to raw MC pilot prompts.")
if args.pilot_mc_stop and (
    args.partition != "pilot"
    or args.pilot_stop_at_blank_line
    or args.pilot_mc_cap < 1
    or any(t in GSM_TEMPLATES for _, t in cells)
):
    parser.error("Use the paired stop and cap settings on multiple-choice pilot cells only.")
plan = {}
manifest = {}
if args.partition != "pilot" and args.pilot_items is not None:
    parser.error("Only the pilot allows a shorter diagnostic prefix.")
if args.partition == "parity" and args.benchmarks != ["mmlu"]:
    parser.error("Only MMLU has a dedicated parity subset.")
if args.partition == "core":
    plan, entries = check_freeze()
    if (args.backend, args.slots) != ("cuda", plan["slots"]) or args.gpu_name not in plan.get(
        "gpu_names", [plan["gpu_name"]]
    ):
        parser.error("Core execution must use the registered CUDA backend, GPU and slot count.")
    if not (
        args.gpu_driver and args.gpu_driver.strip() and args.session_id and args.session_id.strip()
    ):
        parser.error("Record the actual GPU driver and session ID for core execution.")
    manifest = {
        (row["benchmark"], row["template"]): row
        for row in entries
        if (row["model"], row["quant"]) == (args.model, args.quant)
    }
    if set(cells) - manifest.keys():
        parser.error("Core cells must appear in the registered manifest.")
checksum = file_sha256(args.gguf)
if manifest and any(
    (manifest[cell]["gguf_sha256"], manifest[cell]["revision"]) != (checksum, model["revision"])
    for cell in cells
):
    parser.error("Artifact checksum or checkpoint revision differs from the registration.")
metadata = {
    "gguf_sha256": checksum,
    "backend": args.backend,
    "gpu_name": args.gpu_name,
    "slots": args.slots,
}
if args.partition == "core":
    metadata.update(stop_rule=plan["stop_rule"], mc_generation_cap=plan["mc_generation_cap"])
if args.gpu_driver:
    metadata.update(gpu_driver=args.gpu_driver, session_id=args.session_id)
root = (
    Path("results/raw")
    if manifest
    else Path("results") / args.partition / args.backend / str(args.slots)
)
if args.pilot_items is not None:
    root = root / f"prefix-{args.pilot_items}"
if args.pilot_stop_at_blank_line:
    root = root / "blank-line-stop"
    metadata["pilot_stop_at_blank_line"] = True
if args.pilot_mc_stop:
    root = root / f"mc-stop-{args.pilot_mc_stop}-cap-{args.pilot_mc_cap}"
    metadata.update(stop_rule=args.pilot_mc_stop, mc_generation_cap=args.pilot_mc_cap)
if args.parity_repeat is not None:
    root = root / "repeats" / args.parity_repeat
    metadata["parity_repeat"] = args.parity_repeat
root = root / args.model / args.quant
indexed = {}
deadline = time.monotonic() + 60 * args.max_minutes
with engine(
    args.server.resolve(),
    args.gguf.resolve(),
    root / "server.log",
    slots=args.slots,
    backend=args.backend,
) as server:
    for bench, template in cells:
        if bench not in indexed:
            subset = plan.get("benchmarks", {}).get(bench, {})
            ids = read_subset(
                bench,
                args.partition,
                expected_hash=subset.get("subset_sha256"),
                prefix=subset.get("n", args.pilot_items),
            )
            source = {item.item_id: item for item in load_items(bench)}
            indexed[bench] = [source[key] for key in ids]
        path = root / bench / f"{template}__greedy.jsonl"
        cell_metadata = metadata
        if template == "T0" and plan.get("t0_stop_at_blank_line", False):
            cell_metadata = metadata | {"t0_stop_at_blank_line": True}
        complete, expected = run_cell(
            server,
            model,
            args.quant,
            bench,
            template,
            indexed[bench],
            cell_metadata,
            path,
            deadline,
        )
        print(f"{path}: {complete}/{expected}", flush=True)
        if args.partition == "core" and complete == expected:
            source_rows = {
                row["item_id"]: row
                for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())
            }
            seed = f"{plan['seed']}|{args.model}|{args.quant}|{bench}|{template}"
            sampled = random.Random(seed).sample(indexed[bench], math.ceil(0.02 * expected))
            methods = ("L_pred", "strict_pred", "lenient_pred")
            matches = dict.fromkeys(methods, 0)
            for item in sampled:
                replay = score_item(
                    server, model, args.quant, bench, template, item, cell_metadata, 0
                )
                original = source_rows[item.item_id]
                for method in methods:
                    matches[method] += int(replay[method] == original[method])
            report = {
                "session_id": args.session_id,
                "source_sha256": file_sha256(path),
                "item_ids": [item.item_id for item in sampled],
                "matching_predictions": matches,
            }
            target = path.with_suffix(".replay.json")
            target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if time.monotonic() >= deadline:
            break
