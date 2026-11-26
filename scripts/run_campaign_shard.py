import argparse
import runpy
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from rankfrag.budget import block_groups
from rankfrag.design import check_freeze


def launch_cell(arguments):
    previous = sys.argv
    try:
        # Keep the verified public archive in the process cache across cells.
        sys.argv = [str(Path(__file__).with_name("run_cells.py")), *arguments]
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        sys.argv = previous


def main():
    parser = argparse.ArgumentParser(description="Run whole registered quantization blocks.")
    parser.add_argument("--model", help="Optional registered model restriction")
    parser.add_argument("--benchmark")
    parser.add_argument("--templates", nargs="+")
    parser.add_argument("--artifacts", type=Path, required=True, help="Root of pinned GGUF files")
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--max-minutes", type=float, required=True)
    args = parser.parse_args()
    if args.max_minutes <= 0 or not args.session_id.strip():
        parser.error("Use a positive session time limit and a nonempty session identifier.")

    plan, manifest = check_freeze()
    groups = defaultdict(list)
    for cell in manifest:
        if cell["arm"] != "greedy" or cell["seed"]:
            raise ValueError("This worker supports the registered greedy arm.")
        groups[cell["model"], cell["benchmark"], cell["template"]].append(cell["quant"])
    ordered = block_groups({cell["model"] for cell in manifest}, plan["benchmarks"], plan["seed"])
    blocks = [
        (model, benchmark, template)
        for model, benchmark, templates in ordered
        if args.model in (None, model) and args.benchmark in (None, benchmark)
        for template in templates
        if (args.templates is None or template in args.templates)
        and (model, benchmark, template) in groups
    ]
    if not blocks:
        parser.error("The model selection has no registered blocks.")

    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True
    ).splitlines()
    hardware = {tuple(part.strip() for part in device.split(",")) for device in devices}
    if len(hardware) != 1:
        raise RuntimeError(f"Worker device or driver mismatch: {devices}.")
    gpu_name, driver = hardware.pop()
    if gpu_name not in plan.get("gpu_names", [plan["gpu_name"]]):
        raise RuntimeError(f"Registered device {plan['gpu_name']} differs from worker {devices}.")

    deadline = time.monotonic() + 60 * args.max_minutes
    for model, benchmark, template in blocks:
        quants = groups[model, benchmark, template]
        if set(quants) != {"F16", "Q8_0", "Q4_K_M", "Q3_K_M"} or len(quants) != 4:
            raise ValueError(f"Incomplete quantization block: {model}, {benchmark}, {template}")
        minutes_left = (deadline - time.monotonic()) / 60
        paths = [
            Path("results/raw") / model / quant / benchmark / f"{template}__greedy.jsonl"
            for quant in quants
        ]
        expected = plan["benchmarks"][benchmark]["n"]
        counts = [len(path.read_bytes().splitlines()) if path.exists() else 0 for path in paths]
        if all(count == expected for count in counts):
            continue
        if minutes_left < plan.get("minimum_block_minutes", {}).get(benchmark, 0):
            print("Session reserve reached before starting the next block.", flush=True)
            return
        if any(counts):
            raise RuntimeError(f"Quarantine the incomplete block before rerunning: {paths}")
        for quant, path in zip(quants, paths, strict=True):
            minutes_left = (deadline - time.monotonic()) / 60
            if minutes_left <= 0:
                raise TimeoutError(f"Incomplete block must be quarantined before retry: {paths}")
            gguf = args.artifacts / model / f"{quant}.gguf"
            launch_cell(
                [
                    "--partition",
                    "core",
                    "--model",
                    model,
                    "--quant",
                    quant,
                    "--gguf",
                    str(gguf),
                    "--server",
                    str(args.server),
                    "--backend",
                    "cuda",
                    "--gpu-name",
                    gpu_name,
                    "--gpu-driver",
                    driver,
                    "--session-id",
                    args.session_id,
                    "--slots",
                    str(plan["slots"]),
                    "--benchmarks",
                    benchmark,
                    "--templates",
                    template,
                    "--max-minutes",
                    str(minutes_left),
                ]
            )
            if not path.exists() or len(path.read_bytes().splitlines()) != expected:
                raise TimeoutError(f"Incomplete block must be quarantined before retry: {paths}")


if __name__ == "__main__":
    main()
