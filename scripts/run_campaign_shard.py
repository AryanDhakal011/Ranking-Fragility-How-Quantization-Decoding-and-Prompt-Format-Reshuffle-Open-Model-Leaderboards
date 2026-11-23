import argparse
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from rankfrag.design import check_freeze


def main():
    parser = argparse.ArgumentParser(description="Run registered CUDA cells for one model.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--artifacts", type=Path, required=True, help="Root of pinned GGUF files")
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--quant", help="Limit this session to one registered quantization")
    parser.add_argument("--max-minutes", type=float, required=True)
    args = parser.parse_args()
    if args.max_minutes <= 0:
        parser.error("Session time limit must be positive.")

    plan, manifest = check_freeze()
    groups = defaultdict(list)
    for cell in manifest:
        if cell["model"] != args.model or args.quant not in (None, cell["quant"]):
            continue
        if cell["arm"] != "greedy" or cell["seed"]:
            raise ValueError("This worker supports the registered greedy arm.")
        groups[cell["quant"], cell["benchmark"]].append(cell["template"])
    if not groups:
        parser.error("The model and quantization selection has no registered cells.")

    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).splitlines()
    if not devices or {device.strip() for device in devices} != {plan["gpu_name"]}:
        raise RuntimeError(f"Registered device {plan['gpu_name']} differs from worker {devices}.")

    invocations = defaultdict(list)
    for (quant, benchmark), templates in groups.items():
        invocations[quant, tuple(templates)].append(benchmark)
    deadline = time.monotonic() + 60 * args.max_minutes
    for (quant, templates), benchmarks in invocations.items():
        minutes_left = (deadline - time.monotonic()) / 60
        if minutes_left <= 0:
            print("Session time limit reached. Resume from the existing shards.", flush=True)
            return
        gguf = args.artifacts / args.model / f"{quant}.gguf"
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("run_cells.py")),
                "--partition", "core",
                "--model", args.model,
                "--quant", quant,
                "--gguf", str(gguf),
                "--server", str(args.server),
                "--backend", "cuda",
                "--gpu-name", plan["gpu_name"],
                "--slots", str(plan["slots"]),
                "--benchmarks", *benchmarks,
                "--templates", *templates,
                "--max-minutes", str(minutes_left),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
