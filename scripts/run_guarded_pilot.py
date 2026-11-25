import argparse
import json
import subprocess
import sys
from pathlib import Path

BENCHMARKS = ("mmlu", "arc", "hellaswag")
TEMPLATES = ("T0", "T1", "T4", "T5")
QUANTS = ("F16", "Q8_0", "Q4_K_M", "Q3_K_M")
ARMS = ("none", "guarded_blank_line")
ITEMS = 6
CAP = 64


def main():
    parser = argparse.ArgumentParser(description="Run the same two stop arms on every pilot cell.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--gpu-name", required=True)
    parser.add_argument("--gpu-driver", required=True)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    scripts = Path(__file__).parent
    root = Path(f"results/pilot/cuda/1/prefix-{ITEMS}")
    checked = []
    for quant in QUANTS:
        gguf = args.artifacts / f"{quant}.gguf"
        for rule in ARMS:
            subprocess.run(
                [
                    sys.executable,
                    str(scripts / "run_cells.py"),
                    "--model",
                    args.model,
                    "--quant",
                    quant,
                    "--gguf",
                    str(gguf),
                    "--server",
                    str(args.server),
                    "--backend",
                    "cuda",
                    "--gpu-name",
                    args.gpu_name,
                    "--gpu-driver",
                    args.gpu_driver,
                    "--session-id",
                    args.session_id,
                    "--slots",
                    "1",
                    "--benchmarks",
                    *BENCHMARKS,
                    "--templates",
                    *TEMPLATES,
                    "--pilot-items",
                    str(ITEMS),
                    "--pilot-mc-stop",
                    rule,
                    "--pilot-mc-cap",
                    str(CAP),
                    "--max-minutes",
                    "15",
                ],
                check=True,
            )
        for benchmark in BENCHMARKS:
            for template in TEMPLATES:
                relative = Path(args.model) / quant / benchmark / f"{template}__greedy.jsonl"
                paths = [root / f"mc-stop-{rule}-cap-{CAP}" / relative for rule in ARMS]
                result = json.loads(
                    subprocess.check_output(
                        [sys.executable, str(scripts / "compare_stop_policy.py"), *paths], text=True
                    )
                )
                if result["n"] != ITEMS:
                    raise ValueError(f"Incomplete stop check for {relative}")
                checked.append(
                    {
                        "model": args.model,
                        "quant": quant,
                        "benchmark": benchmark,
                        "template": template,
                        **result,
                    }
                )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(checked, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
