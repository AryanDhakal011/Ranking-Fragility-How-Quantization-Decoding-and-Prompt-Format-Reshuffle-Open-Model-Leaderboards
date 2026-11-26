import argparse
import json
import subprocess
import sys
from datetime import datetime
from itertools import product
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from rankfrag.design import read_subset
from rankfrag.runner import key_for
from rankfrag.server import LLAMA_COMMIT, cuda_offloaded_layers

BENCHMARKS = ("mmlu", "arc", "hellaswag")
TEMPLATES = ("T0", "T1", "T4", "T5")
QUANTS = ("F16", "Q8_0", "Q4_K_M", "Q3_K_M")
QWEN = "Qwen/Qwen3-1.7B"
CORNERS = (
    ("microsoft/Phi-4-mini-instruct", "F16"),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "Q3_K_M"),
)


def one_file(root, name):
    found = list(root.rglob(name))
    if len(found) != 1:
        raise ValueError(f"Expected exactly one {name} under {root}")
    return found[0]


def unpack(root, name, dest):
    with ZipFile(one_file(root, name)) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"Corrupted archive {name}")
        archive.extractall(dest)


def cell(root, registry, model, quant, benchmark, template, n=60, rule=None):
    directory = root / model / quant
    log = directory / "server.log"
    if cuda_offloaded_layers(log.read_text(encoding="utf-8")) is None:
        raise ValueError(f"Missing full CUDA offload in {log}")
    path = directory / benchmark / f"{template}__greedy.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    ids = set(read_subset(benchmark, "pilot")[:n])
    if len(rows) != n or {row["item_id"] for row in rows} != ids:
        raise ValueError(f"Wrong pilot subset or duplicate items in {path}")
    info = registry[model]
    expected = {
        "model_id": model,
        "quant": quant,
        "benchmark": benchmark,
        "template": template,
        "model_revision": info["revision"],
        "gguf_sha256": info["artifacts"][quant]["sha256"],
        "backend": "cuda",
        "gpu_name": "Tesla T4",
        "slots": 1,
        "llamacpp_commit": LLAMA_COMMIT,
        "arm": "greedy",
        "L_rule": "letter_token_ids_v1",
        "seed": None,
    }
    if rule:
        expected.update(stop_rule=rule, mc_generation_cap=64)
    for row in rows:
        if row["key"] != key_for(model, quant, template, benchmark, row["item_id"], "greedy", None):
            raise ValueError(f"Wrong item key in {path}")
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Wrong recorded provenance in {path}")
    return {row["item_id"]: row for row in rows}


def pair_stop(baseline, guarded):
    matches = 0
    for key, left in baseline.items():
        right = guarded[key]
        for field in ("gold", "session_id", "gpu_driver"):
            if not left.get(field) or left[field] != right.get(field):
                raise ValueError(f"Paired stop rows differ in {field}")
        matches += all(left[field] == right[field] for field in ("strict_pred", "lenient_pred"))
    return (
        matches,
        sum(row["truncated"] for row in baseline.values()),
        sum(row["truncated"] for row in guarded.values()),
    )


def timings(rows):
    finished = [datetime.fromisoformat(row["timestamp"]).timestamp() for row in rows]
    started = [time - row["latency_ms"] / 1000 for time, row in zip(finished, rows, strict=True)]
    elapsed = max(finished) - min(started)
    return {
        "n": len(rows),
        "items_per_second": len(rows) / elapsed,
        "median_prefill_tokens_per_second": median(
            row["timings"]["prompt_per_second"] for row in rows if row.get("timings")
        ),
        "median_decode_tokens_per_second": median(
            row["timings"]["predicted_per_second"] for row in rows if row.get("timings")
        ),
    }


def compare(first, second):
    return json.loads(
        subprocess.check_output(
            [sys.executable, "scripts/compare_parity.py", first, second], text=True
        )
    )


def main():
    parser = argparse.ArgumentParser(description="Audit both finished v1.2 prerequisite notebooks.")
    parser.add_argument("calibration", type=Path)
    parser.add_argument("guarded", type=Path)
    parser.add_argument(
        "original_parity",
        type=Path,
        help="Extracted parity notebook v1 output, containing results/parity",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    registry = json.loads(Path("configs/artifacts.json").read_text(encoding="utf-8"))["models"]
    grammar = json.loads(
        one_file(args.calibration, "rankfrag-letter-token-validation.json").read_text(
            encoding="utf-8"
        )
    )
    matches = sum(row["actual"] == row["expected"] for row in grammar)
    if len(grammar) < 100 or matches / len(grammar) < 0.99:
        raise ValueError("The CUDA single-token choices did not meet the raw-logit agreement gate.")
    measured = json.loads(
        one_file(args.calibration, "rankfrag-artifact-records.json").read_text(encoding="utf-8")
    )
    if measured.keys() != registry.keys():
        raise ValueError("GPU build did not cover the full roster")
    for model, info in registry.items():
        for quant in QUANTS:
            if measured[model]["artifacts"][quant]["sha256"] != info["artifacts"][quant]["sha256"]:
                raise ValueError(f"GPU and local checkpoint hashes differ for {model} {quant}")
        unpack(args.calibration, model.replace("/", "--") + ".zip", args.out / "pilot")
    unpack(args.calibration, "rankfrag-one-slot-reserve.zip", args.out / "reserve")
    unpack(args.guarded, "rankfrag-guarded-raw.zip", args.out / "guard")
    base = args.out / "pilot"
    for model, quant, benchmark in product(registry, ("F16", "Q4_K_M"), BENCHMARKS):
        cell(base, registry, model, quant, benchmark, "T0")
    guard = args.out / "guard/results/pilot/cuda/1/prefix-6"
    reports = []
    for model, quant, benchmark, template in product(registry, QUANTS, BENCHMARKS, TEMPLATES):
        setting = model, quant, benchmark, template
        baseline = cell(guard / "mc-stop-none-cap-64", registry, *setting, n=6, rule="none")
        stop = cell(
            guard / "mc-stop-guarded_blank_line-cap-64",
            registry,
            *setting,
            n=6,
            rule="guarded_blank_line",
        )
        reports.append((*setting, *pair_stop(baseline, stop)))
    count = 6 * len(reports)
    matched, baseline_caps, stop_caps = map(sum, zip(*(row[-3:] for row in reports), strict=True))
    rule = (
        "guarded_blank_line" if matched / count >= 0.995 and stop_caps < baseline_caps else "none"
    )
    reserve = args.out / "reserve/results/parity/cuda/1"
    for log in reserve.rglob("server.log"):
        if cuda_offloaded_layers(log.read_text(encoding="utf-8")) is None:
            raise ValueError(f"Missing full CUDA offload in {log}")
    result = {}
    for quant in ("F16", "Q4_K_M"):
        relative = Path(QWEN) / quant / "mmlu/T0__greedy.jsonl"
        result[f"cpu_gpu_t0_{quant}"] = compare(
            Path("results/parity/cpu/1") / relative, reserve / relative
        )
    relative = Path(QWEN) / "Q4_K_M/mmlu/T4__greedy.jsonl"
    result["one_slot_repeat"] = compare(
        reserve / relative, reserve / "repeats/single-slot" / relative
    )
    result["one_slot_vs_legacy"] = compare(
        args.original_parity / "results/parity/cuda/1" / relative, reserve / relative
    )
    speeds, hours = [], {}
    for benchmark in BENCHMARKS:
        slow = []
        for (model, quant), template in product(CORNERS, TEMPLATES):
            before = cell(base, registry, model, quant, benchmark, template)
            after = cell(
                guard / f"mc-stop-{rule}-cap-64",
                registry,
                model,
                quant,
                benchmark,
                template,
                n=6,
                rule=rule,
            )
            initial, selected = timings(list(before.values())), timings(list(after.values()))
            speeds.append(
                {
                    "model": model,
                    "quant": quant,
                    "benchmark": benchmark,
                    "template": template,
                    "baseline_60": initial,
                    "selected_cap_64": selected,
                }
            )
            slow.extend((initial["items_per_second"], selected["items_per_second"]))
        hours[benchmark] = (
            len(registry)
            * len(QUANTS)
            * len(TEMPLATES)
            * len(read_subset(benchmark, "core"))
            / min(slow)
            / 3600
        )
    report = {
        "letter_token_validation": {"matches": matches, "n": len(grammar)},
        "parity": result,
        "repeat_passed": min(result["one_slot_repeat"]["agreement"].values()) >= 0.98,
        "stop": {
            "selected_rule": rule,
            "cap": 64,
            "pairs": count,
            "matching": matched,
            "baseline_truncations": baseline_caps,
            "guarded_truncations": stop_caps,
            "cells": [
                {
                    "model": model,
                    "quant": quant,
                    "benchmark": benchmark,
                    "template": template,
                    "pairs": 6,
                    "matching": matching,
                    "baseline_truncations": initial_caps,
                    "guarded_truncations": guarded_caps,
                }
                for model, quant, benchmark, template, matching, initial_caps, guarded_caps in reports
            ],
        },
        "throughput": speeds,
        "projected_inference_gpu_hours": hours,
        "projected_inference_with_25pct_reserve": 1.25 * sum(hours.values()),
    }
    (args.out / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["stop"], indent=2))
    print("Repeat passed:", report["repeat_passed"])
    print(
        "Projected inference hours including reserve:",
        report["projected_inference_with_25pct_reserve"],
    )


if __name__ == "__main__":
    main()
