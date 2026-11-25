import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from rankfrag.analysis.load import validate_grid_row
from rankfrag.design import check_freeze, read_subset


def main():
    parser = argparse.ArgumentParser(description="Validate and summarize core job operations only.")
    parser.add_argument("--raw", type=Path, default=Path("results/raw"))
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    plan, manifest = check_freeze()
    subsets = {
        benchmark: set(
            read_subset(benchmark, "core", expected_hash=spec["subset_sha256"], prefix=spec["n"])
        )
        for benchmark, spec in plan["benchmarks"].items()
    }
    completed = empty = capped = parse_failures = expected_count = 0
    timing = {}
    block_hardware = {}
    block_counts = defaultdict(list)
    registered = set()
    for cell in manifest:
        model, quant, benchmark, template = (
            cell[field] for field in ("model", "quant", "benchmark", "template")
        )
        relative = Path(model) / quant / benchmark / f"{template}__greedy.jsonl"
        registered.add(relative)
        path = args.raw / relative
        ids = subsets[benchmark]
        expected_count += len(ids)
        observed = set()
        if path.exists():
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    item, _key = validate_grid_row(row, cell, plan, block_hardware, relative)
                    if item in observed or item not in ids:
                        raise ValueError(f"Duplicate or unregistered item in {relative}")
                    observed.add(item)
                    empty += not row["gen_text"].strip()
                    capped += bool(row["truncated"])
                    parse_failures += row["strict_pred"] is None
                    if "timestamp" in row:
                        finish = datetime.fromisoformat(row["timestamp"]).timestamp()
                        start = finish - row["latency_ms"] / 1000
                        name = row["session_id"]
                        first, last, count = timing.get(name, (start, finish, 0))
                        timing[name] = min(start, first), max(finish, last), count + 1
        completed += len(observed)
        block_counts[model, benchmark, template].append((len(observed), len(ids)))

    extra = {path.relative_to(args.raw) for path in args.raw.rglob("*.jsonl")} - registered
    if extra:
        raise ValueError(f"Unregistered raw shards found: {sorted(map(str, extra))}")
    partial = sum(
        any(has for has, _ in counts) and any(has < need for has, need in counts)
        for counts in block_counts.values()
    )
    print(
        json.dumps(
            {
                "completed": completed,
                "expected": expected_count,
                "partial_blocks": partial,
                "empty": empty,
                "truncated": capped,
                "strict_parse_failures": parse_failures,
                "wall_items_per_second_by_session": {
                    session: count / (last - first)
                    for session, (first, last, count) in sorted(timing.items())
                    if last > first
                },
            }
        ),
        flush=True,
    )
    if partial or (args.require_complete and completed != expected_count):
        raise SystemExit("Incomplete blocks need review before synchronization or analysis.")


if __name__ == "__main__":
    main()
