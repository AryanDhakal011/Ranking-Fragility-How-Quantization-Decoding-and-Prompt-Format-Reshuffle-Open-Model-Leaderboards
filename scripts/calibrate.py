import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median

parser = argparse.ArgumentParser(
    description="Summarize measured inference timings for pilot cells."
)
parser.add_argument("root", type=Path, help="Pilot results for one backend and slot count")
args = parser.parse_args()
groups = defaultdict(list)
for path in args.root.rglob("*__greedy.jsonl"):
    with path.open(encoding="utf-8") as lines:
        rows = [json.loads(line) for line in lines]
    if len(rows) != 60 or len({row["key"] for row in rows}) != 60:
        print(f"Excluded incomplete pilot cell {path}")
        continue
    first = rows[0]
    key = (first["model_id"], first["quant"], first["benchmark"])
    # Row latency includes both scoring calls for MC. Completion timestamps preserve batching.
    ends = [datetime.fromisoformat(row["timestamp"]).timestamp() for row in rows]
    starts = [end - row["latency_ms"] / 1000 for row, end in zip(rows, ends, strict=True)]
    elapsed = max(ends) - min(starts)
    groups[key].append(
        {
            "items": len(rows),
            "wall_seconds": elapsed,
            "items_per_second": len(rows) / elapsed,
            "median_prefill_tokens_per_second": median(
                row["timings"]["prompt_per_second"] for row in rows
            ),
            "median_decode_tokens_per_second": median(
                row["timings"]["predicted_per_second"] for row in rows
            ),
            "empty": sum(not row["gen_text"].strip() for row in rows),
            "truncated": sum(row["truncated"] for row in rows),
            "residual_think": sum(row.get("residual_think", False) for row in rows),
        }
    )
if not groups:
    raise SystemExit("No complete pilot cells available.")
for (model, quant, bench), cells in sorted(groups.items()):
    print(json.dumps({"model": model, "quant": quant, "benchmark": bench, "cells": cells}))
