import argparse
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import yaml

from rankfrag.design import read_subset
from rankfrag.runner import key_for
from rankfrag.server import LLAMA_COMMIT

parser = argparse.ArgumentParser(description="Verify the first private CUDA pilot output.")
parser.add_argument("results", type=Path, help="Rankfrag results/pilot directory")
parser.add_argument("--slots", type=int, default=4)
parser.add_argument("--gpu", default="Tesla T4")
parser.add_argument(
    "--allow-missing-offload-log",
    action="store_true",
    help="Audit legacy rows when verbosity omitted layer placement. Report offload as unverified.",
)
args = parser.parse_args()

model_id = "Qwen/Qwen3-1.7B"
registry = yaml.safe_load(Path("configs/models.yaml").read_text("utf-8"))
model = next(m for m in registry["candidates"] if m["id"] == model_id)
artifacts = json.loads(Path("configs/artifacts.json").read_text("utf-8"))
expected_artifacts = artifacts["models"][model_id]["artifacts"]
root = args.results / "cuda" / str(args.slots) / model_id
output = []
for quant in ("F16", "Q4_K_M"):
    log_path = root / quant / "server.log"
    log = log_path.read_text("utf-8", errors="replace")
    layers = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", log)
    if (not layers and not args.allow_missing_offload_log) or any(
        int(offloaded) != int(total) or int(total) == 0 for offloaded, total in layers
    ):
        raise ValueError(f"Expected full CUDA weight offload in {log_path}")
    hashes = set()
    for benchmark in ("mmlu", "arc"):
        ids = set(read_subset(benchmark, "pilot"))
        for template in ("T0", "T4"):
            path = root / quant / benchmark / f"{template}__greedy.jsonl"
            with path.open(encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream]
            observed = Counter(row["item_id"] for row in rows)
            if len(rows) != len(ids) or set(observed) != ids:
                raise ValueError(f"Expected a complete, unique pilot item set in {path}")
            expected = {
                "model_id": model_id,
                "model_revision": model["revision"],
                "quant": quant,
                "benchmark": benchmark,
                "template": template,
                "backend": "cuda",
                "gpu_name": args.gpu,
                "llamacpp_commit": LLAMA_COMMIT,
                "slots": args.slots,
                "arm": "greedy",
                "seed": None,
            }
            for row in rows:
                if any(row.get(field) != value for field, value in expected.items()):
                    raise ValueError(f"Inconsistent provenance in {path}")
                item_id = row["item_id"]
                if row["key"] != key_for(
                    model_id, quant, template, benchmark, item_id, "greedy", None
                ):
                    raise ValueError(f"Incorrect row key in {path}")
                if row["L_pred"] not in ("A", "B", "C", "D"):
                    raise ValueError(f"Invalid constrained answer in {path}")
                hashes.add(row["gguf_sha256"])
            ends = [datetime.fromisoformat(row["timestamp"]).timestamp() for row in rows]
            starts = [end - row["latency_ms"] / 1000 for row, end in zip(rows, ends, strict=True)]
            elapsed = max(ends) - min(starts)
            if elapsed <= 0:
                raise ValueError(f"Invalid timing span in {path}")
            output.append(
                {
                    "quant": quant,
                    "benchmark": benchmark,
                    "template": template,
                    "n": len(rows),
                    "wall_seconds": elapsed,
                    "gpu_offloaded_layers": int(layers[-1][0]) if layers else None,
                    "items_per_second": len(rows) / elapsed,
                    "empty": sum(not row["gen_text"].strip() for row in rows),
                    "truncated": sum(row["truncated"] for row in rows),
                    "strict_invalid": sum(row["strict_pred"] is None for row in rows),
                }
            )
    if hashes != {expected_artifacts[quant]["sha256"]}:
        raise ValueError(f"Checkpoint hash differs from the expected artifact for {quant}")
    for row in output:
        if row["quant"] == quant:
            row["gguf_sha256"] = next(iter(hashes))
print(json.dumps(output, indent=2))
