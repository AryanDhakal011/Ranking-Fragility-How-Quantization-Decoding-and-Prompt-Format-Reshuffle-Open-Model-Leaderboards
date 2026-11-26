import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from rankfrag.design import file_sha256, read_subset
from rankfrag.runner import key_for
from rankfrag.server import LLAMA_COMMIT

SCORING = {
    "L": "L_correct",
    "G-strict": "strict_correct",
    "G-lenient": "lenient_correct",
}


def validate_grid_row(row, cell, plan, hardware_blocks, path):
    model, quant, bench, template = (
        cell[field] for field in ("model", "quant", "benchmark", "template")
    )
    item = row["item_id"]
    key = key_for(model, quant, template, bench, item, "greedy", None)
    expected = {
        "key": key,
        "model_id": model,
        "quant": quant,
        "benchmark": bench,
        "template": template,
        "arm": "greedy",
        "seed": None,
        "model_revision": cell["revision"],
        "gguf_sha256": cell["gguf_sha256"],
        "llamacpp_commit": LLAMA_COMMIT,
        "backend": "cuda",
        "slots": plan["slots"],
        "t0_stop_at_blank_line": (
            True if template == "T0" and plan.get("t0_stop_at_blank_line") else None
        ),
    }
    if plan.get("L_rule"):
        expected["L_rule"] = plan["L_rule"]
    if any(row.get(field) != value for field, value in expected.items()):
        raise ValueError(f"Invalid key or provenance in {path}, item {item}")
    if row.get("gpu_name") not in plan.get("gpu_names", [plan["gpu_name"]]):
        raise ValueError(f"Unexpected GPU type in {path}, item {item}")
    if plan.get("hardware_blocking"):
        if (row.get("stop_rule"), row.get("mc_generation_cap")) != (
            plan["stop_rule"],
            plan["mc_generation_cap"],
        ):
            raise ValueError(f"Unexpected frozen stopping policy in {path}")
        hardware = tuple(row.get(field) for field in ("gpu_name", "gpu_driver", "session_id"))
        if not all(isinstance(value, str) and value.strip() for value in hardware):
            raise ValueError(f"Missing hardware or session provenance in {path}")
        block = model, bench, template
        if hardware_blocks.setdefault(block, hardware) != hardware:
            raise ValueError(f"Mixed GPU, driver, or session in quantization block {block}")
    return item, key


def generation_empty(row):
    if "gen_text" in row:
        return not row["gen_text"].strip()
    if type(row.get("generated_empty")) is bool:
        return row["generated_empty"]
    raise ValueError("Missing generation text or validated empty-output flag.")


def read_grid(root, manifest, plan, quality_reviews=None, *, exclusions=None):
    if exclusions is not None and exclusions:
        raise ValueError("Exclusion record must be empty before reading the grid.")
    approvals = quality_reviews or {}
    root = Path(root)
    grids = defaultdict(dict)
    quality = []
    seen = set()
    hardware_blocks = {}
    incomplete = set()
    for cell in manifest:
        model = cell["model"]
        quant = cell["quant"]
        bench = cell["benchmark"]
        template = cell["template"]
        path = root / model / quant / bench / f"{template}__greedy.jsonl"
        subset = plan["benchmarks"][bench]
        ids = read_subset(bench, "core", expected_hash=subset["subset_sha256"], prefix=subset["n"])
        rows = {}
        if exclusions is not None and not path.exists():
            incomplete.add((model, bench, template))
            continue
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                row = json.loads(line)
                item, key = validate_grid_row(row, cell, plan, hardware_blocks, path)
                if key in seen:
                    raise ValueError(f"Duplicate row {key} in {path}")
                seen.add(key)
                rows[item] = row
        if set(ids) != rows.keys():
            if exclusions is not None and rows.keys() <= set(ids):
                incomplete.add((model, bench, template))
                continue
            raise ValueError(f"Incomplete or unexpected item IDs in {path}")
        order = [rows[item] for item in ids]
        empty = np.mean([generation_empty(row) for row in order])
        truncated = np.mean([row["truncated"] for row in order])
        if max(empty, truncated) > 0.2:
            approval = approvals.get(path.relative_to(root).as_posix(), {})
            if approval.get("sha256") != file_sha256(path) or not approval.get("reason"):
                raise ValueError(f"Quality review needed for {path}. Inspect and log the decision.")
        quality.append((model, quant, bench, template, empty, truncated))
        grids[bench][model, quant, template] = order
    if exclusions is not None:
        missing_templates = {(bench, template) for _, bench, template in incomplete}
        for bench, grid in list(grids.items()):
            if (bench, "T0") in missing_templates:
                del grids[bench]
            else:
                grids[bench] = {
                    key: value
                    for key, value in grid.items()
                    if (bench, key[2]) not in missing_templates
                }
        exclusions.update(
            incomplete_blocks=sorted(incomplete),
            excluded_rank_templates=sorted(missing_templates),
            retained_rows=sum(len(rows) for grid in grids.values() for rows in grid.values()),
        )
        if not grids:
            raise RuntimeError("No benchmark retains a complete five-model reference.")
    return grids, quality


def assemble(benchmark, grid):
    models = sorted({key[0] for key in grid})
    settings = sorted({key[1:] for key in grid})
    methods = tuple(SCORING) if benchmark != "gsm8k" else ("G-strict", "G-lenient")
    contexts = [(q, t, s) for q, t in settings for s in methods]
    for q, t in settings:
        golds = {tuple(row["gold"] for row in grid[m, q, t]) for m in models}
        if len(golds) != 1:
            raise ValueError(f"Inconsistent gold labels for {benchmark} {q} {t}")
    canonical = next(iter(grid.values()))
    if any(
        [row["gold"] for row in rows] != [row["gold"] for row in canonical]
        for rows in grid.values()
    ):
        raise ValueError(f"Gold labels differ across {benchmark} settings")
    for (model, q, t), rows in grid.items():
        for row in rows:
            if any(type(row[SCORING[method]]) is not bool for method in methods):
                raise ValueError(f"Invalid correctness flags for {model} {q} {t}")
    correct = np.asarray(
        [[[row[SCORING[s]] for row in grid[m, q, t]] for m in models] for q, t, s in contexts],
        dtype=np.int8,
    )
    return models, settings, contexts, correct
