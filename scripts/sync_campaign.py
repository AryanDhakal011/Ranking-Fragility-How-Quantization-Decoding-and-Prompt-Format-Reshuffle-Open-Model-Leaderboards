"""Sync one private Kaggle archive without printing outcome metrics."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from rankfrag.design import check_freeze


def row_map(content, name):
    rows = {}
    for line in content.decode("utf-8").splitlines():
        record = json.loads(line)
        key = record["key"]
        if key in rows and rows[key] != record:
            raise ValueError(f"Conflicting records for a key in {name}.")
        rows[key] = record
    return rows


def merge(archive_path, raw, monitor, manifest, plan):
    blocks = defaultdict(dict)
    for cell in manifest:
        model, benchmark, template, quant = (
            cell[key] for key in ("model", "benchmark", "template", "quant")
        )
        relative = Path(model) / quant / benchmark / f"{template}__greedy.jsonl"
        blocks[model, benchmark, template][relative] = plan["benchmarks"][benchmark]["n"]
    known = {cell for group in blocks.values() for cell in group}

    raw.parent.mkdir(parents=True, exist_ok=True)
    lock = raw.parent / ".rankfrag-sync.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        with ZipFile(archive_path) as archive, TemporaryDirectory(dir=raw.parent) as storage:
            staging = Path(storage) / "raw"
            shutil.copytree(raw, staging) if raw.exists() else staging.mkdir()
            incoming = {}
            for entry in archive.infolist():
                if entry.is_dir():
                    continue
                source = PurePosixPath(entry.filename)
                if source.is_absolute() or any(
                    part in {"..", ""} or ":" in part for part in source.parts
                ):
                    raise ValueError(f"Invalid archive member: {entry.filename}")
                relative = Path(*source.parts)
                if relative.suffix == ".jsonl":
                    if relative not in known or relative in incoming:
                        raise ValueError(f"Unknown or duplicate campaign shard: {relative}")
                    incoming[relative] = row_map(archive.read(entry), relative)
            updates = []
            quarantined = []
            for group, cells in blocks.items():
                present = cells.keys() & incoming.keys()
                if not present:
                    continue
                if present != cells.keys() or any(
                    len(incoming[cell]) != cells[cell] for cell in present
                ):
                    quarantined.append(group)
                    continue
                for cell in cells:
                    target = staging / cell
                    existing = row_map(target.read_bytes(), cell) if target.exists() else {}
                    for key, record in incoming[cell].items():
                        if key in existing and existing[key] != record:
                            raise ValueError(
                                f"Conflicting repeat for {cell}. Review the session archive."
                            )
                        existing[key] = record
                    if not target.exists():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_text(
                            "".join(json.dumps(row) + "\n" for row in existing.values()),
                            encoding="utf-8",
                        )
                        updates.append(cell)
            subprocess.run([sys.executable, str(monitor), "--raw", str(staging)], check=True)
            for cell in updates:
                target = raw / cell
                target.parent.mkdir(parents=True, exist_ok=True)
                (staging / cell).replace(target)
            return {"installed_cells": len(updates), "quarantined_blocks": quarantined}
    finally:
        os.close(fd)
        lock.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--raw", type=Path, default=Path("results/raw"))
    args = parser.parse_args()
    plan, manifest = check_freeze()
    result = merge(
        args.archive, args.raw, Path(__file__).with_name("monitor_campaign.py"), manifest, plan
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
