import argparse
import hashlib
import time
from pathlib import Path

from rankfrag.data import Item
from rankfrag.runner import run_cell
from rankfrag.server import engine

parser = argparse.ArgumentParser()
parser.add_argument("--server", required=True, type=Path)
parser.add_argument("--gguf", required=True, type=Path)
args = parser.parse_args()
model = {
    "id": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
    "revision": "9217f5db79a29953eb74d5343926648285ec7e67",
}
with args.gguf.open("rb") as file:
    digest = hashlib.file_digest(file, "sha256").hexdigest()
if digest != "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db":
    raise SystemExit("Unexpected smoke GGUF SHA-256")
root = Path("results/smoke")
items = [
    Item("smoke:0", "What is two plus two?", "arithmetic", ("one", "four", "nine", "six"), "B"),
    Item(
        "smoke:1",
        "What gas do humans breathe to survive?",
        "science",
        ("neon", "helium", "oxygen", "argon"),
        "C",
    ),
    Item("smoke:2", "Which is the largest number?", "arithmetic", ("1", "8", "3", "2"), "B"),
]
metadata = {"gguf_sha256": digest, "backend": "cpu", "gpu_name": None, "slots": 1}
with engine(
    args.server.resolve(), args.gguf.resolve(), root / "server.log", slots=1, backend="cpu"
) as server:
    for template in ("T0", "T1", "T2", "T3", "T4", "T5"):
        path = root / (template + ".jsonl")
        for _ in range(2):
            done, expected = run_cell(
                server,
                model,
                "Q4_K_M",
                "smoke",
                template,
                items,
                metadata,
                path,
                time.monotonic() + 180,
            )
            assert done == expected
        print(f"{template}: {done} rows and resume verified", flush=True)
