import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv
from huggingface_hub import snapshot_download

from rankfrag.design import file_sha256
from rankfrag.server import LLAMA_COMMIT, engine

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--llama", type=Path, required=True)
parser.add_argument("--server", type=Path, required=True)
parser.add_argument("--quantize", type=Path, required=True)
parser.add_argument("--storage", type=Path, default=Path(".local"))
parser.add_argument(
    "--quants",
    nargs="*",
    default=["Q8_0", "Q5_K_M", "Q4_K_M", "Q3_K_M"],
    choices=["Q8_0", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"],
)
parser.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
args = parser.parse_args()
load_dotenv()
source = args.llama.resolve()
commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
if commit != LLAMA_COMMIT:
    raise SystemExit(f"Expected converter commit {LLAMA_COMMIT}, found {commit}")
if args.quantize.resolve().parent != args.server.resolve().parent:
    raise SystemExit("Use server and quantizer from the same release or build directory")
registry = yaml.safe_load(Path("configs/models.yaml").read_text("utf-8"))
model = next(m for m in registry["candidates"] + registry["substitutes"] if m["id"] == args.model)
storage = args.storage.resolve()
checkpoint = storage / "checkpoints" / args.model / model["revision"]
output = storage / "ggufs" / args.model
output.mkdir(parents=True, exist_ok=True)
record_path = output / "artifacts.json"
record = (
    json.loads(record_path.read_text("utf-8"))
    if record_path.exists()
    else {
        "model_id": args.model,
        "revision": model["revision"],
        "llamacpp_commit": commit,
        "artifacts": {},
        "quantizer_sha256": file_sha256(args.quantize),
    }
)
if (record["model_id"], record["revision"], record["llamacpp_commit"]) != (
    args.model,
    model["revision"],
    commit,
):
    raise SystemExit(f"Artifact provenance differs in {record_path}")

if record.get("quantizer_sha256") != file_sha256(args.quantize):
    raise SystemExit("Quantizer binary differs from the artifact record")

for quant in ["F16", *args.quants]:
    path = output / (quant + ".gguf")
    previous = record["artifacts"].get(quant)
    if previous and path.is_file() and file_sha256(path) == previous["sha256"]:
        print(f"{quant}: verified existing artifact", flush=True)
        continue
    if path.exists():
        raise SystemExit(f"Unrecorded or mismatched artifact {path}. Inspect before rebuilding.")
    temp = path.with_suffix(".partial.gguf")
    if temp.exists():
        raise SystemExit(f"Interrupted artifact {temp}. Preserve or quarantine before rebuilding.")
    if quant == "F16":
        snapshot_download(
            args.model,
            revision=model["revision"],
            local_dir=checkpoint,
            token=os.getenv("HF_TOKEN"),
            allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"],
        )
        command = [
            sys.executable,
            str(source / "convert_hf_to_gguf.py"),
            str(checkpoint),
            "--outtype",
            "f16",
            "--outfile",
            str(temp),
        ]
    else:
        command = [str(args.quantize.resolve()), str(output / "F16.gguf"), str(temp), quant]
    subprocess.run(command, check=True)
    with engine(
        args.server.resolve(), temp, output / "sanity.log", slots=1, backend=args.backend
    ) as server:
        rendered = server.post(
            "/apply-template",
            messages=[
                {
                    "role": "user",
                    "content": "Name one primary color. This is an English question. Reply briefly.",
                }
            ],
        )["prompt"]
        result = server.complete(server.tokens(rendered, chat=True), limit=24, slot=0)
        if not result["content"].strip():
            raise RuntimeError(f"Empty sanity generation for {quant}")
    checksum = file_sha256(temp)
    path = temp.rename(path)
    record["artifacts"][quant] = {
        "sha256": checksum,
        "bytes": path.stat().st_size,
        "sanity_text": result["content"],
    }
    temp_record = record_path.with_suffix(".partial")
    temp_record.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temp_record.replace(record_path)
    print(f"{quant}: {checksum}", flush=True)
