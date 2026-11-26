"""Stage the verified pilot CUDA archive for publication as a private Kaggle dataset."""

import argparse
import json
import re
import shutil
import tarfile
from pathlib import Path

from rankfrag.design import file_sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runtime", type=Path)
    parser.add_argument("build_log", type=Path)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    lines = args.build_log.read_text(encoding="utf-8-sig")
    recorded = set(re.findall(r"([a-f0-9]{64})\s+\S*rankfrag-cuda-t4-runtime\.tgz", lines))
    digest = file_sha256(args.runtime)
    if recorded != {digest}:
        raise ValueError("CUDA archive SHA-256 differs from the value recorded in the pilot.")
    with tarfile.open(args.runtime) as archive:
        members = archive.getmembers()
    names = {member.name for member in members}
    if not {"llama-server", "llama-quantize"} <= names or not any(
        name.startswith("libggml-cuda.so") for name in names
    ):
        raise ValueError("CUDA archive lacks the required pinned executables and libraries.")
    for member in members:
        if (
            Path(member.name).name != member.name
            or not (member.isfile() or member.issym())
            or (member.issym() and member.linkname not in names)
        ):
            raise ValueError(f"Unexpected archive member: {member.name}")
    args.out.mkdir(parents=True, exist_ok=False)
    name = "rankfrag-cuda-t4-runtime.tgz"
    shutil.copy2(args.runtime, args.out / name)
    (args.out / Path(name).with_suffix(".sha256")).write_text(digest + "\n", encoding="utf-8")
    (args.out / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "id": args.dataset,
                "title": "RankFrag pinned T4 runtime",
                "licenses": [{"name": "MIT"}],
            }
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
