import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path

from rankfrag.design import file_sha256
from rankfrag.server import LLAMA_COMMIT

parser = argparse.ArgumentParser(description="Restore the pinned CUDA binaries from a private run.")
parser.add_argument("output", type=Path, help="Mount containing the completed notebook output")
parser.add_argument("destination", type=Path, help="Writable runtime directory")
args = parser.parse_args()

build = args.output / "llama.cpp/build/bin"
executables = [build / name for name in ("llama-server", "llama-quantize")]
libraries = sorted(build.glob("lib*.so*"))
if not all(path.is_file() for path in executables) or not any(
    lib.name.startswith("libggml-cuda.so") for lib in libraries
):
    raise SystemExit(f"Completed CUDA executables and backend library are missing from {build}")
args.destination.mkdir(parents=True, exist_ok=False)
destination = args.destination.resolve()
for source in executables + libraries:
    if not source.is_file():
        raise ValueError(f"Missing runtime artifact {source}")
    target = destination / source.name
    shutil.copy2(source, target)
    if file_sha256(source) != file_sha256(target):
        raise ValueError(f"Runtime copy differs from mounted artifact {source}")
    if source in executables:
        target.chmod(target.stat().st_mode | 0o111)

env = os.environ.copy()
env["LD_LIBRARY_PATH"] = os.pathsep.join(
    part for part in (str(destination), env.get("LD_LIBRARY_PATH")) if part
)
try:
    version = subprocess.check_output(
        [str(destination / "llama-server"), "--version"],
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
except subprocess.CalledProcessError as error:
    raise RuntimeError(f"Cached CUDA executable failed: {error.output.strip()}") from error
match = re.search(r"\bcommit ([a-f\d]{7,40})\)", version)
if not match or not LLAMA_COMMIT.startswith(match[1]):
    raise RuntimeError(f"Unexpected engine version in cached CUDA build: {version.strip()}")
print(version.strip())
print(f"Use {destination} as the executable directory and prepend it to LD_LIBRARY_PATH.")
