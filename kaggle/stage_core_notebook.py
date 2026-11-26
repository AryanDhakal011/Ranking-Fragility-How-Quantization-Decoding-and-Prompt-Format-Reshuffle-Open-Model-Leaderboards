import argparse
import json
from pathlib import Path

import nbformat

from rankfrag.design import check_freeze


def main():
    parser = argparse.ArgumentParser(description="Stage a private Kaggle main-grid notebook.")
    parser.add_argument("--slug", required=True, help="Private notebook slug")
    parser.add_argument("--source-dataset", required=True, help="Kaggle owner/dataset for the job")
    parser.add_argument("--runtime-source", required=True, help="Kaggle owner/notebook CUDA cache")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check_freeze()
    owner, _dataset = args.source_dataset.split("/", 1)
    name = "rankfrag-core.ipynb"
    baseline = nbformat.read("kaggle/notebook_calibration_v11.ipynb", as_version=4)
    setup = baseline.cells[1].source
    marker = 'run("uv", "pip", "sync", "--python", py, "requirements.lock")'
    if setup.count(marker) != 1:
        raise ValueError(
            "The CUDA setup changed. Review the public freeze preflight insertion point."
        )
    setup = setup.replace(
        marker,
        marker + '\nrun(py, "-c", "from rankfrag.design import check_freeze; check_freeze()")',
    )
    setup = (
        setup[: setup.index("archives = list(")]
        + """archives = list(inputs.rglob("rankfrag-cuda-t4-runtime.tgz"))
if len(archives) > 1:
    raise ValueError("Attach at most one private pinned CUDA runtime.")
if archives:
    engine = work / "engine"
    engine.mkdir()
    old_library_path = os.environ.get("LD_LIBRARY_PATH", "")
    try:
        run("tar", "-C", engine, "-xzf", archives[0])
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(
            part for part in (str(engine), os.environ.get("LD_LIBRARY_PATH")) if part
        )
        run(engine / "llama-server", "--version")
        run("git", "init", llama)
        run("git", "-C", llama, "remote", "add", "origin", "https://github.com/ggml-org/llama.cpp.git")
        run("git", "-C", llama, "fetch", "--depth=1", "origin", revision)
        run("git", "-C", llama, "checkout", "--detach", "FETCH_HEAD")
    except subprocess.CalledProcessError:
        os.environ["LD_LIBRARY_PATH"] = old_library_path
        print("Cached runtime initialization failed. Build the pinned revision.")
        run("bash", "kaggle/build_llama.sh", llama)
        engine = llama / "build/bin"
else:
    run("bash", "kaggle/build_llama.sh", llama)
    engine = llama / "build/bin"
"""
    )
    capture = """jobs = list(inputs.rglob("rankfrag-job.json"))
if len(jobs) != 1:
    raise ValueError("Attach one private rankfrag-job.json.")
resume = list(inputs.rglob("rankfrag-previous.zip"))
if len(resume) > 1:
    raise ValueError("Attach at most one validated resume archive.")
suffix = ("--resume", resume[0]) if resume else ()
run(py, "kaggle/core_worker.py", "--job", jobs[0], "--llama", llama,
    "--engine", engine, "--output", "/kaggle/working", *suffix)
"""
    notebook = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_markdown_cell("# RankFrag main campaign"),
            nbformat.v4.new_code_cell(setup),
            nbformat.v4.new_code_cell(capture),
        ],
        metadata=baseline.metadata,
    )
    nbformat.validate(notebook)
    for cell in notebook.cells[1:]:
        compile(cell.source, name, "exec")
    metadata = {
        "id": f"{owner}/{args.slug}",
        "title": args.slug.replace("-", " "),
        "code_file": name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [args.source_dataset],
        "kernel_sources": [args.runtime_source],
        "competition_sources": [],
    }
    args.out.mkdir(parents=True, exist_ok=False)
    nbformat.write(notebook, args.out / name)
    (args.out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
