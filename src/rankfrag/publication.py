import json
import os
import re
import subprocess
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import httpx

RECEIPT = Path("prereg/publication.json")
ARCHIVE_NAME = "prereg-v1.zip"


def check_publication(commit, tag):
    if not RECEIPT.is_file():
        raise RuntimeError("Core execution requires a published GitHub tag and Zenodo snapshot.")
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    repository, record_id = receipt["github_repository"], str(receipt["zenodo_record_id"])
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository) or not record_id.isdecimal():
        raise ValueError("Invalid public GitHub repository or Zenodo record ID.")
    verify_publication(commit, tag, repository, record_id)


@lru_cache(maxsize=8)
def verify_publication(commit, tag, repository, record_id):
    ref = f"refs/tags/{tag}"
    remote = subprocess.check_output(
        [
            "git", "-c", "credential.helper=", "ls-remote",
            f"https://github.com/{repository}.git", ref, f"{ref}^{{}}",
        ],
        text=True,
        timeout=30,
        env=os.environ | {"GIT_TERMINAL_PROMPT": "0"},
    )
    refs = {name: sha for sha, name in (line.split() for line in remote.splitlines())}
    if refs.get(f"{ref}^{{}}", refs.get(ref)) != commit:
        raise ValueError("The public GitHub tag differs from the local registration.")
    with httpx.Client(timeout=30, headers={"User-Agent": "rankfrag-prereg-verification"}) as client:
        zenodo = f"https://zenodo.org/api/records/{record_id}"
        response = client.get(zenodo)
        response.raise_for_status()
        record = response.json()
        if not record.get("doi") or not record.get("created"):
            raise ValueError("Zenodo record must be publicly accessible with a registered DOI.")
        response = client.get(f"{zenodo}/files/{ARCHIVE_NAME}/content", follow_redirects=True)
        response.raise_for_status()
        published = response.content

    tracked = subprocess.check_output(["git", "archive", "--format=zip", commit])
    with ZipFile(BytesIO(published)) as public, ZipFile(BytesIO(tracked)) as local:
        names = [info.filename for info in public.infolist() if not info.is_dir()]
        expected = {info.filename for info in local.infolist() if not info.is_dir()}
        if len(names) != len(expected) or set(names) != expected:
            raise ValueError("The public archive does not contain the exact tagged file set.")
        for name in names:
            if public.getinfo(name).file_size != local.getinfo(name).file_size or public.read(
                name
            ) != local.read(name):
                raise ValueError(f"The public archive differs from the tagged file {name}.")
