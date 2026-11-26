import json
import os
import re
import subprocess
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile

import httpx

RECEIPT = Path("prereg/publication.json")
PUBLICATION_SECTION = "\n\n## Verified public timestamp\n\n"


def check_publication(commit, tag):
    if not RECEIPT.is_file():
        raise RuntimeError("Core execution requires a published GitHub tag and Zenodo snapshot.")
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    repository, record_id = receipt["github_repository"], str(receipt["zenodo_record_id"])
    if (
        not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository)
        or not record_id.isdecimal()
    ):
        raise ValueError("Invalid public GitHub repository or Zenodo record ID.")
    actual = verify_publication(commit, tag, repository, record_id)
    for key, value in actual.items():
        if receipt.get(key) != value:
            raise ValueError(f"Public timestamp receipt differs in {key}.")


def publication_append(receipt):
    return (
        PUBLICATION_SECTION
        + "\n".join(
            [
                f"- GitHub repository {receipt['github_url']}",
                f"- GitHub release {receipt['release_url']}",
                f"- GitHub timestamp {receipt['released_at']}",
                f"- Zenodo DOI {receipt['doi']}",
                f"- Zenodo record {receipt['zenodo_url']}",
                f"- Zenodo timestamp {receipt['archived_at']}",
            ]
        )
        + "\n"
    )


def matches_publication_append(tag, path):
    if not RECEIPT.is_file():
        return False
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    original = subprocess.check_output(["git", "show", f"{tag}:{path}"], text=True)
    return Path(path).read_text(encoding="utf-8") == original.rstrip("\n") + publication_append(
        receipt
    )


@lru_cache(maxsize=8)
def verify_publication(commit, tag, repository, record_id):
    ref = f"refs/tags/{tag}"
    remote = subprocess.check_output(
        [
            "git",
            "-c",
            "credential.helper=",
            "ls-remote",
            f"https://github.com/{repository}.git",
            ref,
            f"{ref}^{{}}",
        ],
        text=True,
        timeout=30,
        env=os.environ | {"GIT_TERMINAL_PROMPT": "0"},
    )
    refs = {name: sha for sha, name in (line.split() for line in remote.splitlines())}
    if refs.get(f"{ref}^{{}}", refs.get(ref)) != commit:
        raise ValueError("The public GitHub tag differs from the local registration.")
    with httpx.Client(timeout=30, headers={"User-Agent": "rankfrag-prereg-verification"}) as client:
        github = f"https://github.com/{repository}"
        response = client.get(f"https://api.github.com/repos/{repository}/releases/tags/{tag}")
        response.raise_for_status()
        release = response.json()
        if (
            release.get("draft")
            or release.get("tag_name") != tag
            or not release.get("published_at")
        ):
            raise ValueError("GitHub release must be published for the registered tag.")
        zenodo = f"https://zenodo.org/api/records/{record_id}"
        response = client.get(zenodo)
        response.raise_for_status()
        record = response.json()
        if not record.get("doi") or not record.get("created"):
            raise ValueError("Zenodo record must be publicly accessible with a registered DOI.")
        archives = [
            entry["key"] for entry in record.get("files", []) if entry["key"].endswith(".zip")
        ]
        if len(archives) != 1:
            raise ValueError("Expected one release archive in the published Zenodo record.")
        archive = quote(archives[0], safe="")
        response = client.get(f"{zenodo}/files/{archive}/content", follow_redirects=True)
        response.raise_for_status()
        published = response.content

    tracked = subprocess.check_output(["git", "archive", "--format=zip", commit])
    with ZipFile(BytesIO(published)) as public, ZipFile(BytesIO(tracked)) as local:
        names = [info.filename for info in public.infolist() if not info.is_dir()]
        expected = {info.filename for info in local.infolist() if not info.is_dir()}
        root = {name.split("/", 1)[0] for name in names}
        mapping = {name: name for name in names}
        if set(mapping) != expected and len(root) == 1 and all("/" in name for name in names):
            mapping = {name.split("/", 1)[1]: name for name in names}
        if len(names) != len(expected) or set(mapping) != expected:
            raise ValueError("The public archive does not contain the exact tagged file set.")
        for name, zipped in mapping.items():
            if public.getinfo(zipped).file_size != local.getinfo(name).file_size or public.read(
                zipped
            ) != local.read(name):
                raise ValueError(f"The public archive differs from the tagged file {name}.")
    return {
        "github_url": github,
        "release_url": release["html_url"],
        "released_at": release["published_at"],
        "doi": record["doi"],
        "zenodo_url": f"https://zenodo.org/records/{record_id}",
        "archived_at": record["created"],
    }
