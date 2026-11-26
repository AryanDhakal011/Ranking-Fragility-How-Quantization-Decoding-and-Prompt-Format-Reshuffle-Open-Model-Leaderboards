from io import BytesIO
from zipfile import ZipFile

import httpx
import pytest

from rankfrag import publication


def make_zip(text, prefix=""):
    output = BytesIO()
    with ZipFile(output, "w") as archive:
        archive.writestr(f"{prefix}prereg/PREREGISTRATION.md", text)
    return output.getvalue()


@pytest.mark.parametrize("change", ["none", "tag", "archive"])
def test_publication_requires_exact_tag_and_snapshot(monkeypatch, change):
    tag = "prereg-v1"
    commit = "a" * 40
    remote_commit = "b" * 40 if change == "tag" else commit
    manifest = make_zip("frozen")

    def git(args, **_kwargs):
        if "ls-remote" in args:
            return f"{remote_commit}\trefs/tags/{tag}\n"
        return manifest

    def respond(request):
        if request.url.host == "api.github.com":
            return httpx.Response(
                200,
                json={
                    "tag_name": tag,
                    "published_at": "2026-11-25T00:00:00Z",
                    "html_url": "https://github.com/example/repo/releases/tag/prereg-v1",
                },
            )
        payload = {
            "doi": "10.5281/zenodo.1",
            "created": "2026-11-25T00:05:00Z",
            "files": [{"key": "example-repo-prereg-v1.zip"}],
        }
        if request.url.path.endswith("/content"):
            return httpx.Response(
                200, content=make_zip("other" if change == "archive" else "frozen", "example-repo/")
            )
        return httpx.Response(200, json=payload)

    client = httpx.Client
    monkeypatch.setattr(publication.subprocess, "check_output", git)
    monkeypatch.setattr(
        publication.httpx,
        "Client",
        lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs),
    )
    publication.verify_publication.cache_clear()
    if change == "none":
        proof = publication.verify_publication(commit, tag, "example/repo", "1")
        assert proof["doi"] == "10.5281/zenodo.1"
        assert "GitHub timestamp 2026-11-25" in publication.publication_append(proof)
    else:
        with pytest.raises(ValueError, match="differs"):
            publication.verify_publication(commit, tag, "example/repo", "1")
    publication.verify_publication.cache_clear()
