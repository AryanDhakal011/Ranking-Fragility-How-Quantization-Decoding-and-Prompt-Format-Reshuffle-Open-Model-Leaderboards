import argparse
import json
import subprocess
from pathlib import Path

from rankfrag.design import TAG
from rankfrag.publication import RECEIPT, publication_append, verify_publication


def main():
    parser = argparse.ArgumentParser(description="Record the verified preregistration release and DOI.")
    parser.add_argument("repository", help="GitHub owner/repository")
    parser.add_argument("zenodo_record", help="Published version-specific Zenodo numeric record ID")
    args = parser.parse_args()
    if not args.zenodo_record.isdecimal() or args.repository.count("/") != 1:
        parser.error("Supply owner/repository and a numeric Zenodo record.")
    published = subprocess.check_output(
        ["git", "rev-parse", f"refs/tags/{TAG}^{{commit}}"], text=True
    ).strip()
    actual = verify_publication(published, TAG, args.repository, args.zenodo_record)
    receipt = {"github_repository": args.repository, "zenodo_record_id": args.zenodo_record, **actual}
    path = Path("prereg/PREREGISTRATION.md")
    original = subprocess.check_output(["git", "show", f"{TAG}:{path.as_posix()}"], text=True)
    annotated = original.rstrip("\n") + publication_append(receipt)
    if path.read_text(encoding="utf-8") not in {original, annotated}:
        raise ValueError("Restore the tagged protocol before appending the public timestamps.")
    RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    path.write_text(annotated, encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
