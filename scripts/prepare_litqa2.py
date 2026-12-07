"""Stage the official LitQA2 public questions and split manifest.

The benchmark repository publishes questions and source identifiers, but not a
complete source-paper corpus. This script intentionally stages only those
official artifacts. A retrieval experiment must additionally provide
normalized ``documents.jsonl`` records under the same directory; the loader
will refuse a key-passage-only substitute.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import urllib.request
from pathlib import Path

_API_ROOT = "https://api.github.com/repos/Future-House/LAB-Bench/contents/LitQA2"
_PAPERQA_SPLITS_URL = "https://api.github.com/repos/Future-House/paper-qa/contents/docs/2024-10-16_litqa2-splits.json5?ref=main"
_FILES = {
    "litqa-v2-public.jsonl": "litqa-v2-public.jsonl",
    "litqa-v2-splits.json": "litqa-v2-splits.json",
    "task.py": "task.py",
}


def _download(name: str) -> bytes:
    url = f"{_API_ROOT}/{name}?ref=main"
    request = urllib.request.Request(url, headers={"User-Agent": "scientific-rag-research"})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.load(response)
    return base64.b64decode(payload["content"])


def _download_paperqa_split_ids() -> dict[str, list[str]]:
    request = urllib.request.Request(_PAPERQA_SPLITS_URL, headers={"User-Agent": "scientific-rag-research"})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.load(response)
    text = base64.b64decode(payload["content"]).decode("utf-8")
    result: dict[str, list[str]] = {}
    for split in ("train", "eval", "test"):
        marker = f"{split}:"
        start = text.find(marker)
        if start < 0:
            raise ValueError(f"PaperQA LitQA2 split manifest has no {split!r} section")
        start = text.find("question_ids:", start)
        end = text.find("]", start)
        if start < 0 or end < 0:
            raise ValueError(f"PaperQA LitQA2 split manifest has no {split!r} question_ids")
        result[split] = re.findall(r'"([0-9a-f-]{36})"', text[start:end])
    return result


def prepare(root: Path, *, force: bool = False) -> dict[str, object]:
    """Download official public files and return a provenance summary."""
    root.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, object]] = {}
    for remote_name, local_name in _FILES.items():
        path = root / local_name
        if path.exists() and not force:
            content = path.read_bytes()
            source = "existing"
        else:
            content = _download(remote_name)
            path.write_bytes(content)
            source = "github-api"
        files[local_name] = {
            "bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
            "source": source,
        }

    paperqa_split_path = root / "paperqa-litqa2-splits.json"
    if paperqa_split_path.exists() and not force:
        paperqa_splits = json.loads(paperqa_split_path.read_text(encoding="utf-8"))
        paperqa_source = "existing"
    else:
        paperqa_splits = _download_paperqa_split_ids()
        paperqa_split_path.write_text(json.dumps(paperqa_splits, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        paperqa_source = "github-api"

    records = [
        json.loads(line)
        for line in (root / "litqa-v2-public.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    split_manifest = json.loads((root / "litqa-v2-splits.json").read_text(encoding="utf-8"))
    public_ids = {str(row["id"]) for row in records}
    split_counts = {name: len(values) for name, values in split_manifest.items()}
    summary: dict[str, object] = {
        "dataset": "LitQA2",
        "repository": "Future-House/LAB-Bench",
        "subdirectory": "LitQA2",
        "question_count": len(records),
        "split_counts": split_counts,
        "public_question_ids_match_manifest": public_ids == {str(value) for value in split_manifest.get("public", [])},
        "open_source_question_count": sum(row.get("is_opensource") is True for row in records),
        "files": files,
        "paperqa_split_manifest": {
            "path": str(paperqa_split_path),
            "source": paperqa_source,
            "counts": {name: len(values) for name, values in paperqa_splits.items()},
        },
        "source_corpus_required": True,
        "source_corpus_path": str(root / "documents.jsonl"),
    }
    (root / "PROVENANCE.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/litqa2"))
    parser.add_argument("--force", action="store_true", help="redownload official files")
    args = parser.parse_args()
    summary = prepare(args.root, force=args.force)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
