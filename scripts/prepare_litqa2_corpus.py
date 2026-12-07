"""Stage full-text source papers for the official public LitQA2 eval split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scirag.datasets.litqa2_corpus import prepare_litqa2_eval_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/litqa2"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()
    result = prepare_litqa2_eval_corpus(
        args.root,
        force=args.force,
        timeout=args.timeout,
        max_workers=args.max_workers,
    )
    summary_keys = (
        "official_eval_question_count",
        "staged_document_count",
        "mapped_evidence_question_count",
        "evaluable_query_count",
        "status_counts",
        "access_channel_counts",
    )
    print(json.dumps({key: result[key] for key in summary_keys}, indent=2))


if __name__ == "__main__":
    main()
