"""Run artifact tracking."""

import platform
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, distributions, version
from pathlib import Path
from typing import Any

from scirag.utils import dump_config, first_env, write_json
from scirag.utils.git import git_commit


class RunTracker:
    """Persist config, provenance, metrics and predictions under one run ID."""

    def __init__(self, root: Path, run_id: str, config: dict[str, Any]) -> None:
        self.path = root / run_id
        self.path.mkdir(parents=True, exist_ok=True)
        dump_config(config, self.path / "config.yaml")
        experiment = config.get("experiment", {})
        dataset = config.get("dataset", {})
        unitization = config.get("unitization", {})
        embedding = config.get("embedding", {})
        retrieval = config.get("retrieval", {})
        qa = config.get("qa", {})
        embedding_model = embedding.get("model_name", "unknown")
        if str(embedding.get("provider", "")).lower() in {"bailian", "dashscope"} and str(embedding_model).lower() in {"bailian", "dashscope", "env"}:
            embedding_model = first_env("BAILIAN_EMBEDDING_MODEL", "DASHSCOPE_EMBEDDING_MODEL") or embedding_model
        qa_model = qa.get("model_name", "")
        qa_attribution = qa.get("attribution", {}) or {}
        if not qa_model and str(qa.get("provider", "")).lower() in {"bailian", "dashscope"}:
            qa_model = first_env("BAILIAN_CHAT_MODEL", "DASHSCOPE_CHAT_MODEL") or "qwen-plus"
        write_json(
            {
                "run_id": run_id,
                "experiment": experiment.get("name", run_id),
                "stage": experiment.get("stage", "development"),
                "seed": experiment.get("seed", 42),
                "timestamp": datetime.now(UTC).isoformat(),
                "git_commit": git_commit(root),
                "hostname": platform.node(),
                "device": embedding.get("device", "auto"),
                "dataset": dataset.get("name", "unknown"),
                "split": dataset.get("split", "unknown"),
                "unitizer": unitization.get("method", "unknown"),
                "embedding_model": embedding_model,
                "embedding_roles": {
                    "query_text_type": embedding.get("query_text_type"),
                    "query_instruct": embedding.get("query_instruct"),
                    "document_text_type": embedding.get("document_text_type"),
                },
                "embedding_transports": {
                    "document_api_style": embedding.get("api_style"),
                    "query_api_style": embedding.get("query_api_style", embedding.get("api_style")),
                },
                "retriever": retrieval.get("type", "unknown"),
                "qa_model": qa_model or None,
                "qa_temperature": qa.get("temperature"),
                "qa_max_new_tokens": qa.get("max_new_tokens"),
                "qa_attribution_enabled": bool(qa_attribution.get("enabled", False)),
                "token_budgets": config.get("evaluation", {}).get("token_budgets", []),
                "package_versions": _package_versions(),
                "python": sys.version,
                "config": config,
            },
            self.path / "metadata.json",
        )
        (self.path / "environment.txt").write_text(_environment_snapshot(), encoding="utf-8")

    def save_metrics(self, metrics: dict[str, Any]) -> None:
        """Save aggregate metrics."""
        write_json(metrics, self.path / "metrics.json")

    def save_predictions(self, predictions: list[dict[str, Any]]) -> None:
        """Save per-query prediction rows."""
        from scirag.utils import write_jsonl

        write_jsonl(predictions, self.path / "predictions.jsonl")

    def save_timing(self, timing: dict[str, Any]) -> None:
        """Save offline/online timing information."""
        write_json(timing, self.path / "timing.json")


def _package_versions() -> dict[str, str]:
    """Capture installed versions without importing optional heavyweight packages."""
    names = [
        "scientific-rag-research",
        "numpy",
        "pydantic",
        "PyYAML",
        "scikit-learn",
        "scipy",
        "networkx",
        "pytest",
        "ruff",
        "mypy",
        "torch",
        "transformers",
        "sentence-transformers",
        "faiss-cpu",
        "rank-bm25",
        "datasets",
        "docling",
    ]
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def _environment_snapshot() -> str:
    """Return a deterministic installed-package snapshot for each run."""
    installed = sorted(((dist.metadata["Name"] if "Name" in dist.metadata else ""), dist.version) for dist in distributions())
    return "".join(f"{name}=={package_version}\n" for name, package_version in installed if name)
