"""Configuration-driven end-to-end retrieval runner."""

import json
import logging
import random
import statistics
import time
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, cast

from scirag.datasets import (
    HiChunkLoader,
    LitQA2Loader,
    PeerQALoader,
    QASPERLoader,
    SciDocBenchLoader,
    load_relation_annotations,
)
from scirag.evaluation import aggregate_query_metrics, evaluate_query
from scirag.evaluation.qa import (
    MultipleChoicePrompt,
    attribution_metrics,
    make_multiple_choice_prompt,
    parse_attribution_response,
    parse_multiple_choice_answer,
    token_f1,
    unsupported_answer_rate,
)
from scirag.experiments.registry import make_embedder, make_index, make_unitizer
from scirag.experiments.tracker import RunTracker
from scirag.generation import BailianQAGenerator, QAGenerator, TransformersQAGenerator
from scirag.indexing import BM25Index, DenseIndex
from scirag.relations import EvidenceGraph, build_relations, drop_relation_noise
from scirag.retrieval import (
    BaseRetriever,
    BM25Retriever,
    DenseRetriever,
    DiversityTokenBudgetPacker,
    HierarchicalAutoMergePacker,
    HybridRetriever,
    QwenReranker,
    TokenBudgetPacker,
)
from scirag.schemas import Query, RelationType
from scirag.utils import content_hash, load_config, set_global_seed
from scirag.utils.logging import configure_logging

LOGGER = logging.getLogger(__name__)


def run(config: dict[str, Any], data_root: Path, index_output: Path | None = None, qa_generator: QAGenerator | None = None) -> dict[str, Any]:
    """Run unitization, indexing, retrieval and evaluation for one split."""
    experiment = config.get("experiment", {})
    dataset_config = config.get("dataset", {})
    dataset_name = str(dataset_config.get("name", "qasper"))
    split = str(dataset_config.get("split", "validation"))
    stage = str(experiment.get("stage", "development"))
    if split == "test" and stage != "final-test":
        raise ValueError("test split requires experiment.stage=final-test")
    if stage == "final-test" and split != "test":
        raise ValueError("experiment.stage=final-test requires dataset.split=test")
    seed = int(experiment.get("seed", 42))
    embedding_config = config.get("embedding", {})
    embedding_provider = str(embedding_config.get("provider", "")).lower()
    embedding_model = str(embedding_config.get("model_name", ""))
    seed_torch = embedding_provider not in {"bailian", "dashscope"} and embedding_model not in {"", "hash-embedder", "bailian", "dashscope", "env"}
    set_global_seed(seed, bool(experiment.get("deterministic", True)), seed_torch=seed_torch)
    load_started = time.perf_counter()
    loader = {"qasper": QASPERLoader(), "litqa2": LitQA2Loader(), "peerqa": PeerQALoader(), "hichunk": HiChunkLoader(), "scidocbench": SciDocBenchLoader()}.get(dataset_name)
    if loader is None:
        raise ValueError(f"unknown dataset: {dataset_name}")
    bundle = loader.load(data_root / dataset_name, split)
    evaluation_config = config.get("evaluation", {})
    if bool(evaluation_config.get("answerable_only", False)):
        original_query_count = len(bundle.queries)
        bundle.queries = [query for query in bundle.queries if query.answer not in (None, "", "unanswerable")]
        bundle.metadata.update(
            {
                "answerable_only": True,
                "original_query_count": original_query_count,
                "excluded_query_count": original_query_count - len(bundle.queries),
            }
        )
    query_manifest_value = evaluation_config.get("query_manifest")
    if query_manifest_value not in (None, ""):
        query_manifest_path = Path(str(query_manifest_value))
        query_manifest = json.loads(query_manifest_path.read_text(encoding="utf-8"))
        partition = str(evaluation_config.get("query_manifest_partition", "holdout"))
        split_payload = query_manifest.get("split")
        if not isinstance(split_payload, dict):
            raise ValueError("query manifest has no split object")
        query_ids = split_payload.get(f"{partition}_query_ids")
        if not isinstance(query_ids, list) or not query_ids:
            raise ValueError(f"query manifest has no non-empty {partition}_query_ids")
        requested_ids = {str(query_id) for query_id in query_ids}
        available_ids = {query.id for query in bundle.queries}
        missing_ids = requested_ids - available_ids
        if missing_ids:
            raise ValueError(
                f"query manifest references {len(missing_ids)} unavailable queries"
            )
        bundle.queries = [query for query in bundle.queries if query.id in requested_ids]
        bundle.metadata.update(
            {
                "query_manifest": str(query_manifest_path),
                "query_manifest_partition": partition,
                "query_manifest_hash": content_hash(query_manifest),
                "query_manifest_query_count": len(bundle.queries),
            }
        )
    max_queries = int(evaluation_config.get("max_queries", 0))
    if max_queries < 0:
        raise ValueError("evaluation.max_queries must be non-negative")
    if max_queries and len(bundle.queries) > max_queries:
        original_query_count = len(bundle.queries)
        sampling_method = str(evaluation_config.get("query_sampling", "prefix")).lower()
        if sampling_method == "random":
            sample_seed = int(evaluation_config.get("query_sample_seed", seed))
            sampled_indices = sorted(random.Random(sample_seed).sample(range(original_query_count), max_queries))
            bundle.queries = [bundle.queries[index] for index in sampled_indices]
            bundle.metadata.update(
                {
                    "query_limit": max_queries,
                    "unlimited_query_count": original_query_count,
                    "query_sampling": "random",
                    "query_sample_seed": sample_seed,
                }
            )
        elif sampling_method == "prefix":
            bundle.metadata.update(
                {
                    "query_limit": max_queries,
                    "unlimited_query_count": original_query_count,
                    "query_sampling": "prefix",
                }
            )
            bundle.queries = bundle.queries[:max_queries]
        else:
            raise ValueError(f"unknown query sampling method: {sampling_method}")
    load_ms = (time.perf_counter() - load_started) * 1000
    annotation_path = _resolve_annotation_path(dataset_config.get("relation_annotations"), data_root, dataset_name)
    if annotation_path is not None:
        annotations = load_relation_annotations(annotation_path)
        bundle.queries = [
            query.model_copy(update={"metadata": {**query.metadata, "required_relations": annotations[query.id], "relation_annotation_source": str(annotation_path), "relation_annotation_available": True}})
            if query.id in annotations
            else query
            for query in bundle.queries
        ]
        bundle.metadata["relation_annotations"] = str(annotation_path)
    unitizer = make_unitizer(config.get("unitization", {}))
    all_units = []
    unitization_started = time.perf_counter()
    for document in bundle.documents:
        relation_cfg = config.get("unitization", {}).get("relations", {})
        relations = build_relations(document, structural=bool(relation_cfg.get("structural", True)), cross_reference=bool(relation_cfg.get("cross_reference", True)), scientific_semantic=bool(relation_cfg.get("scientific_semantic", True)))
        noise_fraction = float(config.get("unitization", {}).get("relation_noise_fraction", 0.0))
        if noise_fraction:
            noise_type_value = config.get("unitization", {}).get("relation_noise_type")
            noise_type = RelationType(noise_type_value) if noise_type_value else None
            relations = drop_relation_noise(relations, noise_fraction, seed=seed, relation_type=noise_type)
        all_units.extend(unitizer.build(document, EvidenceGraph(relations)))
    unitization_ms = (time.perf_counter() - unitization_started) * 1000
    embedder = make_embedder(config.get("embedding", {}))
    retrieval_config = dict(config.get("retrieval", {}))
    retrieval_config["metadata"] = {**retrieval_config.get("metadata", {}), "config_hash": content_hash(config)}
    indexing_started = time.perf_counter()
    retrieval_type = str(config.get("retrieval", {}).get("type", "dense")).lower()
    retriever: BaseRetriever
    if retrieval_type == "hybrid":
        dense_index = make_index({**retrieval_config, "type": "dense"}, embedder)
        sparse_index = make_index({**retrieval_config, "type": "bm25"}, embedder)
        dense_index.build(all_units)
        sparse_index.build(all_units)
        retriever = HybridRetriever(DenseRetriever(cast(DenseIndex, dense_index)), BM25Retriever(cast(BM25Index, sparse_index)))
        if index_output is not None:
            dense_index.save(index_output / "dense")
            sparse_index.save(index_output / "bm25")
    else:
        index = make_index(retrieval_config, embedder)
        index.build(all_units)
        retriever = BM25Retriever(cast(BM25Index, index)) if retrieval_type in {"bm25", "sparse"} else DenseRetriever(cast(DenseIndex, index))
        if index_output is not None:
            index.save(index_output)
    indexing_ms = (time.perf_counter() - indexing_started) * 1000
    query_encoding_ms = 0.0
    query_vectors: dict[str, Any] = {}
    if retrieval_type in {"dense", "hybrid"} and bundle.queries:
        query_encoding_started = time.perf_counter()
        encoded_queries = embedder.encode_queries([query.text for query in bundle.queries])
        query_vectors = {query.id: encoded_queries[index] for index, query in enumerate(bundle.queries)}
        query_encoding_ms = (time.perf_counter() - query_encoding_started) * 1000
    budgets = config.get("evaluation", {}).get("token_budgets", [512, 1024, 2048, 4096])
    qa_config = config.get("qa", {})
    if qa_generator is None and bool(qa_config.get("enabled", False)):
        if str(qa_config.get("provider", "")).lower() in {"bailian", "dashscope"}:
            qa_generator = BailianQAGenerator(model_name=qa_config.get("model_name"), endpoint=qa_config.get("endpoint"), api_key=qa_config.get("api_key"), max_new_tokens=int(qa_config.get("max_new_tokens", 256)), temperature=float(qa_config.get("temperature", 0.0)), timeout=float(qa_config.get("timeout", 120.0)), enable_thinking=bool(qa_config.get("enable_thinking", False)), system_prompt=qa_config.get("system_prompt"), cache_dir=qa_config.get("cache_dir"), retry_attempts=int(qa_config.get("retry_attempts", 6)), retry_backoff=float(qa_config.get("retry_backoff", 2.0)))
        else:
            qa_generator = TransformersQAGenerator(model_name=str(qa_config["model_name"]), device=qa_config.get("device"), max_new_tokens=int(qa_config.get("max_new_tokens", 256)), temperature=float(qa_config.get("temperature", 0.0)))
    qa_max_workers = int(qa_config.get("max_workers", 1)) if qa_generator is not None else 1
    if qa_max_workers <= 0:
        raise ValueError("qa.max_workers must be positive")
    qa_executor = ThreadPoolExecutor(max_workers=qa_max_workers, thread_name_prefix="scirag-qa") if qa_max_workers > 1 else None
    qa_continue_on_error = bool(qa_config.get("continue_on_error", False))
    qa_error_count = 0
    unit_texts = {unit.id: unit.text for unit in all_units}
    elements = {
        element.id: element
        for document in bundle.documents
        for element in document.elements
    }
    element_texts = {element_id: element.text for element_id, element in elements.items()}
    attribution_enabled = bool(config.get("qa", {}).get("attribution", {}).get("enabled", False))
    reranker_config = config.get("reranker", {})
    reranker = QwenReranker(model_name=str(reranker_config.get("model_name", "Qwen/Qwen3-Reranker-0.6B")), device=reranker_config.get("device")) if bool(reranker_config.get("enabled", False)) else None
    by_query: dict[int, list[dict[str, Any]]] = defaultdict(list)
    predictions: list[dict[str, object]] = []
    retrieval_latencies: list[float] = []
    packing_latencies: dict[int, list[float]] = defaultdict(list)
    try:
        for query in bundle.queries:
            qa_question, choice_prompt = (
                _make_qa_question(query, seed) if qa_generator is not None else (query.text, None)
            )
            start = time.perf_counter()
            top_k = int(config.get("retrieval", {}).get("top_k", 50))
            document_scope = str(config.get("retrieval", {}).get("document_scope", "global")).lower()
            allowed_document_ids = {query.document_id} if document_scope in {"query_document", "document", "local"} else None
            if query.id in query_vectors and isinstance(retriever, DenseRetriever):
                ranked = retriever.retrieve_vector(query, query_vectors[query.id], top_k, allowed_document_ids)
            elif query.id in query_vectors and isinstance(retriever, HybridRetriever):
                ranked = retriever.retrieve_dense_vector(query, query_vectors[query.id], top_k, allowed_document_ids)
            else:
                ranked = retriever.retrieve(query, top_k, allowed_document_ids)
            if reranker is not None:
                ranked = reranker.rerank(query, ranked, unit_texts)
            elapsed = (time.perf_counter() - start) * 1000
            retrieval_latencies.append(elapsed)

            # Pack all budgets before dispatching QA calls. With qa.max_workers > 1,
            # only independent budget requests for this query run concurrently;
            # ranking, packing and result ordering remain deterministic.
            metrics_by_budget: dict[int, dict[str, Any]] = {}
            context_by_budget: dict[int, tuple[str, dict[str, dict[str, Any]], str]] = {}
            qa_futures: dict[int, Future[str]] = {}
            for budget_value in budgets:
                budget = int(budget_value)
                context_packer = _make_context_packer(
                    config.get("evaluation", {}).get("context_selection", {}),
                    budget,
                    elements,
                )
                packing_started = time.perf_counter()
                packed = context_packer.pack(list(ranked))
                packing_latencies[budget].append(
                    (time.perf_counter() - packing_started) * 1000
                )
                metrics_by_budget[budget] = dict(evaluate_query(query, ranked, budget, context_packer))
                if qa_generator is not None:
                    plain_context = "\n\n".join(unit_texts[result.unit_id] for result in packed.results if result.unit_id in unit_texts)
                    qa_context, packed_citation_map = _build_qa_context(packed.results, unit_texts, attribution_enabled)
                    context_by_budget[budget] = (qa_context, packed_citation_map, plain_context)
                    if qa_executor is not None:
                        qa_futures[budget] = qa_executor.submit(qa_generator.answer, qa_question, qa_context)

            for budget_value in budgets:
                budget = int(budget_value)
                metrics = metrics_by_budget[budget]
                qa_answer: str | None = None
                raw_qa_answer: str | None = None
                citation_labels: list[str] = []
                citation_element_ids: list[str] = []
                citation_map: dict[str, dict[str, Any]] = {}
                invalid_citation_count = 0
                qa_error: str | None = None
                predicted_choice_index: int | None = None
                if qa_generator is not None:
                    qa_context, citation_map, plain_context = context_by_budget[budget]
                    try:
                        raw_qa_answer = qa_futures[budget].result() if qa_executor is not None else qa_generator.answer(qa_question, qa_context)
                    except Exception as exc:
                        if not qa_continue_on_error:
                            raise
                        qa_error_count += 1
                        qa_error = f"{type(exc).__name__}: {exc}"
                        raw_qa_answer = ""
                    if attribution_enabled:
                        parsed = parse_attribution_response(raw_qa_answer)
                        qa_answer = parsed.answer
                        citation_labels = list(parsed.citation_labels)
                        valid_labels = [label for label in citation_labels if label in citation_map]
                        invalid_citation_count = len(citation_labels) - len(valid_labels)
                        citation_element_ids = _citation_elements(valid_labels, citation_map)
                        citation_metrics_row = attribution_metrics(query.gold_element_ids, citation_element_ids)
                        metrics.update(citation_metrics_row)
                        metrics.update(
                            {
                                "citation_labels": len(valid_labels),
                                "invalid_citation_count": invalid_citation_count,
                                "citation_emission_rate": float(bool(valid_labels)),
                                "invalid_citation_rate": invalid_citation_count / len(citation_labels) if citation_labels else 0.0,
                            }
                        )
                        gold_element_ids = set(query.gold_element_ids)
                        cited_units = [citation_map[label] for label in valid_labels]
                        relevant_citation_units = sum(
                            bool(gold_element_ids & set(unit.get("element_ids", []))) for unit in cited_units
                        )
                        unit_precision = relevant_citation_units / len(cited_units) if cited_units else 0.0
                        unit_covered_gold = {
                            str(element_id)
                            for unit in cited_units
                            for element_id in unit.get("element_ids", [])
                            if element_id in gold_element_ids
                        }
                        unit_recall = len(unit_covered_gold) / len(gold_element_ids) if gold_element_ids else 0.0
                        unit_f1 = (
                            2 * unit_precision * unit_recall / (unit_precision + unit_recall)
                            if unit_precision + unit_recall
                            else 0.0
                        )
                        metrics.update(
                            {
                                "citation_unit_precision": unit_precision,
                                "citation_unit_recall": unit_recall,
                                "citation_unit_f1": unit_f1,
                            }
                        )
                    else:
                        qa_answer = raw_qa_answer
                    gold_evidence = "\n\n".join(element_texts[element_id] for element_id in query.gold_element_ids if element_id in element_texts)
                    predicted_choice_index = (
                        parse_multiple_choice_answer(qa_answer or "", choice_prompt)
                        if choice_prompt is not None
                        else None
                    )
                    answer_for_f1 = qa_answer or ""
                    if choice_prompt is not None:
                        metrics["mc_accuracy"] = float(
                            predicted_choice_index == choice_prompt.gold_index
                        )
                        if predicted_choice_index is not None:
                            source_index = choice_prompt.source_indices[predicted_choice_index]
                            answer_for_f1 = choice_prompt.options[source_index]
                    metrics.update({"answer_f1": token_f1(answer_for_f1, query.answer or ""), "evidence_f1": token_f1(plain_context, gold_evidence), "unsupported_answer_rate": unsupported_answer_rate([(answer_for_f1, plain_context)]), "qa_request_failed": float(qa_error is not None)})
                row: dict[str, Any] = dict(metrics)
                row["query_id"] = query.id
                row["budget"] = budget
                row["latency_ms"] = elapsed
                by_query[budget].append(row)
                prediction: dict[str, object] = {"query_id": query.id, "budget": budget, "query_metadata": query.metadata, "results": [result.model_dump(mode="json") for result in ranked], "metrics": row}
                if qa_answer is not None:
                    prediction["answer"] = qa_answer
                if attribution_enabled and raw_qa_answer is not None:
                    prediction["raw_answer"] = raw_qa_answer
                    prediction["citation_labels"] = citation_labels
                    prediction["citation_element_ids"] = citation_element_ids
                    prediction["citation_map"] = citation_map
                if choice_prompt is not None:
                    prediction["choice_order"] = list(choice_prompt.source_indices)
                    prediction["gold_choice_label"] = choice_prompt.gold_label
                    prediction["predicted_choice_label"] = (
                        chr(ord("A") + predicted_choice_index)
                        if predicted_choice_index is not None
                        else None
                    )
                if qa_error is not None:
                    prediction["qa_error"] = qa_error
                predictions.append(prediction)
    finally:
        if qa_executor is not None:
            qa_executor.shutdown(wait=True)
    aggregates = {str(budget): aggregate_query_metrics(rows) for budget, rows in by_query.items()}
    timing = {
        "load_ms": load_ms,
        "unitization_ms": unitization_ms,
        "indexing_ms": indexing_ms,
        "query_encoding_ms": query_encoding_ms,
        "retrieval_p50_ms": statistics.median(retrieval_latencies) if retrieval_latencies else 0.0,
        "retrieval_p95_ms": _percentile(retrieval_latencies, 0.95),
        "packing_latency_ms_by_budget": {
            str(budget): {
                "p50": statistics.median(values) if values else 0.0,
                "p95": _percentile(values, 0.95),
                "mean": statistics.fmean(values) if values else 0.0,
            }
            for budget, values in sorted(packing_latencies.items())
        },
        "unit_count": len(all_units),
        "query_count": len(bundle.queries),
        "average_unit_tokens": sum(unit.token_count for unit in all_units) / max(len(all_units), 1),
        "qa_error_count": qa_error_count,
    }
    return {"aggregates": aggregates, "predictions": predictions, "unit_count": len(all_units), "query_count": len(bundle.queries), "dataset": bundle.metadata, "index_path": str(index_output) if index_output is not None else None, "timing": timing}


def _make_qa_question(query: Query, seed: int) -> tuple[str, MultipleChoicePrompt | None]:
    """Add LitQA2 choices only at generation time, never to retrieval."""
    if query.question_type != "multiple_choice":
        return query.text, None
    raw_options = query.metadata.get("answer_options")
    if not isinstance(raw_options, list):
        return query.text, None
    options = [str(option) for option in raw_options]
    prompt = make_multiple_choice_prompt(query.text, options, query_id=query.id, seed=seed)
    return prompt.text, prompt


def _percentile(values: list[float], percentile: float) -> float:
    """Return a deterministic nearest-rank percentile for timing values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(percentile * (len(ordered) - 1)))
    return ordered[index]


def _resolve_annotation_path(value: object, data_root: Path, dataset_name: str) -> Path | None:
    """Resolve an optional relation annotation path without implicit downloads."""
    if value in (None, ""):
        return None
    requested = Path(str(value))
    candidates = [requested]
    if not requested.is_absolute():
        candidates.extend(
            (
                data_root / dataset_name / requested,
                data_root / "annotations" / "sciunit_rel" / requested,
                data_root.parent / "annotations" / "sciunit_rel" / requested,
            )
        )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"relation annotation file not found; checked: {', '.join(str(path) for path in candidates)}")


def _make_context_packer(
    config: dict[str, Any],
    budget: int,
    elements: dict[str, Any] | None = None,
) -> TokenBudgetPacker:
    """Build the configured, gold-independent context selection policy."""
    method = str(config.get("method", "ranked")).lower()
    if method == "ranked":
        return TokenBudgetPacker(budget)
    if method in {"coverage_mmr", "diversity"}:
        return DiversityTokenBudgetPacker(
            budget,
            float(config.get("relevance_weight", 0.75)),
            int(config.get("rank_constant", 60)),
        )
    if method in {"hierarchical_auto_merge", "hichunk_style_auto_merge"}:
        if elements is None:
            raise ValueError("hierarchical auto-merge requires document elements")
        return HierarchicalAutoMergePacker(budget, elements)
    raise ValueError(f"unknown context selection method: {method}")


def _build_qa_context(results: list[Any], unit_texts: dict[str, str], attribution_enabled: bool) -> tuple[str, dict[str, dict[str, Any]]]:
    """Format selected units and return a local citation-label map."""
    if not attribution_enabled:
        return "\n\n".join(unit_texts[result.unit_id] for result in results if result.unit_id in unit_texts), {}
    blocks: list[str] = []
    citation_map: dict[str, dict[str, Any]] = {}
    for index, result in enumerate(results, start=1):
        label = f"E{index}"
        element_ids = list(result.element_ids)
        citation_map[label] = {
            "unit_id": result.unit_id,
            "element_ids": element_ids,
            "rank": result.rank,
        }
        source_ids = ", ".join(element_ids) if element_ids else "none"
        text = unit_texts.get(result.unit_id, "")
        blocks.append(f"[Evidence {label} | source elements: {source_ids}]\n{text}")
    return "\n\n".join(blocks), citation_map


def _citation_elements(labels: list[str], citation_map: dict[str, dict[str, Any]]) -> list[str]:
    """Expand valid evidence-block labels into ordered, unique element IDs."""
    element_ids: list[str] = []
    for label in labels:
        for element_id in citation_map[label].get("element_ids", []):
            if element_id not in element_ids:
                element_ids.append(str(element_id))
    return element_ids


def main() -> None:
    """CLI entry point."""
    parser = ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    args = parser.parse_args()
    config = load_config(args.config)
    run_id = str(config.get("experiment", {}).get("name", args.config.stem))
    tracker = RunTracker(args.output_root, run_id, config)
    configure_logging(tracker.path / "run.log", level=getattr(logging, args.log_level))
    result = run(config, args.data_root, tracker.path / "index")
    tracker.save_metrics(result["aggregates"])
    tracker.save_predictions(result["predictions"])
    tracker.save_timing(
        {
            **result["timing"],
            "budgets": list(result["aggregates"].keys()),
            "index_path": result["index_path"],
            "dataset_metadata": result["dataset"],
        }
    )
    LOGGER.info("completed %s: %s units, %s queries", run_id, result["unit_count"], result["query_count"])


if __name__ == "__main__":
    main()
