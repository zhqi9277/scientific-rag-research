"""Central factories for configuration-driven experiments."""

from typing import Any

from scirag.embedding import BailianEmbedder, BGEEmbedder, HashEmbedder, QwenEmbedder
from scirag.embedding.base import BaseEmbedder
from scirag.indexing import BM25Index, DenseIndex
from scirag.indexing.base import BaseIndex
from scirag.unitization import (
    ElementUnitizer,
    FixedUnitizer,
    HiChunkUnitizer,
    ParagraphUnitizer,
    ParentChildUnitizer,
    RecursiveUnitizer,
    SciUnitUnitizer,
    SectionUnitizer,
    SemanticUnitizer,
    Unitizer,
)


def make_unitizer(config: dict[str, Any]) -> Unitizer:
    """Construct a unitizer from the normalized ``unitization`` config."""
    method = str(config.get("method", "fixed")).lower().replace("-", "_")
    size = int(config.get("chunk_size", config.get("max_unit_tokens", 512)))
    if method in {"element", "atomic_element"}:
        return ElementUnitizer()
    if method == "fixed":
        return FixedUnitizer(size, int(config.get("overlap_tokens", 0)))
    if method == "recursive":
        return RecursiveUnitizer(size)
    if method == "paragraph":
        return ParagraphUnitizer()
    if method == "semantic":
        return SemanticUnitizer(float(config.get("similarity_threshold", 0.35)), size, int(config.get("min_chunk_size", 1)))
    if method in {"section", "section_aware"}:
        return SectionUnitizer(size)
    if method in {"parent_child", "parentchild"}:
        return ParentChildUnitizer(int(config.get("child_size", 256)), int(config.get("parent_size", 1024)))
    if method == "hichunk":
        return HiChunkUnitizer(chunk_size=size)
    if method == "sciunit":
        return SciUnitUnitizer(max_unit_tokens=int(config.get("max_unit_tokens", 768)), max_graph_hops=int(config.get("max_graph_hops", 2)), semantic_threshold=float(config.get("semantic_threshold", 0.0)), lambda_token=float(config.get("lambda_token", 0.2)), relation_weights=config.get("weights"), include_captions=bool(config.get("include_captions", True)), anchor_policy=str(config.get("anchor_policy", "all")), max_units_per_document=int(config["max_units_per_document"]) if config.get("max_units_per_document") is not None else None, deduplicate=bool(config.get("deduplicate", True)), require_structural_relations=bool(config.get("require_structural_relations", False)), selection_relation_weight=float(config.get("selection_relation_weight", 0.5)), selection_element_weight=float(config.get("selection_element_weight", 2.0)), preserve_anchor_coverage=bool(config.get("preserve_anchor_coverage", True)), anchor_first=bool(config.get("anchor_first", True)), retrieval_text_mode=str(config.get("retrieval_text_mode", "full")))
    raise ValueError(f"unknown unitizer method: {method}")


def make_embedder(config: dict[str, Any]) -> BaseEmbedder:
    """Construct the configured embedder, including a deterministic smoke-test option."""
    model = str(config.get("model_name", "hash-embedder"))
    if str(config.get("provider", "")).lower() in {"bailian", "dashscope"} or model.lower() in {"bailian", "dashscope"}:
        return BailianEmbedder(
            model_name=model,
            endpoint=config.get("endpoint"),
            api_key=config.get("api_key"),
            api_style=config.get("api_style"),
            query_endpoint=config.get("query_endpoint"),
            query_api_style=config.get("query_api_style"),
            batch_size=int(config.get("batch_size", 16)),
            max_workers=int(config.get("max_workers", 0)) or None,
            timeout=float(config.get("timeout", 120.0)),
            normalize=bool(config.get("normalize", True)),
            query_text_type=str(config["query_text_type"]) if config.get("query_text_type") is not None else None,
            query_instruct=str(config["query_instruct"]) if config.get("query_instruct") is not None else None,
            document_text_type=str(config["document_text_type"]) if config.get("document_text_type") is not None else None,
            cache_dir=config.get("cache_dir"),
            retry_attempts=int(config.get("retry_attempts", 6)),
            retry_backoff=float(config.get("retry_backoff", 2.0)),
        )
    if model == "hash-embedder":
        return HashEmbedder(int(config.get("dimension", 256)))
    if "Qwen3-Embedding" in model or config.get("type") == "qwen":
        return QwenEmbedder(model_name=model, batch_size=int(config.get("batch_size", 32)), max_length=int(config.get("max_length", 8192)), device=config.get("device"), normalize=bool(config.get("normalize", True)))
    if "bge" in model.lower() or config.get("type") == "bge":
        return BGEEmbedder(model_name=model, batch_size=int(config.get("batch_size", 32)), max_length=int(config.get("max_length", 8192)), device=config.get("device"), normalize=bool(config.get("normalize", True)))
    raise ValueError(f"unknown embedding model: {model}")


def make_index(config: dict[str, Any], embedder: BaseEmbedder) -> BaseIndex:
    """Construct dense or BM25 indexing backend."""
    kind = str(config.get("type", "dense")).lower()
    metadata = dict(config.get("metadata", {}))
    if kind == "dense":
        return DenseIndex(embedder, metadata=metadata)
    if kind in {"bm25", "sparse"}:
        return BM25Index(float(config.get("k1", 1.5)), float(config.get("b", 0.75)), metadata=metadata)
    raise ValueError(f"unknown index type: {kind}")
