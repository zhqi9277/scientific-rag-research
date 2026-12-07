"""Alibaba Cloud Model Studio (Bailian) embedding adapter."""

import hashlib
import http.client
import json
import logging
import socket
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from scirag.utils import first_env

from .base import BaseEmbedder

LOGGER = logging.getLogger(__name__)


class BailianEmbedder(BaseEmbedder):
    """Call a Bailian embedding model through its HTTP API.

    Both Bailian's OpenAI-compatible endpoint and the native DashScope REST
    response shape are supported. API credentials are resolved from the
    process environment or the project-root ``.env``.
    """

    def __init__(
        self,
        model_name: str | None = None,
        *,
        endpoint: str | None = None,
        api_key: str | None = None,
        api_style: str | None = None,
        query_endpoint: str | None = None,
        query_api_style: str | None = None,
        batch_size: int = 16,
        max_workers: int | None = None,
        timeout: float = 120.0,
        normalize: bool = True,
        query_text_type: str | None = None,
        query_instruct: str | None = None,
        document_text_type: str | None = None,
        cache_dir: str | Path | None = None,
        retry_attempts: int = 6,
        retry_backoff: float = 2.0,
    ) -> None:
        env_model = first_env("BAILIAN_EMBEDDING_MODEL", "DASHSCOPE_EMBEDDING_MODEL")
        self.model_name = model_name if model_name and model_name not in {"bailian", "env"} else env_model or "text-embedding-v4"
        self.api_key = api_key or first_env("BAILIAN_API_KEY", "DASHSCOPE_API_KEY")
        self.api_style = (api_style or first_env("BAILIAN_API_STYLE", "DASHSCOPE_API_STYLE") or "openai").lower()
        if self.api_style not in {"openai", "native"}:
            raise ValueError("api_style must be 'openai' or 'native'")
        self.endpoint = endpoint or self._configured_endpoint(self.api_style)
        self.query_api_style = (query_api_style or self.api_style).lower()
        if self.query_api_style not in {"openai", "native"}:
            raise ValueError("query_api_style must be 'openai' or 'native'")
        self.query_endpoint = query_endpoint or (
            self.endpoint if self.query_api_style == self.api_style else self._configured_endpoint(self.query_api_style)
        )
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        configured_workers = max_workers or int(first_env("BAILIAN_MAX_WORKERS", "DASHSCOPE_MAX_WORKERS") or "4")
        if configured_workers <= 0:
            raise ValueError("max_workers must be positive")
        # DashScope text-embedding models currently accept at most ten texts
        # per request, including through the OpenAI-compatible endpoint.
        self.batch_size = min(batch_size, 10)
        self.max_workers = configured_workers
        self.timeout = timeout
        self.normalize = normalize
        self.query_text_type = _validate_text_type(query_text_type, "query_text_type")
        self.query_instruct = _validate_instruct(query_instruct)
        self.document_text_type = _validate_text_type(document_text_type, "document_text_type")
        if self.query_text_type is not None and self.query_api_style != "native":
            raise ValueError("Bailian query_text_type requires query_api_style='native'; the OpenAI-compatible endpoint does not expose this parameter")
        if self.query_instruct is not None and self.query_text_type != "query":
            raise ValueError("Bailian query_instruct requires query_text_type='query'")
        if self.query_instruct is not None and self.query_api_style != "native":
            raise ValueError("Bailian query_instruct requires query_api_style='native'")
        if self.document_text_type is not None and self.api_style != "native":
            raise ValueError("Bailian document_text_type requires api_style='native'")
        if retry_attempts <= 0:
            raise ValueError("retry_attempts must be positive")
        if retry_backoff < 0:
            raise ValueError("retry_backoff must be non-negative")
        self.retry_attempts = retry_attempts
        self.retry_backoff = retry_backoff
        self._cache_path = Path(cache_dir) / "embeddings.sqlite3" if cache_dir else None
        self._cache_lock = threading.Lock()
        self._cache_connection: sqlite3.Connection | None = None
        if self._cache_path is not None:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._cache_connection = sqlite3.connect(self._cache_path, check_same_thread=False)
            self._cache_connection.execute(
                "CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, dimension INTEGER NOT NULL, vector BLOB NOT NULL)"
            )
            self._cache_connection.commit()

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode document-side texts for backward compatibility."""
        return self.encode_documents(texts)

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Encode database texts with the configured document role."""
        return self._encode(texts, self.document_text_type, endpoint=self.endpoint, api_style=self.api_style)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        """Encode search queries with the configured query role."""
        return self._encode(
            texts,
            self.query_text_type,
            endpoint=self.query_endpoint,
            api_style=self.query_api_style,
            instruct=self.query_instruct,
        )

    @staticmethod
    def _configured_endpoint(api_style: str) -> str:
        """Resolve the endpoint for one Bailian transport style."""
        if api_style == "native":
            native_endpoint = first_env("BAILIAN_NATIVE_EMBEDDING_ENDPOINT", "DASHSCOPE_NATIVE_EMBEDDING_ENDPOINT")
            return native_endpoint or "https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding/text-embedding"
        configured_endpoint = first_env("BAILIAN_EMBEDDING_ENDPOINT", "DASHSCOPE_EMBEDDING_ENDPOINT")
        if configured_endpoint:
            return configured_endpoint
        base_url = first_env("BAILIAN_BASE_URL", "DASHSCOPE_BASE_URL") or "https://dashscope.aliyuncs.com/compatible-mode/v1"
        return base_url.rstrip("/") + "/embeddings"

    def _encode(
        self,
        texts: Sequence[str],
        text_type: str | None,
        *,
        endpoint: str,
        api_style: str,
        instruct: str | None = None,
    ) -> np.ndarray:
        """Encode texts in deterministic batches and return a float32 matrix."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        normalized_texts = [str(text) for text in texts]
        vectors: list[np.ndarray | None] = [None] * len(normalized_texts)
        missing_texts: list[str] = []
        missing_positions: dict[str, list[int]] = {}
        for index, text in enumerate(normalized_texts):
            key = self._cache_key(text, text_type, endpoint=endpoint, api_style=api_style, instruct=instruct)
            cached = self._cache_get(key)
            if cached is not None:
                vectors[index] = cached
            elif key not in missing_positions:
                missing_positions[key] = []
                missing_texts.append(text)
            missing_positions.setdefault(key, []).append(index)

        if missing_texts and not self.api_key:
            raise RuntimeError("BailianEmbedder requires BAILIAN_API_KEY or DASHSCOPE_API_KEY in .env")
        batches = [missing_texts[start : start + self.batch_size] for start in range(0, len(missing_texts), self.batch_size)]
        if self.max_workers == 1 or len(batches) == 1:
            for batch in batches:
                self._materialize_batch(
                    batch,
                    self._request(batch, text_type, endpoint, api_style, instruct=instruct),
                    vectors,
                    missing_positions,
                    text_type,
                    endpoint,
                    api_style,
                    instruct,
                )
        else:
            with ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="bailian-embed") as pool:
                futures = {
                    pool.submit(self._request, batch, text_type, endpoint, api_style, instruct=instruct): batch
                    for batch in batches
                }
                for future in as_completed(futures):
                    batch = futures[future]
                    self._materialize_batch(
                        batch,
                        future.result(),
                        vectors,
                        missing_positions,
                        text_type,
                        endpoint,
                        api_style,
                        instruct,
                    )
        if any(vector is None for vector in vectors):
            raise RuntimeError("Bailian embedding response could not be aligned with input texts")
        return np.asarray(vectors, dtype=np.float32)

    def _materialize_batch(
        self,
        texts: list[str],
        response: dict[str, Any],
        vectors: list[np.ndarray | None],
        missing_positions: dict[str, list[int]],
        text_type: str | None,
        endpoint: str,
        api_style: str,
        instruct: str | None,
    ) -> None:
        """Align one completed batch, then persist it before processing another batch."""
        rows = _embedding_rows(response)
        if len(rows) != len(texts):
            raise RuntimeError(f"Bailian embedding response returned {len(rows)} vectors for {len(texts)} texts")
        cache_rows: list[tuple[str, int, bytes]] = []
        for text, row in zip(texts, rows):
            value = np.asarray(row, dtype=np.float32)
            if value.ndim != 1:
                raise RuntimeError("Bailian embedding response contains a non-vector embedding")
            if self.normalize:
                value = np.asarray(value / max(float(np.linalg.norm(value)), 1e-12), dtype=np.float32)
            key = self._cache_key(text, text_type, endpoint=endpoint, api_style=api_style, instruct=instruct)
            for position in missing_positions[key]:
                vectors[position] = value.copy()
            cache_rows.append((key, int(value.shape[0]), value.tobytes()))
        self._cache_put_many(cache_rows)

    def _cache_key(
        self,
        text: str,
        text_type: str | None = None,
        *,
        endpoint: str | None = None,
        api_style: str | None = None,
        instruct: str | None = None,
    ) -> str:
        """Return a secret-free cache key bound to the endpoint/model settings."""
        # ``document`` is the API default, so preserve existing document-vector
        # cache entries while keeping query vectors isolated from them.
        role = "" if text_type in {None, "document"} else text_type
        parts = [endpoint or self.endpoint, self.model_name, api_style or self.api_style, str(self.normalize)]
        if role:
            parts.append(role)
        if instruct is not None:
            parts.extend(("instruct", instruct))
        parts.append(text)
        identity = "\0".join(parts)
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> np.ndarray | None:
        if self._cache_connection is None:
            return None
        with self._cache_lock:
            row = self._cache_connection.execute("SELECT dimension, vector FROM embeddings WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        dimension, payload = row
        value = np.frombuffer(payload, dtype=np.float32).copy()
        if value.shape != (int(dimension),):
            LOGGER.warning("ignoring malformed Bailian embedding cache row %s", key)
            return None
        return value

    def _cache_put_many(self, rows: list[tuple[str, int, bytes]]) -> None:
        if self._cache_connection is None or not rows:
            return
        with self._cache_lock:
            self._cache_connection.executemany(
                "INSERT OR REPLACE INTO embeddings(key, dimension, vector) VALUES (?, ?, ?)", rows
            )
            self._cache_connection.commit()

    def _request(
        self,
        texts: list[str],
        text_type: str | None = None,
        endpoint: str | None = None,
        api_style: str | None = None,
        instruct: str | None = None,
    ) -> dict[str, Any]:
        """Send one embedding batch and decode the JSON response."""
        request_style = api_style or self.api_style
        if instruct is not None and request_style != "native":
            raise ValueError("Bailian instruct requires the native DashScope endpoint")
        if instruct is not None and text_type != "query":
            raise ValueError("Bailian instruct requires text_type='query'")
        if request_style == "native":
            body: dict[str, Any] = {"model": self.model_name, "input": {"texts": texts}}
        else:
            body = {"model": self.model_name, "input": texts}
        parameters: dict[str, str] = {}
        if text_type is not None:
            parameters["text_type"] = text_type
        if instruct is not None:
            parameters["instruct"] = instruct
        if parameters:
            body["parameters"] = parameters
        request = urllib.request.Request(
            endpoint or self.endpoint,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(self.retry_attempts):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
                detail_lower = detail.lower()
                # DashScope has returned transient backend failures as HTTP
                # 400 (rather than 5xx), including the exact
                # ``Receive batching backend response failed`` message. Treat
                # these service-internal responses like other retryable
                # failures; the request body is valid and retrying is safe.
                transient_detail = (
                    "already running" in detail_lower
                    or "internalerror.algo" in detail_lower
                    or "internalerror" in detail_lower
                    or "receive batching backend response failed" in detail_lower
                )
                retryable_code = exc.code in {408, 429, 500, 502, 503, 504} or (exc.code == 400 and transient_detail)
                if not retryable_code or attempt == self.retry_attempts - 1:
                    raise RuntimeError(f"Bailian embedding request failed with HTTP {exc.code}: {detail}") from exc
                last_error = RuntimeError(f"HTTP {exc.code}: {detail}")
            except (urllib.error.URLError, TimeoutError, http.client.IncompleteRead, ConnectionResetError, socket.gaierror, OSError) as exc:
                if attempt == self.retry_attempts - 1:
                    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
                    raise RuntimeError(f"Bailian embedding request failed: {reason}") from exc
                last_error = exc
            delay = min(self.retry_backoff * (2**attempt), 30.0)
            LOGGER.warning("Bailian embedding request failed (attempt %d/%d); retrying in %.1fs: %s", attempt + 1, self.retry_attempts, delay, last_error)
            time.sleep(delay)
        else:
            raise RuntimeError(f"Bailian embedding request failed after retries: {last_error}")
        if not isinstance(payload, dict):
            raise RuntimeError("Bailian embedding response must be a JSON object")
        if payload.get("code") or payload.get("error"):
            api_detail: Any = payload.get("message") or payload.get("error") or payload.get("code")
            raise RuntimeError(f"Bailian embedding API error: {api_detail}")
        return payload


def _validate_text_type(value: str | None, name: str) -> str | None:
    """Validate Bailian's optional query/document embedding role."""
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized not in {"query", "document"}:
        raise ValueError(f"{name} must be 'query', 'document', or None")
    return normalized


def _validate_instruct(value: str | None) -> str | None:
    """Reject blank Bailian query instructions while preserving prompt text."""
    if value is None:
        return None
    if not value.strip():
        raise ValueError("query_instruct must be a non-empty string")
    return value.strip()


def _embedding_rows(payload: dict[str, Any]) -> list[list[float]]:
    """Extract and order vectors from native or OpenAI-compatible responses."""
    data = payload.get("data")
    if isinstance(data, list):
        indexed = [(int(item.get("index", index)), item.get("embedding")) for index, item in enumerate(data) if isinstance(item, dict)]
        indexed.sort(key=lambda item: item[0])
        return [list(vector) for _, vector in indexed if isinstance(vector, list)]
    output = payload.get("output")
    embeddings = output.get("embeddings") if isinstance(output, dict) else None
    if isinstance(embeddings, list):
        indexed = [(int(item.get("text_index", index)), item.get("embedding")) for index, item in enumerate(embeddings) if isinstance(item, dict)]
        indexed.sort(key=lambda item: item[0])
        return [list(vector) for _, vector in indexed if isinstance(vector, list)]
    raise RuntimeError("Bailian embedding response contains no data or output.embeddings")
