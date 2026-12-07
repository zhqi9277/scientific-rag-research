"""Alibaba Cloud Model Studio chat-completion adapter."""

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
from pathlib import Path
from typing import Any

from scirag.utils import first_env

from .base import QAGenerator

LOGGER = logging.getLogger(__name__)


class BailianQAGenerator(QAGenerator):
    """Generate evidence-grounded answers through Bailian's compatible API."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        endpoint: str | None = None,
        api_key: str | None = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        timeout: float = 120.0,
        enable_thinking: bool = False,
        system_prompt: str | None = None,
        cache_dir: str | Path | None = None,
        retry_attempts: int = 6,
        retry_backoff: float = 2.0,
    ) -> None:
        self.model_name = model_name or first_env("BAILIAN_CHAT_MODEL", "DASHSCOPE_CHAT_MODEL") or "qwen-plus"
        self.api_key = api_key or first_env("BAILIAN_API_KEY", "DASHSCOPE_API_KEY")
        configured_endpoint = endpoint or first_env("BAILIAN_CHAT_ENDPOINT", "DASHSCOPE_CHAT_ENDPOINT")
        if configured_endpoint:
            self.endpoint = configured_endpoint
        else:
            base_url = first_env("BAILIAN_BASE_URL", "DASHSCOPE_BASE_URL") or "https://dashscope.aliyuncs.com/compatible-mode/v1"
            self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.enable_thinking = enable_thinking
        self.system_prompt = system_prompt or "Answer the question directly and concisely using only the supplied scientific evidence. Do not include reasoning or meta-commentary; if the evidence is insufficient, say so briefly."
        if retry_attempts <= 0:
            raise ValueError("retry_attempts must be positive")
        if retry_backoff < 0:
            raise ValueError("retry_backoff must be non-negative")
        self.retry_attempts = retry_attempts
        self.retry_backoff = retry_backoff
        self._cache_path = Path(cache_dir) / "answers.sqlite3" if cache_dir else None
        self._cache_lock = threading.Lock()
        self._cache_connection: sqlite3.Connection | None = None
        if self._cache_path is not None:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._cache_connection = sqlite3.connect(self._cache_path, check_same_thread=False)
            self._cache_connection.execute("CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, answer TEXT NOT NULL)")
            self._cache_connection.commit()

    def answer(self, question: str, context: str) -> str:
        """Generate an answer using only the retrieved context."""
        cache_key = self._cache_key(question, context)
        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached
        if not self.api_key:
            raise RuntimeError("BailianQAGenerator requires BAILIAN_API_KEY or DASHSCOPE_API_KEY in .env")
        body = {
            "model": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_new_tokens,
            "enable_thinking": self.enable_thinking,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": f"Evidence:\n{context}\n\nQuestion: {question}"},
            ],
        }
        payload = self._request(body)
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise RuntimeError("Bailian chat response contains no choices")
        message = choices[0].get("message", {})
        content: Any = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            answer = content.strip()
        elif isinstance(content, list):
            answer = "".join(str(item.get("text", "")) if isinstance(item, dict) else str(item) for item in content).strip()
        else:
            raise RuntimeError("Bailian chat response contains no text content")
        self._cache_put(cache_key, answer)
        return answer

    def _request(self, body: dict[str, Any]) -> dict[str, Any]:
        """Send one chat request with bounded retries for transient failures."""
        request = urllib.request.Request(
            self.endpoint,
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
                if exc.code not in {408, 429, 500, 502, 503, 504} or attempt == self.retry_attempts - 1:
                    raise RuntimeError(f"Bailian chat request failed with HTTP {exc.code}: {detail}") from exc
                last_error = exc
            except (urllib.error.URLError, TimeoutError, http.client.IncompleteRead, ConnectionResetError, socket.gaierror, OSError) as exc:
                if attempt == self.retry_attempts - 1:
                    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
                    raise RuntimeError(f"Bailian chat request failed: {reason}") from exc
                last_error = exc
            delay = min(self.retry_backoff * (2**attempt), 30.0)
            LOGGER.warning("Bailian chat request failed (attempt %d/%d); retrying in %.1fs: %s", attempt + 1, self.retry_attempts, delay, last_error)
            time.sleep(delay)
        else:
            raise RuntimeError(f"Bailian chat request failed after retries: {last_error}")
        if not isinstance(payload, dict):
            raise RuntimeError("Bailian chat response must be a JSON object")
        if payload.get("error") or payload.get("code"):
            api_detail: Any = payload.get("message") or payload.get("error") or payload.get("code")
            raise RuntimeError(f"Bailian chat API error: {api_detail}")
        return payload

    def _cache_key(self, question: str, context: str) -> str:
        """Return a secret-free key for one fixed prompt configuration."""
        identity = "\0".join((self.endpoint, self.model_name, str(self.max_new_tokens), str(self.temperature), str(self.enable_thinking), self.system_prompt, question, context))
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> str | None:
        if self._cache_connection is None:
            return None
        with self._cache_lock:
            row = self._cache_connection.execute("SELECT answer FROM answers WHERE key = ?", (key,)).fetchone()
        return str(row[0]) if row is not None else None

    def _cache_put(self, key: str, answer: str) -> None:
        if self._cache_connection is None:
            return
        with self._cache_lock:
            self._cache_connection.execute("INSERT OR REPLACE INTO answers(key, answer) VALUES (?, ?)", (key, answer))
            self._cache_connection.commit()
