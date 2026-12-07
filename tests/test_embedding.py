import numpy as np

from scirag.embedding import BailianEmbedder, HashEmbedder


def test_hash_embedding_is_repeatable() -> None:
    embedder = HashEmbedder(16)
    first = embedder.encode(["same text"])
    second = embedder.encode(["same text"])
    assert (first == second).all()


def test_bailian_embedding_batches_at_service_limit(monkeypatch) -> None:
    calls: list[list[str]] = []
    embedder = BailianEmbedder(model_name="test-model", api_key="test-key", batch_size=16, max_workers=1)

    def fake_request(
        texts: list[str], text_type: str | None = None, *_args, instruct: str | None = None
    ) -> dict[str, object]:
        assert text_type is None
        assert instruct is None
        calls.append(texts)
        return {"data": [{"index": index, "embedding": [float(index + 1), 0.0]} for index in range(len(texts))]}

    monkeypatch.setattr(embedder, "_request", fake_request)
    values = embedder.encode([f"text-{index}" for index in range(12)])

    assert [len(batch) for batch in calls] == [10, 2]
    assert values.shape == (12, 2)
    assert np.allclose(np.linalg.norm(values, axis=1), 1.0)


def test_bailian_embedding_cache_reuses_vectors_without_api_key(tmp_path, monkeypatch) -> None:
    calls: list[list[str]] = []
    cache_dir = tmp_path / "embedding-cache"
    embedder = BailianEmbedder(model_name="test-model", api_key="test-key", batch_size=10, max_workers=1, cache_dir=cache_dir)

    def fake_request(
        texts: list[str], text_type: str | None = None, *_args, instruct: str | None = None
    ) -> dict[str, object]:
        assert text_type is None
        assert instruct is None
        calls.append(texts)
        return {"data": [{"index": index, "embedding": [float(index + 1), 0.0]} for index in range(len(texts))]}

    monkeypatch.setattr(embedder, "_request", fake_request)
    first = embedder.encode(["alpha", "beta", "alpha"])
    assert calls == [["alpha", "beta"]]

    cached = BailianEmbedder(model_name="test-model", batch_size=10, max_workers=1, cache_dir=cache_dir)
    monkeypatch.setattr(cached, "_request", lambda texts: (_ for _ in ()).throw(AssertionError("cache miss")))
    second = cached.encode(["beta", "alpha", "beta"])

    assert np.allclose(first[[1, 0, 1]], second)


def test_bailian_query_and_document_roles_use_separate_cache_entries(tmp_path, monkeypatch) -> None:
    calls: list[tuple[list[str], str | None, str | None, str | None]] = []
    embedder = BailianEmbedder(
        model_name="test-model",
        api_key="test-key",
        api_style="openai",
        query_api_style="native",
        query_text_type="query",
        cache_dir=tmp_path / "embedding-cache",
        max_workers=1,
    )

    def fake_request(
        texts: list[str],
        text_type: str | None = None,
        endpoint: str | None = None,
        api_style: str | None = None,
        *,
        instruct: str | None = None,
    ) -> dict[str, object]:
        assert instruct is None
        calls.append((texts, text_type, api_style, endpoint))
        vector = [0.0, 1.0] if text_type == "query" else [1.0, 0.0]
        return {"data": [{"index": index, "embedding": vector} for index, _ in enumerate(texts)]}

    monkeypatch.setattr(embedder, "_request", fake_request)
    document_vector = embedder.encode_documents(["same text"])[0]
    query_vector = embedder.encode_queries(["same text"])[0]
    cached_query_vector = embedder.encode_queries(["same text"])[0]

    assert calls[0][:3] == (["same text"], None, "openai")
    assert calls[1][:3] == (["same text"], "query", "native")
    assert calls[1][3].endswith("/api/v1/services/embeddings/text-embedding/text-embedding")
    assert not np.allclose(document_vector, query_vector)
    assert np.allclose(query_vector, cached_query_vector)


def test_bailian_cache_key_separates_query_role_on_same_endpoint() -> None:
    embedder = BailianEmbedder(model_name="test-model", api_key="test-key", api_style="native")
    document_key = embedder._cache_key("same text", None)
    query_key = embedder._cache_key("same text", "query")
    instructed_query_key = embedder._cache_key("same text", "query", instruct="Retrieve relevant evidence.")
    assert document_key != query_key
    assert query_key != instructed_query_key


def test_bailian_request_places_text_type_in_parameters(monkeypatch) -> None:
    import json

    import scirag.embedding.bailian as bailian_module

    captured: list[object] = []
    embedder = BailianEmbedder(model_name="test-model", api_key="test-key", api_style="native", max_workers=1)

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self) -> bytes:
            return json.dumps({"data": [{"index": 0, "embedding": [1.0, 0.0]}]}).encode()

    def fake_urlopen(request, timeout):
        captured.append(request)
        assert timeout == embedder.timeout
        return FakeResponse()

    monkeypatch.setattr(bailian_module.urllib.request, "urlopen", fake_urlopen)
    embedder._request(["question"], "query", api_style="native")

    request = captured[0]
    body = json.loads(request.data.decode("utf-8"))
    assert body["parameters"] == {"text_type": "query"}
    assert body["input"] == {"texts": ["question"]}


def test_bailian_retries_transient_batch_backend_400(monkeypatch) -> None:
    import io
    import json
    import urllib.error

    import scirag.embedding.bailian as bailian_module

    embedder = BailianEmbedder(
        model_name="test-model",
        api_key="test-key",
        max_workers=1,
        retry_attempts=2,
        retry_backoff=0.0,
    )
    calls = 0

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self) -> bytes:
            return json.dumps({"data": [{"index": 0, "embedding": [1.0, 0.0]}]}).encode()

    def fake_urlopen(_request, timeout):
        nonlocal calls
        assert timeout == embedder.timeout
        calls += 1
        if calls == 1:
            raise urllib.error.HTTPError(
                "https://example.invalid",
                400,
                "bad request",
                {},
                io.BytesIO(
                    b'{"error":{"message":"Receive batching backend response failed!"}}'
                ),
            )
        return FakeResponse()

    monkeypatch.setattr(bailian_module.urllib.request, "urlopen", fake_urlopen)
    values = embedder.encode(["question"])

    assert calls == 2
    assert values.shape == (1, 2)


def test_bailian_request_places_query_instruction_in_parameters(monkeypatch) -> None:
    import json

    import scirag.embedding.bailian as bailian_module

    captured: list[object] = []
    embedder = BailianEmbedder(model_name="test-model", api_key="test-key", api_style="native", max_workers=1)

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self) -> bytes:
            return json.dumps({"data": [{"index": 0, "embedding": [1.0, 0.0]}]}).encode()

    def fake_urlopen(request, timeout):
        captured.append(request)
        assert timeout == embedder.timeout
        return FakeResponse()

    monkeypatch.setattr(bailian_module.urllib.request, "urlopen", fake_urlopen)
    instruction = "Retrieve scientific-paper evidence for the question."
    embedder._request(["question"], "query", api_style="native", instruct=instruction)

    request = captured[0]
    body = json.loads(request.data.decode("utf-8"))
    assert body["parameters"] == {"text_type": "query", "instruct": instruction}


def test_bailian_query_instruction_is_sent_and_cached_separately(tmp_path, monkeypatch) -> None:
    calls: list[tuple[list[str], str | None, str | None]] = []
    cache_dir = tmp_path / "embedding-cache"
    instruction = "Retrieve scientific-paper evidence for the question."

    def make_embedder(query_instruct: str | None) -> BailianEmbedder:
        return BailianEmbedder(
            model_name="test-model",
            api_key="test-key",
            api_style="native",
            query_api_style="native",
            query_text_type="query",
            query_instruct=query_instruct,
            cache_dir=cache_dir,
            max_workers=1,
        )

    def fake_request(
        texts: list[str],
        text_type: str | None = None,
        _endpoint: str | None = None,
        _api_style: str | None = None,
        *,
        instruct: str | None = None,
    ) -> dict[str, object]:
        calls.append((texts, text_type, instruct))
        vector = [1.0, 0.0] if instruct is None else [0.0, 1.0]
        return {"data": [{"index": index, "embedding": vector} for index, _ in enumerate(texts)]}

    plain = make_embedder(None)
    instructed = make_embedder(instruction)
    monkeypatch.setattr(plain, "_request", fake_request)
    monkeypatch.setattr(instructed, "_request", fake_request)

    plain_vector = plain.encode_queries(["same question"])[0]
    instructed_vector = instructed.encode_queries(["same question"])[0]

    assert calls == [(["same question"], "query", None), (["same question"], "query", instruction)]
    assert not np.allclose(plain_vector, instructed_vector)


def test_bailian_rejects_query_instruction_without_query_role() -> None:
    import pytest

    with pytest.raises(ValueError, match="query_text_type='query'"):
        BailianEmbedder(
            model_name="test-model",
            api_key="test-key",
            api_style="native",
            query_instruct="Retrieve evidence.",
        )


def test_bailian_rejects_blank_query_instruction() -> None:
    import pytest

    with pytest.raises(ValueError, match="non-empty"):
        BailianEmbedder(
            model_name="test-model",
            api_key="test-key",
            api_style="native",
            query_api_style="native",
            query_text_type="query",
            query_instruct="  ",
        )


def test_bailian_rejects_unsupported_text_type() -> None:
    import pytest

    with pytest.raises(ValueError, match="query.*document"):
        BailianEmbedder(model_name="test-model", api_key="test-key", query_text_type="search")


def test_bailian_rejects_text_type_on_openai_compatible_endpoint() -> None:
    import pytest

    with pytest.raises(ValueError, match="query_api_style='native'"):
        BailianEmbedder(model_name="test-model", api_key="test-key", query_text_type="query")
