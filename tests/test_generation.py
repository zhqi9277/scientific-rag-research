from scirag.generation import BailianQAGenerator


def test_bailian_qa_cache_reuses_answer_without_api_key(tmp_path, monkeypatch) -> None:
    cache_dir = tmp_path / "qa-cache"
    generator = BailianQAGenerator(model_name="test-model", api_key="test-key", cache_dir=cache_dir)
    calls: list[dict[str, object]] = []

    def fake_request(body: dict[str, object]) -> dict[str, object]:
        calls.append(body)
        return {"choices": [{"message": {"content": "cached answer"}}]}

    monkeypatch.setattr(generator, "_request", fake_request)
    assert generator.answer("Question", "Evidence") == "cached answer"
    assert len(calls) == 1

    cached = BailianQAGenerator(model_name="test-model", cache_dir=cache_dir)
    monkeypatch.setattr(cached, "_request", lambda body: (_ for _ in ()).throw(AssertionError("cache miss")))
    assert cached.answer("Question", "Evidence") == "cached answer"
