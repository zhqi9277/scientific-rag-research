"""Transformers-backed QA generator with explicit lazy loading."""

from typing import Any

from .base import QAGenerator


class TransformersQAGenerator(QAGenerator):
    """Use an instruction model's ``generate`` API for fixed-prompt QA."""

    def __init__(self, model_name: str, *, device: str | None = None, max_new_tokens: int = 256, temperature: float = 0.0) -> None:
        self.model_name = model_name
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._tokenizer: Any = None
        self._model: Any = None

    def _load(self) -> tuple[Any, Any]:
        if self._model is None or self._tokenizer is None:
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                raise RuntimeError("TransformersQAGenerator requires transformers; install the hf extra") from exc
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            kwargs: dict[str, Any] = {"trust_remote_code": True}
            if self.device:
                kwargs["device_map"] = self.device
            self._model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)
        return self._tokenizer, self._model

    def answer(self, question: str, context: str) -> str:
        """Generate with a deterministic evidence-grounded prompt."""
        tokenizer, model = self._load()
        prompt = f"Answer the question using only the evidence.\nEvidence:\n{context}\nQuestion: {question}\nAnswer:"
        inputs = tokenizer(prompt, return_tensors="pt")
        if self.device and hasattr(inputs, "to"):
            inputs = inputs.to(self.device)
        generation_kwargs: dict[str, Any] = {"max_new_tokens": self.max_new_tokens, "do_sample": self.temperature > 0}
        if self.temperature > 0:
            generation_kwargs["temperature"] = self.temperature
        outputs = model.generate(**inputs, **generation_kwargs)
        return tokenizer.decode(outputs[0], skip_special_tokens=True).split("Answer:", 1)[-1].strip()
