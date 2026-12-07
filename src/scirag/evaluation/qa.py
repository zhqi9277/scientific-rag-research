"""Lightweight QA and evidence-attribution metrics for fixed-generator experiments."""

import hashlib
import random
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class AttributionResponse:
    """Parsed answer and evidence-block citations returned by a QA model."""

    answer: str
    citation_labels: tuple[str, ...]


@dataclass(frozen=True)
class MultipleChoicePrompt:
    """Deterministic presentation of one multiple-choice question."""

    text: str
    options: tuple[str, ...]
    source_indices: tuple[int, ...]
    gold_index: int

    @property
    def gold_label(self) -> str:
        """Return the displayed label of the gold option."""
        return _choice_label(self.gold_index)


_CITATION_LABEL = re.compile(r"\bE\d+\b", flags=re.IGNORECASE)
_CITATION_LINE = re.compile(
    r"(?ims)^\s*(?:citations?|sources?|evidence(?:\s+(?:ids?|blocks?))?)\s*:\s*(.*?)\s*$"
)
_CITATION_TAG = re.compile(r"(?is)<citations?>(.*?)</citations?>")
_ANSWER_PREFIX = re.compile(r"^\s*(?:answer|final\s+answer)\s*:\s*", flags=re.IGNORECASE)


def token_f1(prediction: str, answer: str) -> float:
    """Compute multiset token F1."""
    pred = re.findall(r"\w+", prediction.lower())
    gold = re.findall(r"\w+", answer.lower())
    if not pred or not gold:
        return float(pred == gold)
    from collections import Counter

    common = sum((Counter(pred) & Counter(gold)).values())
    precision = common / len(pred)
    recall = common / len(gold)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def parse_attribution_response(response: str) -> AttributionResponse:
    """Parse a compact ``Answer:``/``Citations:`` response deterministically.

    Models occasionally use XML-like citation tags instead of the requested
    two-line format, so both forms are accepted. Unknown or duplicated labels
    are removed while preserving the first-seen order. If no citation marker is
    present, the complete response is retained as the answer and no citations
    are inferred from prose.
    """
    text = response.strip()
    citation_match = _CITATION_LINE.search(text)
    if citation_match is not None:
        answer = text[: citation_match.start()].strip()
        citation_text = citation_match.group(1)
    else:
        tag_match = _CITATION_TAG.search(text)
        if tag_match is None:
            answer = text
            citation_text = ""
        else:
            answer = (text[: tag_match.start()] + text[tag_match.end() :]).strip()
            citation_text = tag_match.group(1)
    answer = _ANSWER_PREFIX.sub("", answer, count=1).strip()
    labels: list[str] = []
    for match in _CITATION_LABEL.finditer(citation_text):
        label = match.group(0).upper()
        if label not in labels:
            labels.append(label)
    return AttributionResponse(answer=answer, citation_labels=tuple(labels))


def attribution_metrics(gold_element_ids: list[str] | set[str], cited_element_ids: list[str] | set[str]) -> dict[str, float]:
    """Compute element-level citation precision, recall and F1.

    A missing citation is a real error for an answerable query, hence empty
    predictions receive zero precision/recall when gold evidence exists.
    """
    gold = set(gold_element_ids)
    cited = set(cited_element_ids)
    hit_count = len(gold & cited)
    precision = hit_count / len(cited) if cited else 0.0
    recall = hit_count / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "citation_precision": precision,
        "citation_recall": recall,
        "citation_f1": f1,
    }


def unsupported_answer_rate(predictions: list[tuple[str, str]]) -> float:
    """Estimate unsupported rate when each pair is (answer, evidence_text)."""
    if not predictions:
        return 0.0
    return sum(not set(re.findall(r"\w+", answer.lower())) <= set(re.findall(r"\w+", evidence.lower())) for answer, evidence in predictions) / len(predictions)


def make_multiple_choice_prompt(
    question: str,
    options: list[str] | tuple[str, ...],
    *,
    query_id: str,
    seed: int,
) -> MultipleChoicePrompt:
    """Render choices in a reproducible per-query order.

    The order is independent of retrieval and model output. The first source
    option is the official answer for LitQA2, so its displayed position is
    tracked explicitly rather than inferred from answer text.
    """
    normalized = tuple(str(option).strip() for option in options if str(option).strip())
    if len(normalized) < 2:
        raise ValueError("multiple-choice prompts require at least two non-empty options")
    order = list(range(len(normalized)))
    digest = hashlib.sha256(f"{seed}\0{query_id}".encode()).digest()
    random.Random(int.from_bytes(digest[:8], "big")).shuffle(order)
    lines = [question.strip(), "", "Options:"]
    for displayed_index, source_index in enumerate(order):
        lines.append(f"{_choice_label(displayed_index)}) {normalized[source_index]}")
    gold_index = order.index(0)
    return MultipleChoicePrompt(
        text="\n".join(lines),
        options=normalized,
        source_indices=tuple(order),
        gold_index=gold_index,
    )


def parse_multiple_choice_answer(
    answer: str,
    prompt: MultipleChoicePrompt,
) -> int | None:
    """Parse a displayed choice label or an exact option-text answer.

    Parsing is deliberately conservative: a free-form sentence is accepted
    only when it starts with an explicit label (``A``/``A)``/``Option A``) or
    exactly matches one displayed option after whitespace normalization.
    """
    text = answer.strip()
    label_match = re.match(
        r"(?is)^\s*(?:option\s+)?([A-Z])\s*(?:[\)\].:：\-]|$)",
        text,
    )
    if label_match is not None:
        index = ord(label_match.group(1).upper()) - ord("A")
        if 0 <= index < len(prompt.source_indices):
            return index
    normalized_answer = _normalize_choice_text(text)
    exact_matches = [
        displayed_index
        for displayed_index, source_index in enumerate(prompt.source_indices)
        if _normalize_choice_text(prompt.options[source_index]) == normalized_answer
    ]
    if len(exact_matches) == 1:
        return exact_matches[0]
    return None


def _choice_label(index: int) -> str:
    """Return A-Z labels for displayed options."""
    if not 0 <= index < 26:
        raise ValueError("at most 26 multiple-choice options are supported")
    return chr(ord("A") + index)


def _normalize_choice_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold()).strip(" .:;\t\n")


__all__ = [
    "AttributionResponse",
    "MultipleChoicePrompt",
    "attribution_metrics",
    "make_multiple_choice_prompt",
    "parse_attribution_response",
    "parse_multiple_choice_answer",
    "token_f1",
    "unsupported_answer_rate",
]
