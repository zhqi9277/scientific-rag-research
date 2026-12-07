"""Evidence mapping and coverage helpers."""

import re


def normalize_text(text: str) -> str:
    """Normalize whitespace and punctuation for deterministic matching."""
    return re.sub(r"\W+", " ", text.lower(), flags=re.UNICODE).strip()


def map_gold_evidence(texts: list[str], element_texts: dict[str, str]) -> tuple[list[str], list[str]]:
    """Map evidence strings by exact, normalized exact, then deterministic token overlap."""
    mapped: list[str] = []
    unmapped: list[str] = []
    normalized = {element_id: normalize_text(text) for element_id, text in element_texts.items()}
    for text in texts:
        if text in element_texts:
            mapped.append(text)
            continue
        target = normalize_text(text)
        exact = [element_id for element_id, value in normalized.items() if value == target]
        if exact:
            mapped.append(exact[0])
            continue
        contained = [element_id for element_id, value in normalized.items() if target and target in value]
        if contained:
            mapped.append(contained[0])
            continue
        target_tokens = set(target.split())
        fuzzy = [
            (
                max(
                    len(target_tokens & set(value.split())) / max(len(target_tokens | set(value.split())), 1),
                    len(target_tokens & set(value.split())) / max(len(target_tokens), 1),
                ),
                element_id,
            )
            for element_id, value in normalized.items()
        ]
        fuzzy.sort(reverse=True)
        if fuzzy and fuzzy[0][0] >= 0.8:
            mapped.append(fuzzy[0][1])
        else:
            unmapped.append(text)
    return mapped, unmapped
