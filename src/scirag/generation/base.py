"""Generator interface for optional downstream QA."""

from abc import ABC, abstractmethod


class QAGenerator(ABC):
    """Fixed-generator interface used only after retrieval evaluation."""

    @abstractmethod
    def answer(self, question: str, context: str) -> str:
        """Generate an answer from a question and retrieved evidence."""

