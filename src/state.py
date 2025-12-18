from typing import TypedDict, Optional


class RAGState(TypedDict):
    question: str
    context: Optional[str]
    answer: Optional[str]
    evaluation: Optional[dict]
    k: int
    attempts: int
