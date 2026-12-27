from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class Label(str, Enum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    INSUFFICIENT = "insufficient_evidence"


class Passage(BaseModel):
    id: str
    title: str = ""
    text: str
    score: float = 0.0

    def titled(self) -> str:
        return f"{self.title}. {self.text}" if self.title else self.text


class Claim(BaseModel):
    text: str
    question: str = Field(description="A question this claim answers, without giving the answer away")
    sentence: int = Field(description="Index of the answer sentence the claim came from")


class CheckedClaim(Claim):
    label: Label
    evidence_id: str | None = None
    confidence: float | None = None
    passages: list[Passage] = []


class Edit(BaseModel):
    """One claim replaced by a statement that passed the evidence check."""

    sentence: int
    before: str
    after: str
    evidence_id: str


class RejectedEdit(BaseModel):
    sentence: int
    proposed: str
    reason: str


class Usage(BaseModel):
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class Verification(BaseModel):
    question: str
    original_answer: str
    final_answer: str
    claims: list[CheckedClaim]
    edits: list[Edit] = []
    rejected_edits: list[RejectedEdit] = []
    usage: Usage
    seconds: dict[str, float]

    @property
    def flagged(self) -> bool:
        return any(c.label is not Label.SUPPORTED for c in self.claims)
