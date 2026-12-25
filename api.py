"""HTTP API. Run with: uvicorn api:app"""

import logging
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from aegis.config import Settings
from aegis.history import History, HistoryError, build_history
from aegis.llm import LLMError
from aegis.pipeline import Aegis, add_usage
from aegis.schemas import Verification

log = logging.getLogger("uvicorn.error")
app = FastAPI(title="AEGIS Lite")


class VerifyRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    answer: str | None = Field(default=None, max_length=10000, description="Leave out to have the model answer first")


@lru_cache
def get_aegis() -> Aegis:
    return Aegis.from_settings(Settings.from_env())


@lru_cache
def get_history() -> History | None:
    return build_history()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/verify")
def verify(
    request: VerifyRequest,
    aegis: Aegis = Depends(get_aegis),
    history: History | None = Depends(get_history),
) -> Verification:
    try:
        if request.answer:
            result = aegis.verify(request.question, request.answer)
        else:
            answer, usage = aegis.answer(request.question)
            result = aegis.verify(request.question, answer)
            add_usage(result.usage, usage)
    except LLMError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    if history:
        try:
            history.save(result, aegis.llm.name)
        except HistoryError as error:
            log.warning("This check was not saved. %s", error)  # The caller still gets the answer.
    return result
