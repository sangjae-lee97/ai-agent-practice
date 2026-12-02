"""Lesson 14: a local, offline HTTP API fixture. Not a live LLM endpoint."""

from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

app = FastAPI(title="My AI Assistant - Lesson 14", version="0.1.0")

class AskRequest(BaseModel):

    question: str = Field(min_length=1, max_length=200)

    @field_validator("question")

    @classmethod

    def reject_blank(cls, value: str) -> str:

        value = value.strip()

        if not value:

            raise ValueError("질문을 입력해야 합니다.")

        return value

class AskResponse(BaseModel):

    model_config = ConfigDict(revalidate_instances="always")

    status: Literal["COMPLETED", "HOLD"]

    answer: str | None

    source: str | None

    mode: Literal["fixture"] = "fixture"

    @model_validator(mode="after")

    def enforce_status_contract(self) -> AskResponse:

        if self.status == "HOLD" and (self.answer is not None or self.source is not None):

            raise ValueError("HOLD에는 answer와 source가 없어야 합니다.")

        if self.status == "COMPLETED" and (not (self.answer or "").strip() or not (self.source or "").strip()):

            raise ValueError("COMPLETED에는 answer와 source가 필요합니다.")

        return self

def fixture_ask(question: str) -> AskResponse:

    examples = {

        "AI Agent란?": "AI Agent는 목표를 수행하기 위해 단계와 도구를 활용할 수 있는 시스템입니다.",

        "12와 30의 합은?": "42",

    }

    answer = examples.get(question)

    if answer is None:

        return AskResponse(status="HOLD", answer=None, source=None)

    return AskResponse(

        status="COMPLETED", answer=answer, source="fixture:lesson14"

    )

app.state.responder = fixture_ask

@app.get("/health")

def health() -> dict[str, str]:

    return {"status": "ok", "mode": "fixture"}

@app.post("/ask", response_model=AskResponse)

def ask(payload: AskRequest) -> AskResponse:

    try:

        return AskResponse.model_validate(app.state.responder(payload.question))

    except Exception as exc:

        # Never return internal exception text or secrets to API clients.

        raise HTTPException(status_code=503, detail="요청을 처리할 수 없습니다.") from exc