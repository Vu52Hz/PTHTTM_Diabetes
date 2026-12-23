"""Local-only adapter. No remote inference, sessions or stored input bodies."""

from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from . import config
from .agents.contracts import AssessmentRequest
from .agents.coordinator import CoordinatorAgent
from .knowledge.graph import NODES, neighborhood

app = FastAPI(title="GlucoCare • API nghiên cứu", version="3.0")


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=1500)


@app.exception_handler(RequestValidationError)
async def invalid_request(request, exc):
    return JSONResponse(
        status_code=422, content={"error": "Đầu vào không đúng schema hoặc ngoài khoảng cho phép."}
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_present": {
            k: p.is_file() and meta.is_file()
            for k, p, meta in (
                ("brfss", config.MODEL_PATH, config.MODEL_METADATA_PATH),
                ("nhis", config.TYPE_MODEL_PATH, config.TYPE_METADATA_PATH),
            )
        },
    }


@app.post("/assess")
def assess(data: AssessmentRequest):
    agent = CoordinatorAgent()
    try:
        result = agent.assess(**data.model_dump(exclude_unset=False))
        if "errors" in result:
            raise HTTPException(status_code=422, detail=result["errors"])
        return result
    finally:
        agent.close()


@app.post("/ask")
def ask(data: Question):
    agent = CoordinatorAgent()
    try:
        return agent.answer_question(data.question)
    finally:
        agent.close()


@app.get("/graph")
def graph(entity: str = "type1", depth: Annotated[int, Query(ge=1, le=2)] = 1):
    if entity not in NODES:
        raise HTTPException(status_code=404, detail="Không có thực thể này.")
    links = list(neighborhood([entity], depth))
    ids = {entity} | {edge[k] for edge in links for k in ("subject", "object")}
    return {"nodes": [NODES[key] for key in sorted(ids)], "edges": links}
