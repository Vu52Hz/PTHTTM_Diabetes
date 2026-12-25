"""Typed messages inside one request. Never persist the payload."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from time import perf_counter
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

_IO = ThreadPoolExecutor(max_workers=6, thread_name_prefix="knowledge")


class Clinical(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    pregnant: bool | None = None
    classic_hyperglycemia_symptoms: bool | None = None
    a1c_percent: float | None = Field(default=None, gt=0, le=30)
    fasting_glucose_mg_dl: float | None = Field(default=None, gt=0, le=1000)
    random_glucose_mg_dl: float | None = Field(default=None, gt=0, le=1000)
    ogtt_2h_mg_dl: float | None = Field(default=None, gt=0, le=1000)
    waist_cm: float | None = Field(default=None, gt=0, le=350)
    hdl_mg_dl: float | None = Field(default=None, gt=0, le=500)
    total_cholesterol_mg_dl: float | None = Field(default=None, gt=0, le=2000)


class History(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    pregnant: bool | None = None
    already_diagnosed: bool | None = None
    request_type_model: bool = False
    request_nhanes_model: bool = False
    known_diabetes_type: Literal[
        "Chưa rõ", "Type 1", "Type 2", "Tiểu đường thai kỳ", "Type đặc hiệu khác"
    ] = "Chưa rõ"
    diagnosed_during_pregnancy: bool | None = None
    age_years: int | None = Field(default=None, ge=18, le=120)
    age_at_diagnosis: int | None = Field(default=None, ge=0, le=120)
    bmi_at_diagnosis: float | None = Field(default=None, ge=10, le=100)
    autoantibodies: Literal["Chưa xét nghiệm", "Âm tính", "Dương tính"] = "Chưa xét nghiệm"
    c_peptide_status: Literal["Chưa xét nghiệm", "Thấp theo bác sĩ", "Khác/không rõ"] = "Chưa xét nghiệm"
    unintentional_weight_loss: bool | None = None
    ketoacidosis: bool | None = None
    very_high_glucose: bool | None = None
    family_diabetes_multiple_generations: bool | None = None
    pancreatic_disease_or_related_medicine: bool | None = None


class AssessmentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    features: dict[str, int | float]
    clinical: Clinical = Field(default_factory=Clinical)
    type_info: History = Field(default_factory=History)
    family: Literal["ml", "dl", "compare"] = "ml"
    include_experiments: bool = False


class AgentMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str
    message_id: str = Field(default_factory=lambda: uuid4().hex)
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    sender: str
    receiver: str = "CoordinatorAgent"
    task: str
    status: str = "ok"
    payload: Any = None
    evidence: list[str] = Field(default_factory=list)
    model_version: str | None = None
    execution_time_ms: float = Field(ge=0)
    error: str | None = None


class Workflow:
    def __init__(self, task):
        self.id = uuid4().hex
        self.task = task
        self.messages = []
        self.start = perf_counter()

    def call(self, name, fn, *, check=None, fallback=None, timeout=None, task=None):
        start = perf_counter()
        status, error = "ok", None
        try:
            if timeout is None:
                value = fn()
            else:
                job = _IO.submit(fn)
                try:
                    value = job.result(timeout=timeout)
                except TimeoutError:
                    job.cancel()
                    raise
            if check is not None and not check(value):
                raise ValueError("Malformed agent response")
        except Exception as exc:
            status = "timeout" if isinstance(exc, TimeoutError) else "unavailable"
            error = type(exc).__name__
            value = fallback
        version = value.get("model_version") if isinstance(value, dict) else None
        msg = AgentMessage(
            request_id=self.id,
            sender=name,
            task=task or self.task,
            status=status,
            payload=value,
            execution_time_ms=round(1000 * (perf_counter() - start), 3),
            model_version=version,
            error=error,
        )
        self.messages.append(msg)
        return msg.payload

    def mark(self, status):
        if self.messages[-1].status == "ok":
            self.messages[-1].status = status

    def finish(self, monitor):
        trace = []
        for msg in self.messages:
            row = msg.model_dump(exclude={"payload", "evidence", "sender"})
            row["agent"] = msg.sender
            if msg.evidence:
                row["evidence_count"] = len(msg.evidence)
            trace.append(row)
        monitor.record(self.id, trace)
        return dict(
            request_id=self.id, trace=trace, elapsed_ms=round((perf_counter() - self.start) * 1000, 2)
        )
