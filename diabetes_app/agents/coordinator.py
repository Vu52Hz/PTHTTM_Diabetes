from __future__ import annotations

import re
from typing import Any

from .. import config
from ..knowledge.language import in_scope, normalize, topics
from ..knowledge.retrieval import KnowledgeBase
from ..prediction.model_service import explain_screening, predict_diabetes_type
from ..providers.groq_chat import OptionalLLM
from .assessment import (
    CounselingAgent,
    DiabetesPredictionAgent,
    MonitoringAgent,
    PatientDataAgent,
    RuleBasedAgent,
    TypeAnalysisAgent,
)
from .contracts import Workflow
from .explanation import AdviceExplanationAgent, SafetyAgent, local_summary


class KnowledgeAgent:
    @staticmethod
    def assessment_query(rules, type_info):
        terms = {
            "a1c_percent": "HbA1c",
            "fasting_glucose_mg_dl": "glucose đói",
            "ogtt_2h_mg_dl": "OGTT",
            "random_glucose_mg_dl": "đường huyết",
        }
        query = " ".join(terms[field] for field in rules["fields"])
        if type_info.get("pregnant") is True:
            query = "tiểu đường thai kỳ"
        elif type_info.get("c_peptide_status") == "Thấp theo bác sĩ":
            query += " C-peptide"
        elif type_info.get("autoantibodies") == "Dương tính":
            query += " tự kháng thể type 1"
        elif not query:
            query = "phòng ngừa tiểu đường type 2"
        return query


class ConflictDetectionAgent:
    @staticmethod
    def check(prediction, rules, type_info, type_result, type_prediction):
        conflicts = []
        if prediction and prediction["predicted_class"] == 0 and rules["status"] == "flagged":
            conflicts.append(
                "Điểm khảo sát thấp không phủ nhận cảnh báo xét nghiệm. Hãy ưu tiên trao đổi kết quả xét nghiệm với bác sĩ."
            )
        if (
            prediction
            and prediction["predicted_class"] == 0
            and (
                type_info.get("already_diagnosed")
                or type_info.get("known_diabetes_type", "Chưa rõ") != "Chưa rõ"
            )
        ):
            conflicts.append("Nhãn khảo sát không thay đổi chẩn đoán đã có.")
        if len(type_result["candidates"]) > 1:
            conflicts.append("Các dấu hiệu gợi ý nhiều type. Cần xem xét toàn bộ bệnh sử và xét nghiệm.")
        if type_prediction:
            other = 3 - type_prediction["predicted_class"]
            if any(f"type {other}" in c for c in type_result["candidates"]):
                conflicts.append("Kết quả NHIS và dấu hiệu theo luật khác nhau. Không tự kết luận type.")
        return conflicts


class CoordinatorAgent:
    """Routes model, rule, type, and RAG work, then aggregates the evidence."""

    SUGGESTED_QUESTIONS = [
        "HbA1c là xét nghiệm gì?",
        "Đái tháo đường type 1 và type 2 khác nhau như thế nào?",
        "Xét nghiệm glucose lúc đói và OGTT có ý nghĩa gì?",
        "Đái tháo đường có những biến chứng nào?",
    ]
    STOP_WORDS = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "the",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "you",
        "your",
        "la",
        "gi",
        "nao",
        "sao",
        "co",
        "cua",
        "duoc",
        "hay",
        "khong",
        "mot",
        "nhu",
        "thi",
        "toi",
        "ve",
        "voi",
        "va",
        "cho",
        "trong",
        "cach",
        "giup",
        "xin",
        "hoi",
        "biet",
        "giai",
        "thich",
        "minh",
        "chao",
        "ban",
        "hello",
        "hi",
        "hey",
        "alo",
        "cam",
    }

    def __init__(self, *, use_neo4j=False):
        self.data_agent = PatientDataAgent()
        self.prediction_agent = DiabetesPredictionAgent()
        self.rule_agent = RuleBasedAgent()
        self.type_agent = TypeAnalysisAgent()
        self.kb = KnowledgeBase(use_neo4j=use_neo4j)
        self.local_kb = KnowledgeBase() if self.kb.neo4j else self.kb
        self.safety = SafetyAgent()
        self.conflicts = ConflictDetectionAgent()
        self.llm = OptionalLLM()
        self.counseling_agent = CounselingAgent()
        self.advice_agent = AdviceExplanationAgent(self.llm)
        self.monitor = MonitoringAgent()

    def assess(self, features, clinical, type_info, *, family="ml", allow_graph=False):
        flow = Workflow("assessment")
        errors = flow.call(
            "PatientDataAgent",
            lambda: self.data_agent.intake(features, clinical, type_info, family),
            check=lambda v: isinstance(v, list),
            fallback=["Không kiểm tra được đầu vào."],
        )
        if errors:
            flow.mark("rejected")
            return {"errors": errors, **flow.finish(self.monitor)}

        info = {**type_info, "pregnant": clinical.get("pregnant")}
        rules = flow.call(
            "RuleBasedAgent",
            lambda: self.rule_agent.evaluate(clinical),
            check=lambda r: isinstance(r["flags"], list) and "fields" in r and "status" in r,
            fallback={
                "status": "unavailable",
                "fields": [],
                "flags": ["Chưa đối chiếu được xét nghiệm."],
            },
        )
        type_result = flow.call(
            "TypeAnalysisAgent",
            lambda: self.type_agent.analyze(info),
            check=lambda r: (
                isinstance(r["candidates"], list)
                and isinstance(r["signals"], list)
                and "limitations" in r
            ),
            fallback={
                "status": "Chưa phân tích được",
                "candidates": [],
                "signals": [],
                "limitations": "Không thể phân tích bệnh sử.",
            },
        )
        families = ["ml", "dl"] if family == "compare" else [family]
        pairs = {"brfss": {}, "nhis": {}}
        warnings = []
        for key in families:
            pairs["brfss"][key] = flow.call(
                "DiabetesPredictionAgent",
                lambda: self.prediction_agent.predict(features, family=key),
                task="brfss_" + key,
                check=lambda v: (
                    v["predicted_class"] in (0, 1, 2)
                    and bool(v["predicted_label"])
                    and 0 <= v["screening_score"] <= 1
                ),
            )
            if not pairs["brfss"][key]:
                warnings.append(
                    f"BRFSS {key.upper()} chưa khả dụng. Hãy kiểm tra gói mô hình và phiên bản thư viện."
                )
            if info.get("request_type_model"):
                pairs["nhis"][key] = flow.call(
                    "NHIS",
                    lambda: predict_diabetes_type(features, info, family=key),
                    task="nhis_" + key,
                    check=lambda v: v["predicted_class"] in (1, 2) and bool(v["predicted_label"]),
                )
                if not pairs["nhis"][key]:
                    warnings.append(
                        f"NHIS {key.upper()} chưa khả dụng hoặc hồ sơ chưa đủ điều kiện phân type."
                    )
        if not pairs["nhis"]:
            flow.call("NHIS", lambda: None)
            flow.mark("skipped")
        prediction = next((v for v in pairs["brfss"].values() if v), None)
        type_prediction = next((v for v in pairs["nhis"].values() if v), None)
        explanation = {}
        if prediction:
            explanation = flow.call(
                "ExplainabilityAgent",
                lambda: explain_screening(features, family=prediction.get("family", "ml")),
                check=lambda v: isinstance(v, dict),
                fallback={},
            )
        conflicts = flow.call(
            "ConflictDetectionAgent",
            lambda: self.conflicts.check(prediction, rules, info, type_result, type_prediction),
            check=lambda v: isinstance(v, list),
            fallback=["Chưa kiểm tra được sự nhất quán của các kết quả."],
        )
        for task, outputs in pairs.items():
            if len({v["predicted_class"] for v in outputs.values() if v}) > 1:
                conflicts.append(
                    f"{task.upper()} cho hai nhãn khác nhau giữa ML và DL. Cần xem lại kết quả này."
                )
            for key, v in outputs.items():
                if v and v.get("needs_review"):
                    conflicts.append(
                        f"{task.upper()} {key.upper()} có hai điểm quyết định gần nhau. Tạm hoãn kết luận."
                    )
        if conflicts:
            flow.mark("review")
        query = KnowledgeAgent.assessment_query(rules, info)
        docs = self._retrieve(flow, query, remote=allow_graph)
        advice = flow.call(
            "CounselingAgent",
            lambda: self.counseling_agent.advise(
                None if prediction and prediction.get("needs_review") else prediction,
                rules["flags"],
                type_result,
                docs,
            ),
            check=lambda v: isinstance(v, list),
            fallback=["Hãy trao đổi kết quả với nhân viên y tế."],
        )
        result = dict(
            prediction=prediction,
            comparison=pairs,
            model_warnings=warnings,
            model_error=None if prediction else warnings[0],
            explanation=explanation,
            conflicts=conflicts,
            type_prediction=type_prediction,
            type_error=next((w for w in warnings if w.startswith("NHIS")), None),
            rule_status=rules["status"],
            rule_flags=rules["flags"],
            type_analysis=type_result,
            advice=advice,
            evidence=docs,
        )
        result["summary"] = flow.call(
            "AdviceExplanationAgent",
            lambda: local_summary(result),
            fallback="Hãy xem chi tiết từng mục bên dưới.",
        )
        return {**result, **flow.finish(self.monitor)}

    def _retrieve(self, flow, query, *, remote=False, embedding=False):
        kb = self.kb if remote or not self.kb.neo4j else self.local_kb
        docs = flow.call(
            "KnowledgeAgent",
            lambda: kb.search(query, allow_embedding=embedding, entity_only=flow.task == "assessment"),
            timeout=12 if embedding else 5,
            check=lambda ds: (
                isinstance(ds, list)
                and all(d.get("id") and d.get("text") and d.get("title") for d in ds)
            ),
            fallback=[],
        )
        if not docs and (kb is not self.local_kb or embedding):
            docs = flow.call(
                "LocalRetrieval",
                lambda: self.local_kb.search(query),
                timeout=4,
                check=lambda ds: (
                    isinstance(ds, list)
                    and all(d.get("id") and d.get("text") and d.get("title") for d in ds)
                ),
                fallback=[],
            )
        flow.messages[-1].evidence = [d["id"] for d in docs]
        if not docs:
            flow.mark("no_evidence")
        elif kb.degraded or flow.messages[-1].sender == "LocalRetrieval":
            flow.mark("fallback")
        return docs

    def answer_question(
        self,
        question,
        assessment=None,
        allow_external_llm=False,
        history=None,
        stream=False,
        *,
        allow_embedding=False,
        personal=False,
    ):
        # No drafts are streamed. The UI only receives verified or locally extracted answers.
        flow = Workflow("chat")

        def reply(answer, docs=None, used=False, route="local"):
            flow.call("CoordinatorAgent", lambda: route, task="reply")
            flow.mark(route)
            return {
                "answer": answer,
                "evidence": docs or [],
                "llm_used": used,
                "no_evidence": not docs,
                "route": route,
                "private": route == "personal",
                **flow.finish(self.monitor),
            }

        if warning := flow.call(
            "SafetyAgent",
            lambda: self.safety.check(question),
            fallback="Không kiểm tra được độ an toàn. Vui lòng thử lại sau.",
        ):
            flow.mark("blocked")
            return reply(warning, route="safety")
        if personal or re.search(
            r"\b(diem (du doan |so )?(cua )?(toi|minh)|ket qua (vua roi|cua (toi|minh))|ho so cua (toi|minh)|giai thich ket qua danh gia)\b",
            normalize(question),
        ):
            if not assessment or assessment.get("errors"):
                return reply(
                    "Hãy hoàn tất đánh giá ở tab đầu trước khi xem giải thích.", route="personal"
                )
            return reply(
                flow.call(
                    "AdviceExplanationAgent",
                    lambda: local_summary(assessment),
                    fallback="Không đọc được kết quả trong phiên.",
                ),
                assessment.get("evidence"),
                route="personal",
            )
        if self._is_greeting(question):
            return reply(self._suggestion_answer("Chào bạn! Bạn có thể hỏi về các chủ đề sau."))
        previous = []
        history = history or []
        for user, assistant in zip(history, history[1:]):
            if (
                user.get("role") == "user"
                and assistant.get("role") == "assistant"
                and not assistant.get("no_evidence")
                and not assistant.get("private")
                and not user.get("private")
            ):
                previous.append(user["content"])
        context = previous[-min(2, config.MAX_HISTORY_TURNS) :] if config.MAX_HISTORY_TURNS else []
        q = normalize(question)
        followup = (
            bool(context)
            and len(q.split()) <= 10
            and bool(
                re.search(
                    r"\b(con|vay|do|nay|no|the|nhin an|thi sao|tai sao|bien chung|trieu chung)\b", q
                )
            )
        )
        query = question
        if (
            followup
            and not topics(q)
            and not re.search(r"\b(dien thoai|bong da|thoi tiet|mua|gia|chung khoan)\b", q)
        ):
            query = context[-1] + " " + question
        docs = []
        if in_scope(query):
            # Explicit permission covers the current question only. Follow-ups
            # expanded with local history never leave the device via embeddings.
            docs = self._retrieve(
                flow, query, remote=query == question, embedding=allow_embedding and query == question
            )
            docs = self._relevant_evidence(query, docs, followup, bool(context))
            specific_terms = self._meaningful_terms(query) - set(
                "dai thao duong benh toi minh nguoi roi lam nen can dang khi duoc lieu them mac nhung giup khi bi cac khac nhau giua tim hieu muon".split()
            )
            if specific_terms:
                supported = set().union(
                    *(self._meaningful_terms(d["title"] + " " + d["text"]) for d in docs)
                )
                missing = specific_terms - supported
                if (
                    (len(missing) >= 2 and not topics(query) - {"tongquan"})
                    or re.search(
                        r"\b(gia bao nhieu|bao nhieu tien|chi phi|sau rieng|thuoc nam|chua dut|phep mau|bao hiem|gia ban|o dau|chua tan goc)\b",
                        q,
                    )
                    or "chua duoc" in q
                    or "chua khoi" in q
                    or (not specific_terms & supported and not topics(query) - {"tongquan"})
                ):
                    docs = []
        if not docs:
            if flow.messages[-1].sender == "KnowledgeAgent":
                flow.mark("no_evidence")
            return reply(
                self._suggestion_answer("Chưa tìm thấy bằng chứng phù hợp trong kho kiến thức."),
                route="no_evidence",
            )
        external = allow_external_llm and query == question
        answer, used = flow.call(
            "VerificationAgent",
            lambda: self.advice_agent.answer(question, docs, external),
            timeout=15 if external else None,
            check=lambda pair: bool(pair[0]) and isinstance(pair[1], bool),
            fallback=(docs[0]["text"] + " [S1]", False),
        )
        flow.mark("verified" if used else "fallback" if external else "extract")
        result = reply(answer, docs, used, "verified" if used else "extract")
        if stream:
            result["answer_stream"] = iter(re.findall(r"\S+\s*", answer))
            result["stream_state"] = {"llm_used": used}
        return result

    _normalize = staticmethod(normalize)

    @classmethod
    def _is_greeting(cls, text: str) -> bool:
        tokens = cls._normalize(text).split()
        greeting_tokens = {
            "chao",
            "ban",
            "xin",
            "hello",
            "hi",
            "hey",
            "alo",
            "cam",
            "on",
        }
        return bool(tokens) and len(tokens) <= 5 and set(tokens) <= greeting_tokens

    @classmethod
    def _suggestion_answer(cls, intro: str) -> str:
        suggestions = "\n".join(f"- {item}" for item in cls.SUGGESTED_QUESTIONS)
        return f"{intro}\n\n{suggestions}"

    @classmethod
    def _meaningful_terms(cls, text: str) -> set[str]:
        return {
            token
            for token in cls._normalize(text).split()
            if (len(token) > 2 or token.isdigit()) and token not in cls.STOP_WORDS
        }

    @classmethod
    def _relevant_evidence(
        cls,
        question: str,
        docs: list[dict[str, Any]],
        is_short_followup: bool,
        has_history_context: bool,
    ) -> list[dict[str, Any]]:
        if not docs:
            return []
        question_terms = cls._meaningful_terms(question)
        relevant: list[dict[str, Any]] = []
        for doc in docs:
            text_terms = cls._meaningful_terms(
                " ".join(str(doc.get(field, "")) for field in ("title", "text", "original_text"))
            )
            overlap = question_terms & text_terms
            lexical_match = bool(question_terms) and (
                (len(question_terms) == 1 and overlap)
                or (len(overlap) >= 2 and len(overlap) / len(question_terms) >= 0.34)
            )
            semantic_score = float(doc.get("semantic_score", 0.0) or 0.0)
            semantic_match = semantic_score >= config.RAG_MIN_SEMANTIC_SCORE
            if is_short_followup and question_terms:
                semantic_match = semantic_match and bool(overlap)
            elif is_short_followup:
                semantic_match = semantic_match and has_history_context
            subject_match = bool(topics(question).intersection(doc.get("topics", [])))
            if doc.get("topics") and topics(question) and not subject_match and not semantic_match:
                continue
            if lexical_match or semantic_match or subject_match:
                relevant.append(doc)
        return relevant

    def close(self) -> None:
        self.kb.close()
