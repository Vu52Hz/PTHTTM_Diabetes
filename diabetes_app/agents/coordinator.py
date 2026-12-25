from __future__ import annotations

import re
from typing import Any

from .. import config
from .. import learning as rl
from ..knowledge.graph import by_document
from ..knowledge.language import in_scope, normalize, topics
from ..knowledge.retrieval import KnowledgeBase
from ..prediction.experiments import compare_experiments
from ..prediction.model_service import explain_screening, predict_diabetes_type, type_features
from ..providers.groq_chat import OptionalLLM
from .assessment import (
    CounselingAgent,
    DiabetesPredictionAgent,
    MonitoringAgent,
    NhanesAgent,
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
        self.nhanes_agent = NhanesAgent()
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

    def assess(
        self, features, clinical, type_info, *, family="ml", allow_graph=False, include_experiments=False
    ):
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
        pairs = {"brfss": {}, "nhis": {}, "nhanes": {}}
        warnings, conflicts, docs, decisions, follow_up = [], [], [], [], []
        prediction = type_prediction = nhanes_prediction = None
        experiments = {}
        nhanes_row, nhanes_skip = None, None
        if info.get("request_nhanes_model"):
            nhanes_row, nhanes_skip = flow.call(
                "NhanesAgent",
                lambda: self.nhanes_agent.prepare(features, clinical, info),
                task="nhanes_eligibility",
                fallback=(None, "Không kiểm tra được điều kiện NHANES."),
            )
            if nhanes_skip:
                flow.mark("skipped")
                warnings.append(nhanes_skip)
            elif info["age_years"] < 40:
                warnings.append(
                    "NHANES bỏ sót nhiều trường hợp HbA1c ≥ 5,7% ở nhóm 20–39 tuổi trong tập kiểm tra. Không dùng điểm thấp để loại trừ bệnh."
                )
        if include_experiments and family != "compare":
            warnings.append("Chọn so sánh ML và DL để chạy thêm các mô hình thí nghiệm.")
        explanation = {}
        query = KnowledgeAgent.assessment_query(rules, info)
        if nhanes_row and "HbA1c" not in query:
            query += " HbA1c"
        prompt = None
        if info.get("request_type_model") and info.get("age_at_diagnosis") is None:
            prompt = "Bạn có biết tuổi lúc được chẩn đoán không? Nếu có, hãy bổ sung ở mục Tiền sử rồi phân tích lại."
        elif rules["status"] == "missing":
            prompt = "Bạn có kết quả HbA1c hoặc đường huyết muốn đối chiếu không? Có thể bổ sung ở bước Xét nghiệm rồi phân tích lại."
        state = rl.start(family, bool(prompt), rules["status"] in ("flagged", "deferred", "unavailable"))
        sources = {c["id"]: c for c in self.local_kb.chunks}

        def verify():
            accepted = {}
            for doc in docs:
                src = sources.get(doc["id"])
                if (
                    src
                    and doc["text"] == (src.get("text_vi") or src["text"])
                    and doc["title"] == src["title"]
                ):
                    accepted[doc["id"]] = {
                        **doc,
                        **{
                            k: src.get(k)
                            for k in ("source_url", "source_name", "page_start", "page_end")
                        },
                    }
            return list(accepted.values())

        def run_family(key):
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
            if nhanes_row:
                pairs["nhanes"][key] = flow.call(
                    "NhanesAgent",
                    lambda: self.nhanes_agent.predict(nhanes_row, key),
                    task="nhanes_" + key,
                    check=lambda v: (
                        v["predicted_class"] in (0, 1) and set(v["class_probabilities"]) == {0, 1}
                    ),
                )
                if not pairs["nhanes"][key]:
                    warnings.append(
                        f"NHANES {key.upper()} chưa khả dụng. Kiểm tra gói nhanes_models.zip."
                    )

        def run_experiments(task, outputs):
            if task == "nhis":
                row = type_features(features, info)
            else:
                row = features if task == "brfss" else nhanes_row
            return compare_experiments(task, row, outputs)

        def compare():
            return [
                f"{task.upper()} cho hai nhãn khác nhau giữa ML và DL. Cần xem lại kết quả này."
                for task, outputs in pairs.items()
                if len({v["predicted_class"] for v in outputs.values() if v}) > 1
            ]

        def expand_local():
            links = by_document(query)
            previous = {x["id"] for x in docs}
            return [
                d
                for d in self.local_kb.search(query, limit=12, entity_only=True)
                if d["id"].split("::")[0] in links and d["id"] not in previous
            ][:2]

        # Every transition consumes a pending task or one optional slot.
        for _ in range(12):
            legal = rl.allowed(state)
            action, source = flow.call(
                "QLearningAgent",
                lambda: rl.decide(rl.learn(), state),
                task="select",
                check=lambda v: (
                    isinstance(v, tuple)
                    and len(v) == 2
                    and type(v[0]) is int
                    and v[0] in legal
                    and v[1] in {"Q-learning", "rules", "mandatory"}
                ),
                fallback=(rl.rule(state, legal), "rules"),
            )
            decisions.append(
                dict(
                    action=rl.ACTIONS[action],
                    policy=source,
                    budget=state.budget,
                    allowed=[rl.ACTIONS[k] for k in legal],
                )
            )
            if action == rl.FINISH:
                break
            outcome = {}
            if action in (rl.ML, rl.DL):
                key = "ml" if action == rl.ML else "dl"
                run_family(key)
                outcome["success"] = bool(pairs["brfss"][key])
                outcome["review"] = any(
                    v.get(key) and v[key].get("needs_review") for v in pairs.values()
                )
            elif action == rl.COMPARE:
                conflicts.extend(
                    flow.call(
                        "ModelComparisonAgent",
                        compare,
                        fallback=["Không so sánh được hai mô hình. Cần kiểm tra lại."],
                    )
                )
                outcome["review"] = bool(conflicts)
                if include_experiments:
                    for task, outputs in pairs.items():
                        if outputs.get("ml") and outputs.get("dl"):
                            experiments[task], notes = flow.call(
                                "ModelComparisonAgent",
                                lambda: run_experiments(task, outputs),
                                task="research_" + task,
                                fallback=(
                                    {},
                                    [
                                        f"Không thể đối chiếu thí nghiệm {task.upper()}. Kiểm tra gói ZIP."
                                    ],
                                ),
                            )
                            warnings.extend(notes)
                        elif outputs:
                            warnings.append(f"Thiếu cặp ML và DL cho thí nghiệm {task.upper()}.")
            elif action == rl.CHECK:
                if not pairs["nhis"]:
                    flow.call("NHIS", lambda: None)
                    flow.mark("skipped")
                # Order of execution never changes the user's requested family or ML precedence.
                prediction = next((pairs["brfss"][k] for k in families if pairs["brfss"].get(k)), None)
                type_prediction = next(
                    (pairs["nhis"][k] for k in families if pairs["nhis"].get(k)), None
                )
                nhanes_prediction = next(
                    (pairs["nhanes"][k] for k in families if pairs["nhanes"].get(k)), None
                )
                if nhanes_prediction:
                    labels = {v["predicted_class"] for v in pairs["nhanes"].values() if v}
                    if len(labels) > 1:
                        nhanes_prediction = {**nhanes_prediction, "needs_review": True}
                    if 0 in labels and rules["status"] == "flagged":
                        conflicts.append(
                            "Điểm NHANES thấp không loại trừ cảnh báo từ xét nghiệm đã nhập."
                        )
                conflicts.extend(
                    flow.call(
                        "ConflictDetectionAgent",
                        lambda: self.conflicts.check(
                            prediction, rules, info, type_result, type_prediction
                        ),
                        check=lambda v: isinstance(v, list),
                        fallback=["Chưa kiểm tra được sự nhất quán của các kết quả."],
                    )
                )
                for task, outputs in pairs.items():
                    for key, v in outputs.items():
                        if v and v.get("needs_review"):
                            conflicts.append(
                                f"{task.upper()} {key.upper()} có hai điểm quyết định gần nhau. Tạm hoãn kết luận."
                            )
                if conflicts:
                    flow.mark("review")
                outcome["review"] = bool(conflicts)
            elif action == rl.EXPLAIN:
                explanation = flow.call(
                    "ExplainabilityAgent",
                    lambda: explain_screening(features, family=prediction.get("family", "ml")),
                    check=lambda v: isinstance(v, dict),
                    fallback={},
                )
            elif action == rl.ASK:
                follow_up = flow.call("PatientDataAgent", lambda: [prompt], task="ask_more", fallback=[])
            elif action == rl.SEARCH:
                docs = self._retrieve(flow, query, remote=allow_graph)
                outcome["count"] = len(docs)
            elif action == rl.EXPAND:
                # Only local graph neighbors of the topic. No extra external calls.
                extra = flow.call(
                    "KnowledgeAgent",
                    expand_local,
                    timeout=4,
                    task="expand_graph",
                    fallback=[],
                )
                docs = docs + extra
                outcome["count"] = len(docs)
            elif action == rl.VERIFY:
                docs = flow.call("VerificationAgent", verify, task="verify_sources", fallback=[])
                flow.messages[-1].evidence = [d["id"] for d in docs]
                if not docs:
                    flow.mark("no_evidence")
                outcome["count"] = len({d["id"].split("::")[0] for d in docs})
            state = rl.advance(state, action, **outcome)
        else:
            raise RuntimeError("Quá số bước điều phối")
        if not docs:
            warnings.append("Chưa xác minh được tài liệu phù hợp cho lượt đánh giá này.")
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
            policy_steps=decisions,
            follow_up=follow_up,
            prediction=prediction,
            comparison=pairs,
            model_warnings=warnings,
            model_error=next((w for w in warnings if w.startswith("BRFSS")), None)
            if not prediction
            else None,
            explanation=explanation,
            conflicts=conflicts,
            type_prediction=type_prediction,
            type_error=next((w for w in warnings if w.startswith("NHIS")), None),
            nhanes_prediction=nhanes_prediction,
            nhanes_skip=nhanes_skip,
            experiments=experiments,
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
