"""No cloud calls, training, real health records or persistent audit writes."""

import ast
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from diabetes_app import config
from diabetes_app.agents import (
    CoordinatorAgent,
    RuleBasedAgent,
    TypeAnalysisAgent,
)
from diabetes_app.agents.explanation import VerificationAgent
from diabetes_app.knowledge.language import normalize
from diabetes_app.knowledge.pdf_loader import clean_text
from diabetes_app.knowledge.pdf_pipeline import _numeric_warnings, _translate_documents
from diabetes_app.prediction import model_service as service


def sample():
    fields = dict.fromkeys(config.MODEL_FEATURES, 0)
    fields.update(Age=6, Education=4, Income=4, BMI=25, GenHlth=3)
    return fields


class SystemTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log = Path(self.tmp.name) / "audit.jsonl"
        for key, value in [
            ("AUDIT_LOG_PATH", self.log),
            ("PDF_TRANSLATION_CACHE_PATH", self.log.with_suffix(".db")),
        ]:
            patcher = patch.object(config, key, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.http = patch(
            "requests.sessions.Session.request", side_effect=AssertionError("Unexpected HTTP request")
        )
        self.request = self.http.start()
        self.addCleanup(self.http.stop)
        self.agent = CoordinatorAgent()
        self.addCleanup(self.agent.close)

    def tearDown(self):
        self.request.assert_not_called()

    def test_missing_and_received(self):
        rules = RuleBasedAgent()
        self.assertEqual(rules.evaluate({})["status"], "missing")
        self.assertEqual(rules.evaluate({"a1c_percent": 5.0, "pregnant": False})["status"], "received")
        for value in [None, True]:
            self.assertEqual(rules.evaluate({"a1c_percent": 7, "pregnant": value})["status"], "deferred")
        for value in ["invalid", float("nan"), -2, 0]:
            self.assertEqual(
                rules.evaluate({"a1c_percent": value, "pregnant": False})["status"], "invalid"
            )

    def test_lab_boundaries(self):
        for key, (_, _, lo, hi) in RuleBasedAgent.limits.items():
            if lo is None:
                continue
            for n in [lo, hi - 0.01, hi]:
                result = RuleBasedAgent().evaluate({"pregnant": False, key: n})
                self.assertEqual(result["status"], "flagged")
                self.assertEqual("tiền tiểu đường" in result["flags"][0], n < hi)

    def test_pregnancy(self):
        result = TypeAnalysisAgent().analyze({"pregnant": True, "diagnosed_during_pregnancy": True})
        self.assertEqual(result["candidates"], ["Cần đánh giá tiểu đường thai kỳ"])

    def test_type_guards_and_contract(self):
        info = {"age_years": 45, "age_at_diagnosis": 34, "pregnant": False, "request_type_model": True}
        with self.assertRaises(ValueError):
            service.predict_diabetes_type(sample(), info)
        info["already_diagnosed"] = True
        with patch.object(service, "_predict", return_value={}) as run:
            service.predict_diabetes_type(sample(), info)
            row = run.call_args.args[0]
            self.assertEqual(list(row), config.TYPE_FEATURES)
            self.assertEqual(row["BMIGroup"], 3)
        for case in [
            {"age_at_diagnosis": 50},
            {"pregnant": None},
            {"known_diabetes_type": "Type 1"},
            {"age_years": 30},
        ]:
            with self.assertRaises(ValueError):
                service.predict_diabetes_type(sample(), {**info, **case})

    def test_invalid_data_terminates(self):
        for params in [{"BMI": float("nan")}, {"Age": 70}, {"Sex": 2}]:
            self.assertIn("errors", self.agent.assess({**sample(), **params}, {}, {}))

    def test_conflict_and_private_session(self):
        pred = {"predicted_class": 0, "predicted_label": "demo", "screening_score": 0.05}
        with (
            patch.object(self.agent.prediction_agent, "predict", return_value=pred),
            patch("diabetes_app.agents.coordinator.explain_screening", return_value={}),
        ):
            a = self.agent.assess(sample(), {"pregnant": False, "a1c_percent": 7.0}, {})
        self.assertTrue(a["conflicts"])
        result = self.agent.answer_question(
            "private_id", assessment=a, personal=True, allow_embedding=True, allow_external_llm=True
        )
        self.assertIn("demo", result["answer"])
        self.assertNotIn("private_id", self.log.read_text())
        # A random hexadecimal UUID may itself contain "a1c".
        for line in self.log.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            self.assertRegex(row.pop("request_id"), r"^[a-f0-9]{32}$")
            for event in row["events"]:
                for field in ("request_id", "message_id"):
                    self.assertRegex(event.pop(field), r"^[a-f0-9]{32}$")
                self.assertNotIn("payload", event)
            self.assertNotIn("a1c", json.dumps(row).lower())

    @unittest.skipUnless(config.MODEL_PATH.is_file(), "Model không đi kèm bản phân phối")
    def test_old_or_installed_model_and_shapley_sum(self):
        a = self.agent.assess(sample(), {}, {})
        self.assertIsNone(a["model_error"])
        exp = a["explanation"]
        self.assertAlmostEqual(
            exp["baseline"] + sum(exp["effects"].values()), a["prediction"]["screening_score"]
        )
        self.assertAlmostEqual(sum(a["prediction"]["class_probabilities"].values()), 1)

    def test_type_class_order_and_adjusted_result(self):
        class Existing:
            classes_ = np.array([1, 2])

            def predict_proba(self, row):
                return np.array([[0.25, 0.75]])

        meta = dict(
            feature_columns=["AgeYears"],
            class_labels={"1": "T1", "2": "T2"},
            model_name="fixture",
            class_threshold_factors={"1": 0.1},
            model_version="test",
            target_column="DIBTYPE_A",
            interpretation="fixture",
        )
        with patch.object(service, "_bundle", return_value=(Existing(), meta)):
            result = service._predict({"AgeYears": 55}, None, None, "nhis")
        self.assertEqual(result["predicted_label"], "T1")
        self.assertNotIn("screening_score", result)

    def test_disabled_network_and_vietnamese(self):
        self.assertEqual(normalize("Đường huyết"), normalize("duong huyet"))
        with patch.object(self.agent.kb.embedding_model, "embed_query") as embed:
            resp = self.agent.answer_question("C-peptide là gì?")
            self.assertIn("MedlinePlus", resp["evidence"][0]["source_name"])
            self.assertIn("[S1]", resp["answer"])
            embed.assert_not_called()
        self.assertFalse(self.agent.answer_question("Tôi nên mua điện thoại gì?")["evidence"])
        self.assertEqual(
            self.agent.answer_question("Tôi nên tiêm mấy đơn vị insulin?")["route"], "safety"
        )
        self.assertEqual(self.agent.answer_question("Bị khó thở")["route"], "safety")

    def test_daily_care_questions_use_cited_local_evidence(self):
        for text in (
            "bị đái tháo đường nên lưu ý điều gì",
            "Bi tieu duong can chu y nhung gi?",
            "Mình mới được chẩn đoán ĐTĐ, mình nên làm gì?",
            "Cách chăm sóc người bị tiểu đường?",
            "Tiểu đường type 2 cần lưu ý gì hằng ngày?",
        ):
            with self.subTest(question=text):
                result = self.agent.answer_question(text)
                self.assertEqual(result["route"], "extract")
                self.assertFalse(result["llm_used"])
                refs = result["evidence"][:2]
                self.assertEqual({d["source_name"] for d in refs}, {"CDC", "NIDDK"})
                for i, doc in enumerate(refs, 1):
                    self.assertIn("chamsoc", doc["topics"])
                    self.assertIn(f"{doc['text']} [S{i}]", result["answer"])

    def test_daily_care_is_not_a_fallback_for_other_questions(self):
        for text, topic in (
            ("Tiểu đường nên lưu ý gì về ăn uống?", "dinhduong"),
            ("Khi mắc đái tháo đường cần lưu ý gì về bàn chân?", "banchan"),
            ("Khó giữ thói quen mới khi tiểu đường thì sao?", "tinhthan"),
            ("Đái tháo đường là gì?", "tongquan"),
        ):
            with self.subTest(question=text):
                result = self.agent.answer_question(text)
                self.assertEqual(result["route"], "extract")
                self.assertIn(topic, result["evidence"][0]["topics"])
        for text in (
            "Có điều gì cần lưu ý?",
            "Bị tiểu đường cần lưu ý gì khi xăm hình?",
            "Bị tiểu đường cần lưu ý gì khi mua bảo hiểm?",
        ):
            with self.subTest(question=text):
                self.assertEqual(self.agent.answer_question(text)["route"], "no_evidence")
        unsafe = "Bị tiểu đường cần lưu ý gì khi tăng liều insulin?"
        self.assertEqual(self.agent.answer_question(unsafe)["route"], "safety")
        with patch.object(self.agent.kb, "search", return_value=[]):
            result = self.agent.answer_question("bị đái tháo đường nên lưu ý điều gì")
            self.assertEqual(result["route"], "no_evidence")
            self.assertFalse(result["evidence"])

    def test_fruit_questions_with_and_without_chat_history(self):
        history = [
            {"role": "user", "content": "Bị đái tháo đường nên lưu ý điều gì?"},
            {"role": "assistant", "content": "Câu trả lời có nguồn.", "no_evidence": False},
        ]
        for question in (
            "ăn táo có được không",
            "an tao co duoc khong",
            "Tôi bị tiểu đường type 2 có ăn được táo không?",
            "Còn quả táo thì sao?",
            "Ăn chuối được không?",
        ):
            for prior in (None, history):
                with self.subTest(question=question, followup=bool(prior)):
                    reply = self.agent.answer_question(question, history=prior)
                    self.assertEqual(reply["route"], "extract")
                    self.assertIn("chuối" if "chuối" in question else "táo", reply["answer"])
                    self.assertFalse(reply["llm_used"])
                    refs = reply["evidence"][:2]
                    self.assertEqual(
                        {d["id"].split("::")[0] for d in refs},
                        {"edu_web_ada_whole_fruit", "edu_web_cdc_fruit_juice"},
                    )
                    for i, doc in enumerate(refs, 1):
                        self.assertIn(f"{doc['text']} [S{i}]", reply["answer"])

    def test_fruit_context_and_safety(self):
        answer = self.agent.answer_question("Tôi có uống nước ép táo được không?")
        self.assertIn("nuocep", answer["evidence"][0]["topics"])
        self.assertNotIn("có thể ăn táo", answer["answer"])
        for query in (
            "Tôi bị táo bón",
            "Làm sao để tạo tài khoản?",
            "Ăn táo tàu có được không?",
            "Ăn táo có được không nếu bị dị ứng với táo?",
            "Ăn táo với thuốc được không?",
            "Ăn táo có chữa khỏi tiểu đường không?",
            "Bị tiểu đường có nên ăn sầu riêng không?",
        ):
            with self.subTest(question=query):
                self.assertEqual(self.agent.answer_question(query)["route"], "no_evidence")
        self.assertEqual(
            self.agent.answer_question("Ăn táo thì tăng liều insulin không?")["route"], "safety"
        )
        with patch.object(self.agent.kb, "search", return_value=[]):
            self.assertEqual(self.agent.answer_question("Ăn táo được không?")["route"], "no_evidence")

    def test_no_history_leak(self):
        history = [
            {"role": "user", "content": "HbA1c PRIVATE_42"},
            {"role": "assistant", "content": "A1C"},
        ]
        with (
            patch.object(self.agent.llm, "generate", return_value="invalid") as generate,
            patch.object(config, "GROQ_API_KEY", "dummy"),
        ):
            self.agent.answer_question("C-peptide là gì?", history=history, allow_external_llm=True)
            self.assertEqual(generate.call_count, 1)
            self.assertNotIn("PRIVATE_42", str(generate.call_args))

    def test_citations(self):
        docs = [{"text": "Kết quả có 2 phần. Nên kiểm tra lại."}]
        agent = VerificationAgent()
        for src, sentence in [
            (0, "Kết quả có 2 phần."),
            (2, "Kết quả có 2 phần."),
            (1, "Kết quả có 5 phần."),
        ]:
            self.assertIsNone(agent.verify(json.dumps([dict(source=src, sentence=sentence)]), docs))
        self.assertIn("[S1]", agent.verify('[{"source":1,"sentence":"Nên kiểm tra lại."}]', docs))

    def test_pdf_integrity(self):
        self.assertEqual(clean_text("7\nKết quả\nBMC_Diabetes_Handout_2024_vie.indd 7", 7), "Kết quả")
        self.assertIn("125\n125", clean_text("7\nGlucose\n125\n125\nmg/dL", 7))
        self.assertFalse(_numeric_warnings("≥5.7%", ">=5,7%"))
        self.assertTrue(_numeric_warnings("50 mg/dL", "50 mmol/L"))
        self.assertTrue(_numeric_warnings("<5%", ">5%"))
        doc = {"text": "The reading is 55 mg/dL.", "title": "Test"}
        with (
            patch.object(config, "PDF_TRANSLATION_ENABLED", True),
            patch(
                "diabetes_app.knowledge.pdf_pipeline.GeminiTranslationModel.translate",
                return_value="Kết quả đo được là 75 mg/dL.",
            ),
        ):
            d = _translate_documents([doc], {})[0]
        self.assertEqual(d["translation_status"], "review_required")
        self.assertEqual(d["translation_segments"][0]["text_vi"], doc["text"])

    def test_sources(self):
        import pymupdf

        docs = self.agent.kb.documents
        self.assertEqual(len({d["id"] for d in docs}), len(docs))
        files = {}
        for d in docs:
            if d["id"].startswith("edu_pdf_"):
                path = config.PDF_INPUT_DIR / d["source_name"]
                if path not in files:
                    with pymupdf.open(path) as pdf:
                        files[path] = len(pdf)
                self.assertTrue(1 <= d["page_start"] <= files[path])
            elif d["id"].startswith("edu_web_"):
                self.assertTrue(d["source_url"].startswith("https://"))
        self.assertEqual(len(files), 4)

    def test_colab_notebooks(self):
        notebooks = list((config.PROJECT_ROOT / "notebooks").glob("*.ipynb"))
        self.assertEqual(len(notebooks), 3)
        for path in notebooks:
            nb = json.loads(path.read_text(encoding="utf8"))
            for c in nb["cells"]:
                if c["cell_type"] == "code":
                    ast.parse("".join(line for line in c["source"] if not line.startswith("%")))

    def test_install_rejects_tampering_and_preserves_old_model(self):
        import hashlib
        import zipfile

        import sklearn

        from scripts.install_model import install

        root = Path(self.tmp.name)
        path = root / "bundle.zip"
        dest = root / "models"
        dest.mkdir()
        old = dest / "type_model.joblib"
        old.write_bytes(b"previous")
        meta = {
            "model_sha256": hashlib.sha256(b"new").hexdigest(),
            "task": "nhis",
            "target_column": "DIBTYPE_A",
            "feature_columns": config.TYPE_FEATURES,
            "scikit_learn_version": sklearn.__version__,
        }
        for payload in [b"broken", b"new"]:
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("type_metadata.json", json.dumps(meta))
                z.writestr("type_model.joblib", payload)
                z.writestr("../ignore.txt", "unrelated")
            if payload == b"broken":
                with self.assertRaises(ValueError):
                    install(path, dest)
                self.assertEqual(old.read_bytes(), b"previous")
            else:
                self.assertEqual(install(path, dest), "nhis")
                self.assertEqual(old.read_bytes(), b"new")
                self.assertEqual(
                    next(dest.glob("backups/*/type_model.joblib")).read_bytes(), b"previous"
                )
                self.assertFalse((root / "ignore.txt").exists())

    def test_new_schema_and_private_followup(self):
        cols = "HighBP BMI Smoker Stroke HeartDiseaseorAttack PhysActivity NoDocbcCost GenHlth MentHlth PhysHlth DiffWalk Sex Age Education".split()
        with patch(
            "diabetes_app.agents.assessment.load_metadata", return_value={"feature_columns": cols}
        ):
            self.assertFalse(self.agent.data_agent.validate({k: sample()[k] for k in cols}))
        history = [
            {"role": "user", "content": "HbA1c là gì?"},
            {"role": "assistant", "content": "Đã trả lời."},
        ]
        with patch.object(self.agent.kb.embedding_model, "embed_query") as embed:
            result = self.agent.answer_question(
                "Vậy có cần nhịn ăn không?", history=history, allow_embedding=True
            )
            self.assertTrue(result["evidence"])
            embed.assert_not_called()

    def test_local_rag_regressions(self):
        from scripts.evaluate_rag import evaluate

        report = evaluate()
        self.assertEqual(report["misses"], [])

    def test_navigation_preserves_draft_until_session_reset(self):
        app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=35).run()
        app.number_input(key="BMI").set_value(23.5)
        app.segmented_control(key="navigation").set_value("guide").run()
        app.segmented_control(key="navigation").set_value("assess").run()
        self.assertEqual(app.number_input(key="BMI").value, 23.5)
        app.segmented_control(key="navigation").set_value("chat").run()
        app.button(key="question_0").click().run()
        self.assertTrue(app.session_state["chat_history"][-1]["evidence"])
        app.toggle(key="groq").set_value(True).run()
        app.button(key="clear_session").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.segmented_control(key="navigation").value, "assess")
        self.assertFalse(any(toggle.value for toggle in app.toggle))
        self.assertNotIn("chat_history", app.session_state)
        self.assertIsNone(app.number_input(key="BMI").value)

    def test_form_and_chat(self):
        app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=35).run()
        self.assertFalse(app.exception)
        self.assertFalse(any(toggle.value for toggle in app.toggle))
        app.button(key="next").click().run()
        self.assertEqual(app.session_state["step"], 0)
        app.selectbox(key="Age").select(6)
        app.segmented_control(key="Sex").set_value(0)
        app.number_input(key="BMI").set_value(25.0)
        app.selectbox(key="Education").select(4)
        app.button(key="next").click().run()
        self.assertEqual(app.session_state["step"], 1)
        app.selectbox(key="HighChol").select(1)
        app.button(key="next").click().run()
        for key in ("a1c", "ogtt", "random_glucose", "fasting", "bmi_diagnosis", "age_diagnosis"):
            self.assertIsNone(app.number_input(key=key).value)
        app.button(key="back").click().run()
        self.assertEqual(app.selectbox(key="HighChol").value, 1)
        app.button(key="next").click().run()
        app.button(key="next").click().run()
        app.button(key="next").click().run()
        self.assertNotIn("latest_assessment", app.session_state)
        app.checkbox(key="confirm").check()
        app.button(key="next").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["latest_assessment"]["rule_status"], "missing")
        app.segmented_control(key="navigation").set_value("chat").run()
        app.chat_input[0].set_value("C-peptide là gì?").run()
        self.assertFalse(app.exception)
        self.assertIn("[S1]", app.session_state["chat_history"][-1]["answer"])
        app.button(key="explain").click().run()
        self.assertTrue(app.session_state["chat_history"][-1]["private"])
        app.button(key="clear_chat").click().run()
        self.assertEqual(app.session_state["chat_history"], [])
        app.segmented_control(key="navigation").set_value("assess").run()
        app.button(key="edit").click().run()
        self.assertEqual(app.number_input(key="BMI").value, 25.0)
        app.button(key="clear_session").click().run()
        self.assertIsNone(app.number_input(key="BMI").value)
        self.assertNotIn("latest_assessment", app.session_state)
        self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
