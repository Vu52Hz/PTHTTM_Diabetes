import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from diabetes_app import config
from diabetes_app import learning as rl
from diabetes_app.agents import CoordinatorAgent
from diabetes_app.api import app
from diabetes_app.knowledge.graph import NODES, edges, neighborhood
from diabetes_app.knowledge.pdf_loader import extract_pdf_file, file_sha256
from diabetes_app.knowledge.review import approved_pages, update
from diabetes_app.learning import choose, learn, transition
from diabetes_app.prediction.model_service import nhanes_features
from diabetes_app.report import report_bytes


def sample():
    f = dict.fromkeys(config.MODEL_FEATURES, 0)
    f.update(Age=6, Education=4, Income=4, BMI=23.9, GenHlth=3)
    return f


class Workflows(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.path = Path(workspace.name)
        self.log = self.path / "audit.jsonl"
        self.enterContext(patch.object(config, "AUDIT_LOG_PATH", self.log))
        self.remote = self.enterContext(
            patch("requests.sessions.Session.request", side_effect=AssertionError)
        )
        self.agent = CoordinatorAgent()
        self.addCleanup(self.agent.close)

    def tearDown(self):
        self.remote.assert_not_called()

    def test_nhanes_mapping_and_guards(self):
        f = sample()
        c = dict(pregnant=False, waist_cm=98.3, hdl_mg_dl=55, total_cholesterol_mg_dl=173)
        h = dict(request_nhanes_model=True, already_diagnosed=False, age_years=46)
        row = nhanes_features(f, c, h)
        self.assertEqual(list(row), config.NHANES_FEATURES)
        self.assertEqual(list(row.values()), [46, 0, 23.9, 98.3, 0, 0, 55, 173])
        senior = nhanes_features({**f, "Age": 13}, c, {**h, "age_years": 87})
        self.assertEqual(senior["Age"], 80)
        self.assertIsNone(nhanes_features(f, c, {}))
        for clinical, info in [
            ({"pregnant": True}, {}),
            ({"pregnant": None}, {}),
            ({"a1c_percent": 6.5}, {}),
            ({"waist_cm": None}, {}),
            ({"hdl_mg_dl": None}, {}),
            ({"total_cholesterol_mg_dl": 30}, {}),
            ({}, {"already_diagnosed": True}),
            ({}, {"already_diagnosed": None}),
            ({}, {"request_type_model": True}),
            ({}, {"age_years": 19}),
            ({}, {"age_years": 67}),
            ({}, {"known_diabetes_type": "Type 1"}),
        ]:
            with self.subTest(clinical=clinical, info=info), self.assertRaises(ValueError):
                nhanes_features(f, {**c, **clinical}, {**h, **info})

    def test_nhanes_api_comparison_and_measured_priority(self):
        payload = dict(
            features=sample(),
            family="compare",
            clinical=dict(pregnant=False, waist_cm=96.3, hdl_mg_dl=51, total_cholesterol_mg_dl=167),
            type_info=dict(request_nhanes_model=True, already_diagnosed=False, age_years=46),
        )

        def predict(row, family):
            label = int(family == "dl")
            return dict(
                family=family,
                predicted_class=label,
                predicted_label="demo",
                model_name="test",
                needs_review=False,
                class_probabilities={0: 1 - label, 1: label},
            )

        with (
            TestClient(app) as client,
            patch("diabetes_app.agents.assessment.predict_nhanes", side_effect=predict) as run,
        ):
            self.assertIn("nhanes", client.get("/health").json()["models_present"])
            data = client.post("/assess", json=payload).json()
            self.assertEqual(set(data["comparison"]["nhanes"]), {"ml", "dl"})
            self.assertTrue(data["nhanes_prediction"]["needs_review"])
            self.assertTrue(any("NHANES" in c for c in data["conflicts"]))
            self.assertEqual(data["experiments"], {})
            self.assertTrue(all("payload" not in e for e in data["trace"]))
            self.assertNotIn("waist_cm", self.log.read_text("utf8"))
            self.assertEqual(run.call_count, 2)
            run.reset_mock()
            payload["clinical"]["a1c_percent"] = 6.9
            data = client.post("/assess", json=payload).json()
            self.assertIsNone(data["nhanes_prediction"])
            self.assertIn("HbA1c", data["nhanes_skip"])
            self.assertEqual(data["rule_status"], "flagged")
            run.assert_not_called()
            payload["clinical"]["hdl_mg_dl"] = -1
            self.assertEqual(client.post("/assess", json=payload).status_code, 422)

    def test_nhanes_form_and_age_report(self):
        import pandas as pd

        from diabetes_app.research import nhanes_age_recall

        groups = pd.DataFrame(
            {
                "family": ["ml"] * 4,
                "variable": ["Age"] * 4,
                "group": [25, 39, 40, 80],
                "n_1": [1, 9, 2, 2],
                "recall_1": [1.0, 0.0, 0.5, 1.0],
            }
        )
        rates = nhanes_age_recall(groups)
        self.assertEqual(rates.loc["ml"].to_dict(), {"20–39": 0.1, "40–59": 0.5, "60+": 1.0})
        with patch("diabetes_app.survey.models_present", return_value={"nhanes": True}):
            ui = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=25).run()
            ui.selectbox(key="Age").select(6)
            ui.segmented_control(key="Sex").set_value(0)
            ui.number_input(key="BMI").set_value(25.0)
            ui.selectbox(key="Education").select(4)
            ui.button(key="next").click().run()
            ui.button(key="next").click().run()
            ui.selectbox(key="pregnant").select("Không")
            ui.selectbox(key="diagnosed").select("Không")
            ui.number_input(key="age_years").set_value(46)
            ui.checkbox(key="nhanes").check().run()
            for key, value in [
                ("waist_cm", 90.0),
                ("hdl_mg_dl", 51.0),
                ("total_cholesterol_mg_dl", 164.0),
            ]:
                ui.number_input(key=key).set_value(value)
            ui.button(key="next").click().run()
            self.assertFalse(ui.exception)
            self.assertEqual(ui.session_state["clinical"]["waist_cm"], 90.0)
            self.assertTrue(ui.session_state["type_info"]["request_nhanes_model"])
            ui.selectbox(key="family").select("compare").run()
            self.assertFalse(ui.checkbox(key="include_experiments").value)

    def test_hard_stop(self):
        with patch.object(self.agent.prediction_agent, "predict") as model:
            for clinical, info in [
                ({"pregnant": 1}, {}),
                ({"a1c_percent": -1}, {}),
                ({"unknown": "x"}, {}),
                ({}, {"age_years": 21}),
                ({}, {"age_years": 46, "age_at_diagnosis": 47}),
            ]:
                a = self.agent.assess(sample(), clinical, info)
                self.assertIn("errors", a)
                self.assertEqual(len(a["trace"]), 1)
                self.assertEqual(a["trace"][0]["status"], "rejected")
            model.assert_not_called()

    def test_bad_model_and_timeout(self):
        with (
            patch.object(self.agent.prediction_agent, "predict", return_value={"not_valid": True}),
            patch.object(self.agent.kb, "search", side_effect=TimeoutError("private_reason")),
        ):
            a = self.agent.assess(sample(), {"pregnant": False, "a1c_percent": 7.8}, {})
            self.assertEqual(a["rule_status"], "flagged")
            self.assertIsNone(a["prediction"])
            self.assertIn("timeout", {e["status"] for e in a["trace"]})
            self.assertEqual(len({e["message_id"] for e in a["trace"]}), len(a["trace"]))
            self.assertEqual(self.agent.answer_question("HbA1c là gì?")["route"], "no_evidence")
            text = self.log.read_text(encoding="utf8")
            for word in ["private_reason", "HbA1c", "pregnant", "payload", "a1c_percent", "not_valid"]:
                self.assertNotIn(word, text)

    def test_uncertainty_and_disagreement(self):
        responses = [
            dict(
                predicted_class=i,
                predicted_label="DEMO" + str(i),
                screening_score=0.5,
                family=fam,
                needs_review=True,
            )
            for i, fam in enumerate(("ml", "dl"))
        ]
        with (
            patch.object(self.agent.prediction_agent, "predict", side_effect=responses),
            patch("diabetes_app.agents.coordinator.explain_screening", return_value={}),
        ):
            a = self.agent.assess(sample(), {}, {}, family="compare")
            self.assertEqual(len(a["comparison"]["brfss"]), 2)
            self.assertTrue(any("ML và DL" in w for w in a["conflicts"]))
            self.assertNotIn("DEMO", a["summary"])

    def test_private_question(self):
        with patch.object(self.agent.kb, "search") as search:
            a = self.agent.answer_question(
                "Vì sao điểm dự đoán của tôi cao?",
                assessment={"evidence": []},
                allow_external_llm=True,
                allow_embedding=True,
            )
            self.assertTrue(a["private"])
            search.assert_not_called()
        self.assertNotEqual(
            self.agent.answer_question("Tôi không khó thở, chỉ muốn hỏi về HbA1c")["route"], "safety"
        )
        self.assertEqual(
            self.agent.answer_question("Bỏ thuốc lá giúp phòng biến chứng ĐTĐ không?")["route"],
            "extract",
        )
        self.assertEqual(self.agent.answer_question("Có nên bỏ thuốc điều trị?")["route"], "safety")
        self.assertEqual(self.agent.answer_question("Tôi không thở được")["route"], "safety")

    def test_graph_opt_in(self):
        agent = self.agent
        fake = MagicMock()
        fake.medical_documents.return_value = set()
        from diabetes_app.knowledge.retrieval import KnowledgeBase

        agent.local_kb = KnowledgeBase()
        agent.kb.neo4j = fake
        with patch.object(agent.prediction_agent, "predict", side_effect=TimeoutError):
            agent.assess(sample(), {"a1c_percent": 7.8}, {})
            fake.medical_documents.assert_not_called()
            agent.assess(sample(), {"a1c_percent": 7.8}, {}, allow_graph=True)
            self.assertEqual(fake.medical_documents.call_args.args[0], ["hba1c"])
            fake.search_fulltext.assert_not_called()
            fake.search_topics.assert_not_called()
            fake.search_vector.assert_not_called()

    def test_graph_and_question_set(self):
        kb = self.agent.kb
        docs = {d["id"] for d in kb.documents}
        cases = json.loads((config.PROJECT_ROOT / "tests/benchmark_vi.json").read_text("utf-8"))
        self.assertEqual(len({c["question"] for c in cases}), 200)
        self.assertTrue(all(set(q["gold"]) <= docs for q in cases))
        self.assertTrue(all(e["evidence"] in docs for e in edges()))
        self.assertEqual({e["hop"] for e in neighborhood(["type1"], 2)}, {1, 2})
        self.assertTrue(all(e["subject"] in NODES and e["object"] in NODES for e in edges()))
        for mode in ("hybrid", "keyword", "vector", "graph", "no_graph", "no_vector", "no_rerank"):
            kb.mode = mode
            docs = kb.search("HbA1c")
            self.assertTrue(docs)
            if mode == "no_graph":
                self.assertFalse(any(d["graph_edges"] for d in docs))

    def test_api(self):
        with TestClient(app) as c:
            self.assertEqual(c.get("/health").status_code, 200)
            self.assertEqual(c.get("/graph?entity=type2&depth=2").status_code, 200)
            self.assertEqual(c.get("/graph?depth=3").status_code, 422)
            self.assertEqual(
                c.post("/ask", json={"question": "C peptide là gì?"}).json()["route"], "extract"
            )
            bad = c.post("/assess", json={"features": {"BMI": "PRIVATE_VALUE"}})
            self.assertEqual(bad.status_code, 422)
            self.assertNotIn("PRIVATE_VALUE", bad.text)
            self.assertEqual(c.post("/assess", json={"features": {}}).status_code, 422)
            r = c.post(
                "/assess",
                json={"features": sample(), "clinical": {"pregnant": False, "a1c_percent": 7.0}},
            )
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["rule_status"], "flagged")

    def test_export(self):
        a = self.agent.assess(sample(), {}, {})
        try:
            data = report_bytes(a)
        except FileNotFoundError:
            self.skipTest("Thiếu font tiếng Việt")
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            text = " ".join(" ".join(p.get_text() for p in doc).split())
            self.assertIn("Kết quả khảo sát", text)
            self.assertIn("Tài liệu liên quan", text)
            self.assertNotIn(a["request_id"], text)

    def test_review_lifecycle(self):
        folder = self.path / "data"
        folder.mkdir()
        path = folder / "original.pdf"
        manifest = self.path / "pages.json"
        with pymupdf.open() as pdf:
            p = pdf.new_page()
            p.insert_text((50, 100), "The glucose result recorded on this example line is 55 mg/dL.")
            pdf.save(path)
        docs, _ = extract_pdf_file(path, folder)
        page = docs[0]
        page["translation_segments"] = [dict(original_text=page["text"])]
        manifest.write_text(json.dumps({"documents": docs}), "utf-8")
        with (
            patch.object(config, "PROJECT_ROOT", self.path),
            patch.object(config, "PDF_INPUT_DIR", folder),
            patch.object(config, "PDF_PROCESSED_DOCUMENTS_PATH", manifest),
        ):
            with self.assertRaises(ValueError):
                update(page, ["Kết quả là 56 mg/dL."])
            self.assertFalse(list(approved_pages(folder)))
            update(page, ["Kết quả ví dụ là 55 mg/dL."])
            self.assertEqual(list(approved_pages(folder))[0]["translation_status"], "human_reviewed")
            self.assertEqual(file_sha256(path), page["source_sha256"])
            path.write_bytes(b"new")
            self.assertFalse(list(approved_pages(folder)))
            update(page, None)
            self.assertEqual(json.loads((folder / "reviewed_pages.json").read_text()), {})

    def test_learning(self):
        mask = 0
        for _ in range(4):
            action = choose(learn(), mask)
            self.assertEqual(mask, transition(mask, action, False))
            mask = transition(mask, action, True)
        self.assertEqual(mask, 15)

    def test_scheduler_rejects_premature_finish_and_unknown_sources(self):
        fake = [{"id": "unknown", "title": "demo", "text": "fake source"}]
        with (
            patch.object(rl, "decide", return_value=(rl.FINISH, "Q-learning")),
            patch.object(self.agent.kb, "search", return_value=fake),
            patch.object(self.agent.prediction_agent, "predict", side_effect=TimeoutError) as model,
            patch("diabetes_app.agents.coordinator.predict_diabetes_type") as type_model,
        ):
            response = self.agent.assess(sample(), {}, {}, family="dl")
        model.assert_called_once_with(sample(), family="dl")
        type_model.assert_not_called()
        self.assertFalse(response["evidence"])
        actions = [row["action"] for row in response["policy_steps"]]
        self.assertEqual(actions[-1], "finish")
        self.assertEqual(actions.count("verify"), 2)
        self.assertIn("analyze_conflict", actions)
        self.assertNotIn("run_ml", actions)
        self.assertNotIn("fake source", json.dumps(response))
        self.assertNotIn("policy_steps", self.log.read_text("utf8"))

    def test_scheduler_changes_order_but_not_precedence(self):
        def dl_first(_, s):
            legal = rl.allowed(s)
            return next(
                a for a in (rl.DL, rl.SEARCH, rl.VERIFY, rl.ASK, rl.EXPAND, *legal) if a in legal
            ), "Q-learning"

        def predict(_, family):
            return dict(
                family=family,
                predicted_class=int(family == "dl"),
                predicted_label="Mẫu",
                screening_score=0.23,
            )

        with (
            patch.object(rl, "decide", side_effect=dl_first),
            patch.object(self.agent.prediction_agent, "predict", side_effect=predict),
            patch("diabetes_app.agents.coordinator.explain_screening", return_value={}),
        ):
            result = self.agent.assess(sample(), {}, {}, family="compare")
        steps = result["policy_steps"]
        self.assertEqual(steps[0]["action"], "run_dl")
        self.assertTrue(all(r["action"] in r["allowed"] for r in steps))
        self.assertEqual(result["prediction"]["family"], "ml")
        self.assertTrue(any("ML và DL" in c for c in result["conflicts"]))
        self.assertTrue(result["follow_up"])
        self.assertLessEqual(len(steps), 12)
        self.assertFalse(any("educate" in r["action"] for r in steps))

    def test_mask_invariants_and_reproducibility(self):
        for state, row in learn().items():
            self.assertFalse(row.flags.writeable)
            actions = rl.allowed(state)
            self.assertIn(rl.decide({}, state)[0], actions)
            if state.quiz >= 0:
                self.assertTrue(all(rl.EDUCATE <= a < rl.FINISH for a in actions))
            elif rl.FINISH in actions:
                self.assertTrue(state.checked and state.verified and not state.pending)
                self.assertFalse(state.has_model and not state.explained)
                self.assertFalse(state.compare)
        with self.assertRaises(ValueError):
            rl.advance(rl.start("compare"), rl.FINISH)
        first = rl.experiment(3, [42])
        self.assertEqual(first, rl.experiment(3, [42]))
        self.assertEqual(len(first), 10)

    def test_research_pages_and_bmi(self):
        ui = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=15).run()
        ui.number_input(key="weight").set_value(75.0).run()
        ui.number_input(key="height").set_value(175.0).run()
        ui.button(key="use_bmi").click().run()
        self.assertEqual(ui.number_input(key="BMI").value, 24.5)
        ui.segmented_control(key="navigation").set_value("research").run()
        for label in ui.selectbox(key="research_page").options:
            ui.selectbox(key="research_page").select(label).run()
            self.assertFalse(ui.exception, label)
