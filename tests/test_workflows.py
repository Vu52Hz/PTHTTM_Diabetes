import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from diabetes_app import config
from diabetes_app.agents import CoordinatorAgent
from diabetes_app.api import app
from diabetes_app.knowledge.graph import NODES, edges, neighborhood
from diabetes_app.knowledge.pdf_loader import extract_pdf_file, file_sha256
from diabetes_app.knowledge.review import approved_pages, update
from diabetes_app.learning import choose, learn, transition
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
