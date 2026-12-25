import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from diabetes_app.knowledge.loader import load_knowledge_documents
from scripts import ingest_knowledge as ingest


class CuratedIngestionTest(unittest.TestCase):
    def setUp(self):
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(
            patch.multiple(
                ingest.config,
                PDF_TRANSLATION_ENABLED=True,
                NEO4J_URI="bolt://test",
                NEO4J_PASSWORD="test",
                GEMINI_API_KEY="test",
                EMBEDDING_DIMENSION=2,
            )
        )
        for target in (
            "diabetes_app.knowledge.pdf_pipeline.process_pdf_corpus",
            "diabetes_app.knowledge.review.approved_pages",
            "diabetes_app.knowledge.loader._local_files",
        ):
            self.enterContext(patch(target, side_effect=AssertionError(target)))
        self.gemini = self.enterContext(patch.object(ingest, "GeminiEmbeddingModel"))
        self.driver = self.enterContext(patch.object(ingest.GraphDatabase, "driver"))
        self.session = self.driver.return_value.session.return_value.__enter__.return_value
        self.session.run.return_value.single.return_value = {"state": "ONLINE"}

    def run_cli(self, *args):
        with patch.object(sys, "argv", ["ingest_knowledge", "--curated-only", *args]):
            ingest.main()

    def test_only_json_files_are_used_and_both_are_required(self):
        with TemporaryDirectory() as folder:
            seed = Path(folder) / "seed_knowledge.json"
            seed.write_text(json.dumps([{"id": "a"}]), encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                load_knowledge_documents(seed, curated_only=True)
            seed.with_name("curated_knowledge.json").write_text('[{"id":"b"}]', encoding="utf-8")
            docs = load_knowledge_documents(seed, curated_only=True)
            self.assertEqual([d["id"] for d in docs], ["a", "b"])

    def test_preview_validates_real_graph_without_services(self):
        ingest.config.NEO4J_URI = ingest.config.GEMINI_API_KEY = ""
        self.run_cli()
        self.assertIn("quan hệ có mã minh chứng", self.output.getvalue())
        self.driver.assert_not_called()
        self.gemini.assert_not_called()

    def test_rejects_translation_and_conflicting_modes(self):
        for flags in (["--translate"], ["--publish", "--graph-only"]):
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                self.run_cli(*flags)
        self.driver.assert_not_called()
        self.gemini.assert_not_called()

    def test_rejects_invalid_inputs_before_opening_connections(self):
        doc = {"id": "a", "title": "A", "text": "B", "source_id": "s"}
        for docs in (
            [doc, doc],
            [dict(doc, translation_status="machine_translated")],
            [dict(doc, translation_segments=[])],
            [dict(doc, embedding=[1.0, 0.0])],
            [doc],  # Missing all evidence referenced by graph.csv
        ):
            with patch.object(ingest, "load_knowledge_documents", return_value=docs):
                with self.assertRaises(ValueError):
                    self.run_cli("--publish")
        self.driver.assert_not_called()
        self.gemini.assert_not_called()

    def test_graph_only_skips_gemini(self):
        ingest.config.GEMINI_API_KEY = ""
        self.run_cli("--graph-only")
        self.gemini.assert_not_called()
        self.session.execute_write.assert_called_once()
        writer, chunks, with_vectors = self.session.execute_write.call_args.args
        self.assertIs(writer, ingest._write_curated)
        self.assertFalse(with_vectors)
        self.assertTrue(chunks)
        self.assertTrue(all("embedding" not in c for c in chunks))

    def test_publish_embeds_only_titles_and_text_before_single_write(self):
        embed = self.gemini.return_value.embed
        embed.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]
        self.run_cli("--publish")
        self.session.execute_write.assert_called_once()
        writer, chunks, with_vectors = self.session.execute_write.call_args.args
        self.assertIs(writer, ingest._write_curated)
        self.assertTrue(with_vectors)
        self.assertEqual(
            [text for call in embed.call_args_list for text in call.args[0]],
            [f"title: {c['title']} | text: {c['text']}" for c in chunks],
        )
        self.assertTrue(all(c["embedding"] == [1.0, 0.0] for c in chunks))

    def test_database_unavailable_skips_gemini(self):
        self.driver.return_value.verify_connectivity.side_effect = RuntimeError("offline")
        with self.assertRaisesRegex(RuntimeError, "offline"):
            self.run_cli("--publish")
        self.gemini.assert_not_called()
        self.driver.return_value.close.assert_called_once()

    def test_invalid_vectors_prevent_writes(self):
        for vec in ([0.0, 0.0], [float("nan"), 1.0], [1.0]):
            self.gemini.return_value.embed.side_effect = lambda texts: [vec] * len(texts)
            with self.assertRaises((ValueError, RuntimeError)):
                self.run_cli("--publish")
        self.session.execute_write.assert_not_called()

    def test_transaction_rejects_missing_vectors_and_incomplete_graph(self):
        for count in (0, 1):
            tx = MagicMock()
            tx.run.return_value.single.side_effect = [{"total": 1, "vectors": count}, {"total": 0}]
            with patch.object(ingest, "_upsert_documents"), patch.object(ingest, "publish"):
                with self.assertRaisesRegex(RuntimeError, "Hủy giao dịch"):
                    ingest._write_curated(tx, [{"id": "abc"}], True)
