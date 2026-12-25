from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def project_path(value: str | None, default: str) -> Path:
    raw = value or default
    path = Path(raw).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


MODEL_PATH = project_path(os.getenv("MODEL_PATH"), "models/diabetes_model.joblib")
MODEL_METADATA_PATH = project_path(os.getenv("MODEL_METADATA_PATH"), "models/model_metadata.json")
AUDIT_LOG_PATH = project_path(os.getenv("AUDIT_LOG_PATH"), "logs/agent_trace.jsonl")

PDF_INPUT_DIR = project_path(os.getenv("PDF_INPUT_DIR"), "data/pdf")
PDF_PROCESSED_DOCUMENTS_PATH = project_path(
    os.getenv("PDF_PROCESSED_DOCUMENTS_PATH"),
    "data/processed/pdf_documents.json",
)
PDF_INGESTION_REPORT_PATH = project_path(
    os.getenv("PDF_INGESTION_REPORT_PATH"),
    "data/processed/pdf_ingestion_report.json",
)
PDF_TRANSLATION_CACHE_PATH = project_path(
    os.getenv("PDF_TRANSLATION_CACHE_PATH"),
    "data/processed/translation_cache.sqlite",
)
PDF_GLOSSARY_PATH = project_path(os.getenv("PDF_GLOSSARY_PATH"), "data/medical_glossary_en_vi.json")
TESSERACT_CMD = os.getenv("TESSERACT_CMD", "").strip().replace("\t", "\\t")
_tessdata_dir = os.getenv("TESSDATA_DIR", "").strip().replace("\t", "\\t")
TESSDATA_DIR = project_path(_tessdata_dir, _tessdata_dir) if _tessdata_dir else None
PDF_OCR_LANGUAGES = os.getenv("PDF_OCR_LANGUAGES", "vie+eng").strip()
PDF_OCR_DPI = int(os.getenv("PDF_OCR_DPI", "300"))
PDF_NATIVE_TEXT_MIN_CHARS = int(os.getenv("PDF_NATIVE_TEXT_MIN_CHARS", "80"))
PDF_TRANSLATION_ENABLED = os.getenv("PDF_TRANSLATION_ENABLED", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
GEMINI_TRANSLATION_MODEL = os.getenv("GEMINI_TRANSLATION_MODEL", "gemini-4-hydrogen").strip()
GEMINI_TRANSLATION_TIMEOUT_SECONDS = int(os.getenv("GEMINI_TRANSLATION_TIMEOUT_SECONDS", "90"))
GEMINI_TRANSLATION_MAX_RETRIES = int(os.getenv("GEMINI_TRANSLATION_MAX_RETRIES", "4"))
PDF_TRANSLATION_MAX_OUTPUT_TOKENS = int(os.getenv("PDF_TRANSLATION_MAX_OUTPUT_TOKENS", "4096"))

NEO4J_URI = os.getenv("NEO4J_URI", "").strip()
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j").strip()
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j").strip() or "neo4j"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2").strip()
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "768"))
GEMINI_EMBEDDING_TIMEOUT_SECONDS = int(os.getenv("GEMINI_EMBEDDING_TIMEOUT_SECONDS", "60"))

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").strip()
GROQ_CHAT_MODEL = os.getenv("GROQ_CHAT_MODEL", "qwen/qwen3.8-27b").strip()
GROQ_TIMEOUT_SECONDS = int(os.getenv("GROQ_TIMEOUT_SECONDS", "45"))
MAX_HISTORY_TURNS = max(0, int(os.getenv("MAX_HISTORY_TURNS", "8")))
RAG_CHUNK_SIZE_CHARS = int(os.getenv("RAG_CHUNK_SIZE_CHARS", "900"))
RAG_CHUNK_OVERLAP_CHARS = int(os.getenv("RAG_CHUNK_OVERLAP_CHARS", "150"))
PDF_TRANSLATION_CHUNK_CHARS = int(os.getenv("PDF_TRANSLATION_CHUNK_CHARS", str(RAG_CHUNK_SIZE_CHARS)))
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "5"))
RAG_MIN_SEMANTIC_SCORE = float(os.getenv("RAG_MIN_SEMANTIC_SCORE", "0.6"))
RAG_CANDIDATE_MULTIPLIER = int(os.getenv("RAG_CANDIDATE_MULTIPLIER", "3"))
RAG_HYBRID_ALPHA = float(os.getenv("RAG_HYBRID_ALPHA", "0.65"))
RAG_RRF_K = int(os.getenv("RAG_RRF_K", "60"))
RAG_VECTOR_INDEX = os.getenv("RAG_VECTOR_INDEX", "kb_chunk_vector_768").strip()
RAG_FULLTEXT_INDEX = os.getenv("RAG_FULLTEXT_INDEX", "kb_chunk_search").strip()

MODEL_FEATURES = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income",
]

CLASS_LABELS = {
    0: "Không tiểu đường hoặc chỉ trong thai kỳ (nhãn khảo sát)",
    1: "Tiền tiểu đường (nhãn khảo sát)",
    2: "Tiểu đường (nhãn khảo sát)",
}

TYPE_MODEL_PATH = project_path(os.getenv("TYPE_MODEL_PATH"), "models/type_model.joblib")
TYPE_METADATA_PATH = project_path(os.getenv("TYPE_METADATA_PATH"), "models/type_metadata.json")
TYPE_FEATURES = ["AgeYears", "AgeAtDiagnosis", "BMIGroup", "Sex", "HighBP", "HighChol"]
NHANES_MODEL_PATH = project_path(os.getenv("NHANES_MODEL_PATH"), "models/nhanes_model.joblib")
NHANES_METADATA_PATH = project_path(os.getenv("NHANES_METADATA_PATH"), "models/nhanes_metadata.json")
NHANES_FEATURES = ["Age", "Sex", "BMI", "Waist", "Smoker", "HighBP", "HDL", "Cholesterol"]
