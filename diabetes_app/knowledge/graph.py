"""Small, source-bound medical graph shared by offline search, Neo4j and the explorer."""

import csv
from collections import defaultdict
from functools import lru_cache

from ..config import PROJECT_ROOT
from .language import normalize, topics

GROUPS = {
    "Disease": {
        "tongquan": "Đái tháo đường",
        "tientieuduong": "Tiền tiểu đường",
        "dka": "Nhiễm toan ceton",
        "haduonghuyet": "Hạ đường huyết",
    },
    "DiabetesType": {
        "type1": "Type 1",
        "type2": "Type 2",
        "thaiky": "Tiểu đường thai kỳ",
        "dachieu": "Type đặc hiệu",
    },
    "Symptom": {"khat": "Khát nhiều", "tieunhieu": "Tiểu nhiều", "metmoi": "Mệt mỏi", "momat": "Mờ mắt"},
    "LaboratoryTest": {
        "hba1c": "HbA1c",
        "ogtt": "OGTT",
        "fasting": "Glucose lúc đói",
        "random_glucose": "Glucose bất kỳ",
        "tukhangthe": "Tự kháng thể",
        "cpeptide": "C-peptide",
    },
    "RiskFactor": {"thuacan": "Thừa cân", "bobua": "Bỏ bữa"},
    "Complication": {
        "thankinh": "Biến chứng thần kinh",
        "than": "Biến chứng thận",
        "mat": "Biến chứng mắt",
        "timmach": "Biến chứng tim mạch",
    },
    "Lifestyle": {
        "dinhduong": "Dinh dưỡng",
        "vandong": "Vận động",
        "dibo": "Đi bộ",
        "diaan": "Phương pháp đĩa ăn",
        "chamsocchan": "Chăm sóc bàn chân",
    },
    "Measurement": {"duonghuyet": "Đường huyết", "insulin": "Insulin", "carb": "Carbohydrate"},
    "ClinicalTopic": {
        "phantype": "Phân biệt type",
        "banchan": "Bàn chân",
        "rangmieng": "Răng miệng",
        "cgm": "Theo dõi glucose liên tục",
    },
    "MedicalGuideline": {"ada": "ADA 2026"},
    "ClinicalRule": {
        "rule_a1c": "Luật HbA1c",
        "rule_fpg": "Luật glucose đói",
        "rule_ogtt": "Luật OGTT",
        "rule_random": "Luật glucose bất kỳ",
    },
}
NODES = {
    key: dict(id=key, name=name, kind=kind)
    for kind, items in GROUPS.items()
    for key, name in items.items()
}
RELATIONS = {
    "RELATED_TO": "Liên quan",
    "MEASURES": "Đo lường",
    "INCLUDES": "Bao gồm",
    "HAS_TYPE": "Phân loại",
    "HAS_RISK_FACTOR": "Yếu tố nguy cơ",
    "HAS_COMPLICATION": "Biến chứng có thể gặp",
    "ASSESSED_BY": "Hỗ trợ đánh giá",
    "USES_TEST": "Dùng xét nghiệm",
    "SUPPORTED_BY": "Theo tài liệu",
    "HAS_SYMPTOM": "Triệu chứng có thể gặp",
    "CARE_TOPIC": "Chăm sóc",
    "PREVENTION_TOPIC": "Chủ đề phòng ngừa",
}


@lru_cache(maxsize=1)
def edges():
    with (PROJECT_ROOT / "data/graph.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if row["subject"] not in NODES or row["object"] not in NODES or row["relation"] not in RELATIONS:
            raise ValueError("Liên kết không hợp lệ trong graph.csv")
    return rows


def entities(text):
    normalized = " " + normalize(text) + " "
    found = (topics(text) & NODES.keys()) | {
        k for k, x in NODES.items() if " " + normalize(x["name"]) + " " in normalized
    }
    if len(found) > 1:
        found.discard("tongquan")
    return sorted(found)


def neighborhood(seeds, depth=2):
    """BFS up to two edges. Preserve direction, evidence and shortest distance."""
    frontier = set(seeds) & NODES.keys()
    seen = set()
    for hop in range(1, min(depth, 2) + 1):
        following = set()
        for row in edges():
            pair = {row["subject"], row["object"]}
            if pair & frontier and not pair & seen:
                yield {**row, "hop": hop}
                following.update(pair)
        seen.update(frontier)
        frontier = following - seen


def format_edge(edge):
    return f"{NODES[edge['subject']]['name']} → {RELATIONS[edge['relation']]} → {NODES[edge['object']]['name']}"


def by_document(query):
    links = defaultdict(list)
    for row in neighborhood(entities(query)):
        links[row["evidence"]].append(row)
    return links


def publish(tx):
    # Labels and relationship types only come from the closed vocabulary above.
    for kind in GROUPS:
        tx.run(
            f"""UNWIND $nodes AS row
            MERGE (n:MedicalEntity {{id:row.id}}) SET n:{kind}, n.name=row.name, n.kind=row.kind""",
            nodes=[n for n in NODES.values() if n["kind"] == kind],
        ).consume()
    tx.run("MATCH (:MedicalEntity)-[r {pipeline:'gc_graph_v3'}]->(:MedicalEntity) DELETE r").consume()
    tx.run("MATCH (:Chunk)-[r:MENTIONS {pipeline:'gc_graph_v3'}]->(:MedicalEntity) DELETE r").consume()
    for rel in RELATIONS:
        tx.run(
            f"""UNWIND $rows AS row
            MATCH (a:MedicalEntity {{id:row.subject}}),(b:MedicalEntity {{id:row.object}})
            MATCH (c:Chunk {{document_id:row.evidence,pipeline:'diabetes_rag_v2'}})
            MERGE (a)-[:{rel} {{pipeline:'gc_graph_v3',evidence:row.evidence}}]->(b)
            MERGE (c)-[:MENTIONS {{pipeline:'gc_graph_v3'}}]->(a)
            MERGE (c)-[:MENTIONS {{pipeline:'gc_graph_v3'}}]->(b)
            MERGE (d:Document {{id:row.evidence}}) SET d.title=c.title
            MERGE (c)-[:PART_OF]->(d)""",
            rows=[e for e in edges() if e["relation"] == rel],
        ).consume()
