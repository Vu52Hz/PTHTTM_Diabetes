// Optional bootstrap only. Use python -m scripts.ingest_knowledge --publish
// to create the configured indexes, sources, chunks and topic links.
CREATE CONSTRAINT source_id_unique IF NOT EXISTS FOR (s:Source) REQUIRE s.id IS UNIQUE;
CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE;
CREATE CONSTRAINT diabetes_type_id_unique IF NOT EXISTS FOR (d:DiabetesType) REQUIRE d.id IS UNIQUE;
CREATE CONSTRAINT topic_id_unique IF NOT EXISTS FOR (t:Topic) REQUIRE t.id IS UNIQUE;

// Diagnostic query for the published knowledge graph.
MATCH (s:Source)<-[:FROM_SOURCE]-(c:Chunk)-[:ABOUT]->(t:Topic)
WHERE c.pipeline = 'diabetes_rag_v2'
RETURN t.id AS topic, count(DISTINCT c) AS passages, count(DISTINCT s) AS sources
ORDER BY passages DESC;

CREATE CONSTRAINT entity_id_unique IF NOT EXISTS FOR (n:MedicalEntity) REQUIRE n.id IS UNIQUE;

// Run scripts.ingest_knowledge --graph-only to load the reviewed triples.
MATCH path=(a:MedicalEntity {id:'type1'})-[*1..2]-(b:MedicalEntity)
WHERE all(r IN relationships(path) WHERE r.pipeline='gc_graph_v3')
RETURN path, [r IN relationships(path) | r.evidence] AS evidence LIMIT 25;

MATCH (c:Chunk)-[:MENTIONS]->(n:MedicalEntity {id:'hba1c'}), (c)-[:FROM_SOURCE]->(s:Source)
RETURN n.name,c.title,s.name,s.url,c.page_start LIMIT 10;
