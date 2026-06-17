import os
import chromadb
import litellm

_collection = None
_DB_PATH = os.path.join(os.path.dirname(__file__), ".adk", "chroma")


def get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=_DB_PATH)
        _collection = client.get_or_create_collection(
            name="qa_cache",
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def _embed(text: str) -> list[float]:
    response = litellm.embedding(model="text-embedding-3-small", input=[text])
    return response.data[0]["embedding"]


def upsert(
    normalized_question: str,
    core_intent: str,
    answer_summary: str,
    category: str,
    key_entities: list[str],
) -> None:
    text = f"{normalized_question} {core_intent}"
    get_collection().upsert(
        ids=[normalized_question],
        embeddings=[_embed(text)],
        documents=[text],
        metadatas=[{
            "answer_summary": answer_summary,
            "category": category,
            "key_entities": ", ".join(key_entities),
        }],
    )


def search(question: str, threshold: float = 0.20) -> str | None:
    col = get_collection()
    if col.count() == 0:
        return None
    results = col.query(query_embeddings=[_embed(question)], n_results=1)
    distances = results["distances"][0]
    if distances and distances[0] < threshold:
        return results["metadatas"][0][0]["answer_summary"]
    return None
