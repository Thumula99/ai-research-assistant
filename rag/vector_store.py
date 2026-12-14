from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

from config import CHROMA_PATH, EMBEDDING_MODEL

_client = None
_embedding_model = None


def get_chroma_client():
    global _client
    if _client is None:
        Path(CHROMA_PATH).mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=CHROMA_PATH)
    return _client


def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        try:
            # Prefer local cache first to avoid unnecessary HuggingFace Hub HTTP calls
            _embedding_model = SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
        except Exception:
            try:
                _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
            except RuntimeError as err:
                if "client has been closed" in str(err).lower():
                    try:
                        from huggingface_hub.utils import reset_sessions
                        reset_sessions()
                    except Exception:
                        pass
                    _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
                else:
                    raise
    return _embedding_model


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_embedding_model()
    embeddings = model.encode(texts, normalize_embeddings=True)
    return embeddings.tolist()


def reset_collection(collection_name: str):
    client = get_chroma_client()
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass


def get_collection(collection_name: str):
    client = get_chroma_client()
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def index_chunks(collection_name: str, chunks: list[dict]) -> int:
    """Index chunks into ChromaDB."""
    if not chunks:
        return 0

    reset_collection(collection_name)
    collection = get_collection(collection_name)

    ids = [chunk["id"] for chunk in chunks]
    documents = [chunk["text"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]
    embeddings = embed_texts(documents)

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    return collection.count()


def query_chunks(collection_name: str, question: str, n_results: int = 5) -> list[dict]:
    """Retrieve the most relevant chunks for a follow-up question."""
    collection = get_collection(collection_name)
    query_embedding = embed_texts([question])[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    ids = results.get("ids", [[]])[0]

    for index, doc in enumerate(docs):
        retrieved.append(
            {
                "source_id": f"Source {index + 1}",
                "id": ids[index] if index < len(ids) else "",
                "text": doc,
                "metadata": metas[index] if index < len(metas) else {},
                "distance": distances[index] if index < len(distances) else None,
            }
        )

    return retrieved
