"""
Vector Store
Uses ChromaDB for persistent long-term memory storage and semantic retrieval.
Falls back gracefully if ChromaDB is unavailable.
"""

import logging
import uuid
from typing import Optional
from datetime import datetime

logger = logging.getLogger(__name__)

try:
    import chromadb
    from chromadb.config import Settings
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False
    logger.warning("ChromaDB not installed. Vector store will be disabled.")

from core.config import config


class VectorStore:
    """ChromaDB-backed semantic memory store."""

    def __init__(self):
        self._client = None
        self._collection = None
        self._fallback: list[dict] = []  # in-memory fallback
        self._init_chroma()

    def _init_chroma(self) -> None:
        if not CHROMA_AVAILABLE:
            logger.warning("VectorStore: running in fallback (in-memory) mode.")
            return
        try:
            self._client = chromadb.PersistentClient(
                path=config.CHROMA_PERSIST_DIR,
                settings=Settings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                name=config.CHROMA_COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(f"VectorStore: ChromaDB initialized at {config.CHROMA_PERSIST_DIR}")
        except Exception as e:
            logger.error(f"VectorStore: ChromaDB init failed: {e}. Using fallback.")
            self._client = None
            self._collection = None

    def store(self, content: str, metadata: Optional[dict] = None) -> str:
        """Store a document and return its ID."""
        doc_id = str(uuid.uuid4())
        meta = metadata or {}
        meta["timestamp"] = datetime.utcnow().isoformat()

        if self._collection is not None:
            try:
                self._collection.add(
                    documents=[content],
                    metadatas=[meta],
                    ids=[doc_id],
                )
                logger.debug(f"VectorStore: stored doc {doc_id}")
                return doc_id
            except Exception as e:
                logger.error(f"VectorStore: store error: {e}")

        # Fallback
        self._fallback.append({"id": doc_id, "content": content, "metadata": meta})
        return doc_id

    def retrieve(self, query: str, top_k: int = None) -> list[dict]:
        """Retrieve the most semantically relevant documents for a query."""
        k = top_k or config.MEMORY_TOP_K

        if self._collection is not None:
            try:
                results = self._collection.query(
                    query_texts=[query],
                    n_results=min(k, self._collection.count() or 1),
                )
                docs = []
                for i, doc in enumerate(results["documents"][0]):
                    docs.append({
                        "content": doc,
                        "metadata": results["metadatas"][0][i],
                        "id": results["ids"][0][i],
                    })
                return docs
            except Exception as e:
                logger.error(f"VectorStore: retrieve error: {e}")

        # Fallback: return last k items
        return [
            {"content": d["content"], "metadata": d["metadata"], "id": d["id"]}
            for d in self._fallback[-k:]
        ]

    def count(self) -> int:
        if self._collection is not None:
            try:
                return self._collection.count()
            except Exception:
                pass
        return len(self._fallback)


# Module-level singleton
vector_store = VectorStore()
