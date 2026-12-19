"""Optional ChromaDB + sentence-transformers vector store wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class RetrievedDocument:
    """Single vector search result returned by ChromaVectorStore."""

    doc_id: str
    text: str
    distance: float
    metadata: dict[str, Any]


class ChromaVectorStore:
    """Lazy wrapper around ChromaDB using `all-MiniLM-L6-v2` embeddings by default."""

    def __init__(
        self,
        persist_dir: str | Path,
        *,
        collection_name: str = "chronomem",
        embedding_model: str = "all-MiniLM-L6-v2",
    ) -> None:
        try:
            import chromadb
            from chromadb.utils import embedding_functions
        except ImportError as exc:
            raise ImportError(
                "Vector store requires `chromadb` and `sentence-transformers`. "
                'Install with: uv pip install -e ".[memory]"'
            ) from exc

        path = Path(persist_dir)
        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(path))
        self._embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=embedding_model
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=self._embedding_fn,
        )

    def add_documents(
        self,
        ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        if not ids:
            return
        self._collection.upsert(ids=ids, documents=texts, metadatas=metadatas)

    def search(self, query: str, *, top_k: int = 5) -> list[RetrievedDocument]:
        result = self._collection.query(query_texts=[query], n_results=top_k)
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        dists = result.get("distances", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        return [
            RetrievedDocument(
                doc_id=doc_id,
                text=text,
                distance=float(dist),
                metadata=meta or {},
            )
            for doc_id, text, dist, meta in zip(ids, docs, dists, metas, strict=False)
        ]

    def reset_collection(self) -> None:
        name = self._collection.name
        self._client.delete_collection(name)
        self._collection = self._client.get_or_create_collection(
            name=name,
            embedding_function=self._embedding_fn,
        )
