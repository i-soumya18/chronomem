"""Architecture B: Traditional dense vector RAG (ChromaDB + all-MiniLM-L6-v2)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from chronomem.architectures.base import SYSTEM_PROMPT, MemoryArchitecture
from chronomem.config import Settings
from chronomem.llm.base import LLMProvider
from chronomem.schemas import ArchitectureID, ConversationTurn, MemoryPrediction
from chronomem.storage.vector_store import ChromaVectorStore, RetrievedDocument, VectorStore


def format_retrieved_context(docs: Sequence[RetrievedDocument]) -> str:
    """Format retrieved vector documents consistently across RAG baselines."""
    lines: list[str] = []
    for doc in docs:
        ts = str(doc.metadata.get("timestamp", "unknown-time"))
        role = str(doc.metadata.get("role", "user")).upper()
        lines.append(f"[{ts}] {role}: {doc.text}")
    return "\n".join(lines) if lines else "(No relevant memories retrieved.)"


class VectorRAGArchitecture(MemoryArchitecture):
    """Baseline B: retrieves top-k semantically similar turns with no temporal validity."""

    architecture_id: ArchitectureID = "B_vector_rag"

    def __init__(
        self,
        llm: LLMProvider,
        settings: Settings,
        *,
        top_k: int = 5,
        vector_store: VectorStore | None = None,
        collection_name: str = "chronomem_vector_rag",
    ) -> None:
        super().__init__(llm, settings)
        self.top_k = top_k
        self._collection_name = collection_name
        self._vector_store: VectorStore | None = vector_store
        self._turns: list[ConversationTurn] = []

    def _store(self) -> VectorStore:
        if self._vector_store is None:
            self._vector_store = ChromaVectorStore(
                persist_dir=self.settings.chroma_path,
                collection_name=self._collection_name,
                embedding_model=self.settings.embedding_model,
            )
        return self._vector_store

    def reset(self) -> None:
        self._turns = []
        self._store().reset_collection()

    def ingest(self, turns: Sequence[ConversationTurn]) -> None:
        ordered = list(turns)
        if not ordered:
            return
        self._turns.extend(ordered)
        self._store().add_documents(
            ids=[t.turn_id for t in ordered],
            texts=[t.content for t in ordered],
            metadatas=[
                {
                    "turn_id": t.turn_id,
                    "timestamp": t.timestamp.isoformat(),
                    "role": t.role,
                }
                for t in ordered
            ],
        )

    def answer(self, question: str, *, query_timestamp: datetime) -> MemoryPrediction:
        retrieved = self._store().search(question, top_k=self.top_k)
        context = format_retrieved_context(retrieved)
        prompt = (
            f"Retrieved memories:\n{context}\n\n"
            f"Current date/time: {query_timestamp.isoformat()}\n"
            f"Question: {question}\n"
            "Answer concisely and accurately using the retrieved memories."
        )
        resp = self.llm.generate(prompt, system_instruction=SYSTEM_PROMPT)
        cost = self.settings.estimate_cost_usd(resp.input_tokens, resp.output_tokens)
        return MemoryPrediction(
            answer=resp.text,
            retrieved_memories=[d.text for d in retrieved],
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            total_tokens=resp.total_tokens,
            latency_ms=resp.latency_ms,
            cost_usd=cost,
            metadata={
                "top_k": self.top_k,
                "ranking": [
                    {
                        "doc_id": d.doc_id,
                        "distance": d.distance,
                        "timestamp": d.metadata.get("timestamp"),
                    }
                    for d in retrieved
                ],
            },
        )
