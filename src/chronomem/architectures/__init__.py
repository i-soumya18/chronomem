"""Registry of the four ChronoMem memory architectures."""

from chronomem.architectures.base import MemoryArchitecture
from chronomem.architectures.full_history import FullHistoryArchitecture
from chronomem.architectures.recency_rag import RecencyWeightedRAGArchitecture
from chronomem.architectures.temporal_memory import TemporalMemoryArchitecture
from chronomem.architectures.vector_rag import VectorRAGArchitecture
from chronomem.config import Settings
from chronomem.llm.base import LLMProvider
from chronomem.schemas import ArchitectureID

ARCHITECTURE_CLASSES: dict[ArchitectureID, type[MemoryArchitecture]] = {
    "A_full_history": FullHistoryArchitecture,
    "B_vector_rag": VectorRAGArchitecture,
    "C_recency_rag": RecencyWeightedRAGArchitecture,
    "D_temporal_memory": TemporalMemoryArchitecture,
}


def build_architecture(
    architecture_id: ArchitectureID,
    llm: LLMProvider,
    settings: Settings,
) -> MemoryArchitecture:
    cls = ARCHITECTURE_CLASSES[architecture_id]
    return cls(llm, settings)


__all__ = [
    "ARCHITECTURE_CLASSES",
    "FullHistoryArchitecture",
    "MemoryArchitecture",
    "RecencyWeightedRAGArchitecture",
    "TemporalMemoryArchitecture",
    "VectorRAGArchitecture",
    "build_architecture",
]
