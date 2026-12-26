"""In-memory VectorStore: a song plus the theory notes is only a few dozen chunks."""
from .store_base import VectorStore
from .types import Chunk, RetrievedChunk


class MemoryStore(VectorStore):
    def __init__(self) -> None:
        self._rows: dict[str, tuple[Chunk, list[float]]] = {}
        self._generation = 0

    @property
    def generation(self) -> int:
        return self._generation

    def add_chunks(self, chunks, embeddings) -> None:
        for chunk, vector in zip(chunks, embeddings, strict=True):
            self._rows[chunk.id] = (chunk, vector)
        self._generation += 1

    def search(self, query_embedding, top_k):
        scored = [
            RetrievedChunk(c, s, {"dense": s})
            for c, v in self._rows.values()
            for s in [sum(a * b for a, b in zip(query_embedding, v))]  # vectors are unit length
        ]
        return sorted(scored, key=lambda r: -r.score)[:top_k]

    def delete_document(self, doc_id) -> None:
        self._rows = {k: v for k, v in self._rows.items() if v[0].doc_id != doc_id}
        self._generation += 1

    def get_document_chunks(self, doc_id):
        return sorted((c for c, _ in self._rows.values() if c.doc_id == doc_id),
                      key=lambda c: c.chunk_index)

    def get_all_chunks(self):
        return [c for c, _ in self._rows.values()]

    def count(self) -> int:
        return len(self._rows)
