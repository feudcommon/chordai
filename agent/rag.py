"""Dual RAG: one retriever over this song's analysis, one over music theory notes."""
import json
from pathlib import Path

from .retrieval.keyword import KeywordSearcher
from .retrieval.memory_store import MemoryStore
from .retrieval.retriever import Retriever
from .retrieval.types import Chunk


def theory_chunks() -> list[Chunk]:
    text = (Path(__file__).parent / "theory_notes.md").read_text()
    return [Chunk(f"theory:{i}", "theory", "theory_notes.md", part.strip(), i)
            for i, part in enumerate(p for p in text.split("## ") if p.strip())]


def song_chunks(data: dict, per_chunk: int = 8) -> list[Chunk]:
    key = data.get("key") or {}
    texts = [
        f"Song overview. File {data['file']}. Duration {data.get('duration_s')} seconds. "
        f"Tempo {data.get('tempo_bpm')} BPM. Estimated key {key.get('tonic')} {key.get('mode')}."
    ]
    chords = data.get("chords") or []
    for i in range(0, len(chords), per_chunk):
        part = chords[i:i + per_chunk]
        rows = "; ".join(f"{c['start']}-{c['end']}s {c['label']} {c.get('roman') or ''}".strip() for c in part)
        texts.append(f"Chord progression from {part[0]['start']} to {part[-1]['end']} seconds: {rows}")
    return [Chunk(f"song:{i}", "song", data["file"], t, i) for i, t in enumerate(texts)]


class Index:
    def __init__(self, embedder, reranker, threshold: float = 0.2):
        self.embedder = embedder
        self.store = MemoryStore()
        self.retriever = Retriever(embedder, self.store, KeywordSearcher(self.store), reranker,
                                   threshold=threshold)
        self._signature = None

    def load(self, chunks: list[Chunk]):
        signature = json.dumps([c.text for c in chunks])
        if signature == self._signature:
            return
        for doc_id in {c.doc_id for c in self.store.get_all_chunks()}:
            self.store.delete_document(doc_id)
        self.store.add_chunks(chunks, self.embedder.embed_documents([c.text for c in chunks]))
        self._signature = signature

    def search(self, query: str) -> dict:
        result = self.retriever.retrieve(query)
        if not result.confident:
            return {"found": False, "reason": "No passage passed the confidence gate."}
        return {"found": True, "passages": [c.chunk.text for c in result.chunks]}
