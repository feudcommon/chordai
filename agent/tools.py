"""Typed tools exposed to the LLM. The model never supplies file paths."""
from .rag import Index, song_chunks, theory_chunks


def _tool(name: str, description: str, query: bool = False) -> dict:
    params = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
    if query:
        params["properties"] = {"query": {"type": "string", "description": "Search question"}}
        params["required"] = ["query"]
    return {"type": "function", "function": {"name": name, "description": description, "parameters": params}}


TOOL_SPECS = [
    _tool("separate_stems", "Split the song into drums, bass, other and vocals. Slow; improves later transcription."),
    _tool("transcribe_chords", "Get the chord timeline, estimated key and tempo."),
    _tool("transcribe_notes", "Transcribe individual notes of the pitched parts."),
    _tool("roman_numeral_analysis", "Get each chord as a roman numeral in the estimated key."),
    _tool("export_midi", "Export the transcription to a MIDI file."),
    _tool("search_song_context", "Search what has already been analysed about this song.", query=True),
    _tool("search_music_theory", "Search music theory notes.", query=True),
]


class Toolbox:
    def __init__(self, session, embedder, reranker, threshold: float = 0.2):
        self.session = session
        self.song = Index(embedder, reranker, threshold)
        self.theory = Index(embedder, reranker, threshold)

    def call(self, name: str, args: dict) -> dict:
        """Always returns a dict, so a failure reaches the model as data instead of crashing."""
        try:
            if name not in {s["function"]["name"] for s in TOOL_SPECS}:
                raise ValueError(f"Unknown tool: {name}")
            searching = name.startswith("search_")
            expected = {"query"} if searching else set()
            if set(args) != expected or (searching and not isinstance(args["query"], str)):
                raise ValueError(f"{name} expects arguments: {sorted(expected)}")
            if name == "search_song_context":
                self.song.load(song_chunks(self.session.data))
                result = self.song.search(args["query"])
            elif name == "search_music_theory":
                self.theory.load(theory_chunks())
                result = self.theory.search(args["query"])
            else:
                result = getattr(self.session, name)()
            return {"ok": result.get("found", True), **result}
        except Exception as exc:  # reported to the model
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
