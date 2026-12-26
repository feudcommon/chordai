"""python -m agent.cli analyze song.wav   |   python -m agent.cli chat song.wav"""
import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

from .session import SongSession


def main():
    parser = argparse.ArgumentParser(prog="agent.cli")
    parser.add_argument("command", choices=["analyze", "chat"])
    parser.add_argument("audio")
    parser.add_argument("--out", default="output")
    parser.add_argument("--stems", action="store_true", help="run Demucs first (analyze only)")
    parser.add_argument("--notes", action="store_true", help="run Basic Pitch too (analyze only)")
    parser.add_argument("--separator", metavar="CKPT", help="use your U-Net instead of Demucs")
    parser.add_argument("--chord-model", metavar="CKPT", help="use your Transformer instead of templates")
    args = parser.parse_args()

    backends, tag = {}, ""
    if args.separator or args.chord_model:
        from research.infer import chords_with_transformer, separate_with_unet

        if args.separator:
            backends["separate"] = partial(separate_with_unet, checkpoint=args.separator)
        if args.chord_model:
            backends["chords"] = partial(chords_with_transformer, checkpoint=args.chord_model)
        # different weights must not reuse each other's cached results
        digest = hashlib.sha256()
        for path in (args.separator, args.chord_model):
            digest.update(Path(path).read_bytes() if path else b"-")
        tag = digest.hexdigest()[:8]
    session = SongSession(args.audio, Path(args.out) / tag, backends)

    if args.command == "analyze":
        if args.stems or args.separator:
            session.separate_stems()
        if args.notes:
            session.transcribe_notes()
        session.roman_numeral_analysis()
        session.export_midi()
        print(json.dumps({k: v for k, v in session.data.items() if k != "notes"}, indent=2))
        return

    from .loop import Agent
    from .retrieval.cross_encoder import CrossEncoderReranker
    from .retrieval.sentence_transformer import SentenceTransformerEmbedder
    from .tools import Toolbox

    embedder = SentenceTransformerEmbedder(
        "BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: ")
    reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    agent = Agent(Toolbox(session, embedder, reranker))
    print("Ask about the song (Ctrl+D to quit).")
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question:
            print(agent.ask(question))
            print("  [tools: " + ", ".join(f"{n}{'' if ok else ' (failed)'}" for n, ok in agent.trace) + "]")


if __name__ == "__main__":
    main()
