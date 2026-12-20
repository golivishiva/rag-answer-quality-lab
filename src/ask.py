"""CLI:  python -m src.ask "What does the learning rate control?" """
import argparse
from .chunking import load_docs, build_chunks
from .config import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, DEFAULT_K
from .generator import answer
from .retriever import Retriever


def main():
    ap = argparse.ArgumentParser(description="Ask the RAG system a question")
    ap.add_argument("question")
    ap.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    ap.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--backend", default="tfidf", choices=["tfidf", "embed"])
    a = ap.parse_args()

    chunks = build_chunks(load_docs(), a.chunk_size, a.overlap)
    retr = Retriever(chunks, a.backend)
    hits = retr.search(a.question, a.k)
    out = answer(a.question, hits)

    print(f"\nQ: {a.question}\nA: {out['answer']}   [{out['mode']}]\n\nSources:")
    for h in hits:
        print(f"  - {h['chunk_id']:<28} score={h['score']:.3f}")


if __name__ == "__main__":
    main()
