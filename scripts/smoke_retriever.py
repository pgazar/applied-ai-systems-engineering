"""
Quick smoke test for the TF-IDF retriever.
Run from the project root:  python smoke_retriever.py
You can delete this file once Step 1 is verified.
"""

from __future__ import annotations

from src.retriever import SongLoreRetriever


def _print_hits(label: str, query: str, retriever: SongLoreRetriever) -> None:
    print(f"\n[{label}]  query: {query!r}")
    hits = retriever.retrieve(query, top_k=3)
    if not hits:
        print("  (no hits)")
        return
    for h in hits:
        print(f"  song_id={h.song_id:<3} score={h.score:.3f}  src={h.source}")


def main() -> None:
    retriever = SongLoreRetriever.from_directory()
    print(f"Indexed {retriever.size} lore documents")
    print(f"Song ids: {retriever.song_ids}")

    _print_hits("chill study",   "chill late-night studying lofi focused", retriever)
    _print_hits("workout",       "high energy intense workout pumping cardio", retriever)
    _print_hits("nostalgic",     "nostalgic acoustic country road trip warm", retriever)
    _print_hits("party dance",   "upbeat danceable party summer night", retriever)
    _print_hits("filtered",      "happy upbeat", retriever)  # all candidates

    # Filtered retrieval: restrict to a known top-K from the recommender
    print("\n[filtered to song_ids=[1, 5, 10, 17]]  query: 'happy upbeat dance'")
    for h in retriever.retrieve(
        "happy upbeat dance", song_ids=[1, 5, 10, 17], top_k=3
    ):
        print(f"  song_id={h.song_id:<3} score={h.score:.3f}  src={h.source}")


if __name__ == "__main__":
    main()
