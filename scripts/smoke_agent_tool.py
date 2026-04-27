"""Smoke test for the new retrieve_song_context tool executor (no LLM calls)."""

from src.agent import _exec_retrieve_song_context
from src.retriever import SongLoreRetriever

retriever = SongLoreRetriever.from_directory()

# Happy path
print("\n[happy path] query='chill study', song_ids=[2,4,9], top_k=3")
out = _exec_retrieve_song_context(
    {"query": "chill late-night studying", "song_ids": [2, 4, 9], "top_k": 3},
    retriever,
)
print(f"  count={out['count']}")
for p in out["passages"]:
    print(f"  song_id={p['song_id']} score={p['score']:.3f} src={p['source']}")
    print(f"    snippet: {p['snippet'][:90]}…")

# Validation: empty query
print("\n[empty query]")
out = _exec_retrieve_song_context(
    {"query": "", "song_ids": [1, 2, 3]}, retriever
)
print(f"  -> {out}")

# Validation: bad song_ids type
print("\n[bad song_ids type — string instead of list]")
out = _exec_retrieve_song_context(
    {"query": "happy", "song_ids": "1,2,3"}, retriever
)
print(f"  -> {out}")

# Validation: mixed valid/invalid ids
print("\n[mixed valid + invalid ids]")
out = _exec_retrieve_song_context(
    {"query": "happy upbeat", "song_ids": [1, "abc", 5, None, 10]}, retriever
)
print(f"  count={out['count']} rejected={out.get('rejected_song_ids')}")
for p in out["passages"]:
    print(f"  song_id={p['song_id']} score={p['score']:.3f}")

# Validation: top_k clamp
print("\n[top_k=999 should clamp to 10]")
out = _exec_retrieve_song_context(
    {"query": "music", "song_ids": list(range(1, 19)), "top_k": 999}, retriever
)
print(f"  count={out['count']}")

# Edge: song_ids not in index
print("\n[song_ids not in index]")
out = _exec_retrieve_song_context(
    {"query": "happy", "song_ids": [99, 100, 101]}, retriever
)
print(f"  -> {out}")
