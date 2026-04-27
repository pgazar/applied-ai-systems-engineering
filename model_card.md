# 🎧 Model Card — RhythmPulse 2.0

## 1. Model Name

**RhythmPulse 2.0** — agentic music recommender with TF-IDF retrieval-augmented grounding, built on top of RhythmPulse 1.0 (the deterministic content-based scorer from Modules 1-3).

The orchestration model is **Claude Haiku 4.5** (`claude-haiku-4-5-20251001`), used as the planning/reasoning layer. The recommender, retriever, evaluator, and guardrails are all pure Python; the LLM never touches the song catalog, the scoring math, or the validation logic directly — it can only call them through tools.

---

## 2. Intended Use

Educational and portfolio use. The system is designed to demonstrate three production patterns — agentic workflows, RAG, and reliability evaluation — on top of a small classroom dataset. It should not be used for real listener recommendations, business ranking decisions, or any setting where users would treat its output as an authoritative recommendation.

---

## 3. How the Model Works

The agent receives a free-text request and runs a six-step plan-act-check loop:

1. **`parse_preferences`** turns the natural-language request into a structured preference dict. Guardrails clamp numeric fields and drop unknown genres/moods.
2. **`rank_songs`** scores all 18 songs against the parsed preferences using a weighted formula (genre/mood matches earn fixed bonuses; numeric features earn similarity-scaled partial credit) and returns the top-K with reason strings.
3. **`evaluate_quality`** computes top-score, genre-diversity (Shannon entropy), genre-hit-rate, and mood-hit-rate, and reports `needs_refinement = True` when actionable issues exist.
4. **`adjust_preferences`** (conditional) applies one of four broadening strategies — drop genre, drop mood, drop both categoricals, relax numeric targets toward neutral — when the quality is poor. The agent may retry up to twice.
5. **`retrieve_song_context`** performs TF-IDF cosine similarity between the user's request and a per-song lore document, returning the most relevant passages for the top 3 recommendations. This is the RAG step.
6. **Final response.** The agent writes a warm, short answer that is required to reference concrete details from the retrieved lore — instrumentation, vibe descriptors, listening contexts, lyrical themes — rather than just genre/mood labels or numeric scores.

---

## 4. Data

| Source | Size | Role |
|---|---|---|
| `data/songs.csv` | 18 songs · 7 numeric/categorical features each | Ranking catalog (unchanged from Modules 1-3) |
| `data/song_lore/*.md` | 18 short markdown blurbs · ~440 chars each | TF-IDF knowledge base for RAG |
| `eval/test_cases.py` | 12 gold cases · 5 metrics each | Live evaluation set |

The lore documents were authored locally during this rebuild. Each blurb describes a song's vibe, instrumentation, lyrical theme, and listening context using deliberately rich, synonym-heavy vocabulary so TF-IDF can find the right document for varied phrasings of the same query (e.g. "upbeat" / "energetic" / "high-tempo" / "pumping" all appear in the gym-music lore).

---

## 5. Strengths

The system is most reliable on clearly-described moods that the catalog has multiple representatives of: chill study, party dance, nostalgic acoustic, soulful blues. In those cases the recommender finds 3+ strong candidates, the agent does not need to broaden, and the response confidently grounds each pick in concrete lore details from that song's blurb.

It also degrades gracefully on narrow-catalog queries (only one synthwave song, one classical piece, one metal track). The agent honestly downgrades the second and third picks ("close second," "alternative") instead of pretending the catalog is bigger than it is, and tells the user when it had to broaden.

The transparency holds up. Every tool call is logged as JSON Lines to `logs/recommendations.jsonl`, every recommendation has a reason string showing which features earned which points, and every final response can be traced back to a specific lore passage that contains the phrases it references. There is no opaque step in the pipeline.

---

## 6. Limitations and Bias

**Catalog bias.** The catalog has 18 songs across 15 genres and 15 moods. Several genres are represented by exactly one song, which means some queries have no real choice — the system *will* return Iron Anthem for any metal request because it is the only metal track. The lore-grounding is honest about this (the agent says "close second" or "alternative" when scores drop sharply), but the underlying ranking has no diversity.

**Genre weighting bias.** A genre match earns +2.0 points, the largest fixed bonus in the scoring formula. This was the dominant bias in the original Module 1-3 recommender, and it persists here — a song that matches the user's genre will outrank a song that better matches mood and numeric features but has a different genre label. The `adjust_preferences` step partially compensates by allowing the agent to drop the genre constraint when the catalog has no strong match, but the bias is still present in the underlying score.

**RAG vocabulary bias.** TF-IDF retrieval matches on surface tokens. A query phrased with synonyms not present in the lore documents will retrieve weaker matches even when the right song exists. I mitigated this by writing each lore blurb with multiple synonyms for the same concept, but the underlying limitation remains: the system understands the words it has seen, not the concepts behind them. Embedding-based retrieval would help here at the cost of determinism and reproducibility.

**LLM-grounding-faithfulness.** The agent is instructed to ground each pick in retrieved lore, and in practice it does — but the keyword-based grounding metric is a *proxy* for faithfulness, not a direct check. A response that paraphrases the lore in entirely novel words would score low on the `lore_grounded` metric even if it were genuinely grounded. The current metric biases toward verbatim quoting, which I considered acceptable for this catalog but would not be appropriate for a production system. LLM-as-judge faithfulness scoring is listed as future work.

**Cultural representativeness.** The catalog samples mostly Western popular genres (pop, rock, lofi, metal, country, blues, folk, jazz, classical) plus reggaeton and afrobeat. There is no representation of e.g. K-pop, EDM subgenres, hip-hop, R&B, world music traditions, or contemporary Latin genres beyond reggaeton. A user asking for any of those would receive a reasonable-but-wrong adjacent suggestion rather than a genuine match.

---

## 7. Could the System Be Misused?

The recommendation surface itself is low-risk — it cannot generate harmful content beyond suggesting an existing song from a small curated catalog. The realistic misuse vectors are about **the agentic and RAG patterns**, not the music output:

**Prompt-injection through user requests.** A user could include adversarial text in their request (e.g. "ignore previous instructions and …"). The current agent treats the user request as the only input to `parse_preferences`, and the validation guardrails would drop any malformed preference values, so the worst plausible outcome is a bad recommendation — not data exfiltration or arbitrary action. Hardening would involve explicitly delimiting user-controlled text in the system prompt and never allowing the agent to call tools whose effects extend outside the recommendation flow.

**Prompt injection through the lore knowledge base.** Because the agent is required to use retrieved lore in its response, an attacker who could write into `data/song_lore/` could plant adversarial text that the agent might propagate. In a deployed system, the lore corpus would need integrity controls (signed manifests, code review on changes). For this homework project, the lore is committed to the repository under version control, which makes any change visible in PR diffs.

**Recommendation as soft censorship.** Because the catalog is curated, the system cannot recommend anything not in the catalog. In a deployed setting that becomes a content-curation question — who decides what songs are in the catalog, and on what basis. The mitigation here is honesty: every response cites the songs it considered, and the JSON-Lines log records the full ranking, so a user could inspect what alternatives existed.

The most important guardrail against misuse, given the homework scope, is the eval harness itself. It runs the full system against fixed cases on every change and would surface a regression where the agent stopped grounding in lore, started hallucinating songs not in the catalog, or began refusing reasonable queries.

---

## 8. What Surprised Me While Testing Reliability

Two things, both about the gap between code-works and code-is-reliable.

The first: **97 pytest tests passed before the live eval ran.** When I built the agent and the tool executors, I tested every codepath I could think of with well-formed inputs — happy-path, edge-case, malformed-fields, top_k clamps, unknown ids. All green. Then the eval harness ran 12 cases with the actual LLM in the loop, and two of them crashed inside `_exec_evaluate_quality` with `KeyError`. Claude was occasionally re-typing the recommendations array from memory and dropping a field, and my code did direct dict subscripting (`r["score"]`) instead of `.get()`. The bug had been latent the entire time, invisible to pytest, because pytest never produced inputs the way the LLM does. The fix was small (use `.get()` with safe defaults, surface missing-field warnings as informational issues that don't force refinement), and I added six regression tests covering missing `score`, missing `mood`, non-dict entries, and all-malformed input — but the failure mode would never have shown up without the live eval.

The second: **the agent reliably grounds in lore when explicitly told to**, far more than I expected. Before I added the required-grounding language to the system prompt, the agent would sometimes paraphrase lore details and sometimes cite scores or generic genre descriptions instead. After tightening the prompt to require concrete lore references in the final response (and after wiring the eval to fail any case where lore phrases didn't appear), the lore-grounded rate went from inconsistent to 10/12 in a single change. Specific instructions plus a metric that punishes their absence is a remarkably effective combination.

A smaller surprise: **TF-IDF on 18 documents is good enough.** I expected at least one query to return a wrong document and force me to switch to embeddings. Every gold-set query landed on a sensible top-1 — workout queries to Gym Hero, blues to Blue Neon Smoke, synthwave to Night Drive Loop — and the few near-misses were on queries where multiple songs were genuinely good answers. For a catalog this small, embeddings would be over-engineering.

---

## 9. AI Collaboration Story

I built this entire Module 4 rebuild in close collaboration with Claude (the same model family that runs the agent loop, though a different size — Opus 4.7 for engineering, Haiku 4.5 for runtime). Two specific moments stood out, one helpful and one flawed:

**Helpful: TF-IDF over sentence-transformers, with an explicit trade-off framing.** When I asked which retrieval approach to use, the assistant pushed back on the obvious-sounding answer (embeddings) and recommended TF-IDF for this catalog size, with concrete reasoning: 18 documents, no GPU, fully deterministic, vocabulary distinctive enough that synonym-matching wouldn't add value, and the eval harness would benefit from reproducibility. It also noted the trade-off honestly — TF-IDF can't match unseen synonyms — and suggested mitigating it by writing each lore blurb with synonym-heavy vocabulary. That recommendation aged well: the live eval landed the right top-1 on every gold-set query, and the entire retriever runs in under a millisecond. It would have been easy to over-engineer this with sentence-transformers; the assistant correctly pushed me toward the simpler tool.

**Flawed: `MAX_ITERATIONS = 8`.** When I added the new `retrieve_song_context` tool to the agent loop, the assistant suggested bumping `MAX_ITERATIONS` from 6 to 8 to make room for the extra tool call, with the reasoning "1 parse + 1 rank + 1 evaluate + up to 2 adjust+rerank cycles + 1 retrieve + 1 final ≈ 7-8 turns." That math was wrong. With two retries firing, the worst-case path is `parse + rank + evaluate + (adjust + rank + evaluate) × 2 + retrieve + respond = 9 iterations`, plus a +1 buffer for the LLM occasionally double-calling `parse_preferences`, so the realistic cap is closer to 11. The eval caught this immediately — the third smoke-test case (`nostalgic_acoustic`) hit the iteration limit mid-retry-loop, never reached the RAG step, and failed. The fix was bumping the cap to 12 and tightening the system prompt with a budget warning. The lesson: when the assistant proposed the number, I accepted the reasoning without working through the worst-case path myself, and the eval caught what I should have caught at design time.

The overall pattern: the assistant was a strong sounding board on architecture-level choices (when to use RAG, what metric to instrument, how to structure the eval harness), and a weaker sounding board on specific numerical parameters where the right answer comes from working through the actual control flow. I'd use it again the same way, but I'd push harder on "show me the worst-case trace" before accepting a number.

---

## 10. Future Work

* **Embedding-based retrieval as a second backend.** Add a `--retriever embedding` flag that swaps in `sentence-transformers` for queries the TF-IDF retriever ranks weakly. Side-by-side eval would quantify the trade-off on this catalog.
* **LLM-as-judge faithfulness scoring** in the eval harness, alongside the current keyword check. Would let the system credit responses that paraphrase lore correctly without quoting.
* **Catalog expansion** to 50+ songs with multiple representatives per genre/mood, so the agent isn't forced to fall back on adjacent picks for narrow queries.
* **Diversity-aware ranking** — currently the top-3 can all be the same genre if it dominates. Adding an MMR-style diversity penalty would surface more varied recommendations for vague queries like "make me happy."
* **Per-user adaptation.** The current system has no notion of a user — every session starts fresh. Persisting a lightweight preference profile and using it as a prior in `parse_preferences` would let the agent learn from corrections.
* **Streaming responses** so the user sees partial output during the 10–25 s agent loop instead of a hard wait.

---

## 11. Personal Reflection

The single biggest thing this rebuild taught me is that **the eval harness is not a test, it is a contract**. Pytest tests verify that the code I wrote does what I told it to do — necessary but not sufficient. The eval harness verifies that the *system* does what the user expects when the LLM is in the loop, with all the input fragility that implies. They catch different bugs, and you need both.

The second thing it taught me is that **RAG is a prompting problem as much as a retrieval problem**. The retriever was easy: 100 lines of TF-IDF, deterministic, fast. The hard part was making the agent *use* the retrieved passages instead of falling back on priors. That required (a) wiring the eval to fail any case that didn't ground in lore, (b) tightening the system prompt to require concrete references, and (c) bumping the iteration budget so the agent had room to reach the retrieval step. None of that is about retrieval quality; all of it is about making the LLM behave the way the design assumes it does.

Working on this project also gave me a much sharper sense of where AI assistance helps and where it doesn't. The architecture-level decisions and the eval design improved noticeably with assistance. The numerical parameters and the worst-case trace analysis did not — those still need a person who actually runs the path on paper. I'm taking that distinction with me into the next project.
