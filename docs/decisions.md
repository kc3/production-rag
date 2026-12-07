# Decision log

Short entries, newest first: what was chosen, what it was weighed against, and the
evidence. Longer rationale for the original design is in the README's
"Design decisions" table.

## 2026-12-06 · Keyword search: Postgres full text with `ts_rank`, OR-ed query terms

**Chosen:** keyword search over the generated `chunks.tsv` column. The question's
stemmed, non-stop-word lexemes are OR-ed into one `tsquery`, and matches are
ranked with `ts_rank`.

**Instead of:**
- *BM25* (`pg_search` / ParadeDB, or `rank-bm25` in memory). True BM25 weights rare
  terms (IDF), but `pg_search` is not available on standard RDS, and an in-memory
  index is rebuilt in every container and cannot be shared across ECS tasks.
  Hybrid retrieval fuses by rank (RRF), so the keyword side only has to rank
  exact-term matches well, not produce calibrated scores.
- *`websearch_to_tsquery` / `plainto_tsquery`*. Both AND every word, so a
  natural-language question ("What was Meta's headcount at the end of 2025?")
  matches almost no chunk.
- *`ts_rank_cd`* (cover density). Measured on the 24 answerable golden questions
  (approximate local chunking): hit@6 0.29 vs 0.54 for `ts_rank` without filters,
  0.67 vs 0.79 with oracle filters. Cover density rewards query words that sit
  close together, which suits short phrase queries, not a long OR of scattered
  words. Length-normalised variants were no better.

**Revisit if:** eval shows keyword recall is the bottleneck in hybrid retrieval;
then try `pg_search` on self-managed Postgres, or an external BM25 index.

## 2026-12-06 · Fusion: Reciprocal Rank Fusion, k = 60

**Chosen:** RRF over the dense and keyword top-20 lists, score = Σ 1/(60 + rank).

**Instead of:** a weighted sum of normalised scores, which needs cosine similarity
and full-text scores on one scale and a weight to tune on 24 questions (an
overfitting risk). k = 60 is the value from Cormack et al. (2009); not tuned.
