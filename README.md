# kb hybrid retrieval (keyword + vector, fused by RRF)

Hybrid retrieval for a knowledge base: a keyword path and a pgvector cosine
path each return their top N, reciprocal rank fusion merges them, adjacent
chunks of the same document version are collapsed into one candidate, and the
list is truncated to the caller's k. Every parameter arrives from the process
environment and is echoed back in the trace of each search.

This repository is a self-contained backend service. It contains fictional test
data only; no real organisation, person or document appears in it.

## Pipeline and why the order matters

```
keyword top N (ts_rank_cd)  \
                              >-- RRF (k=60) --> merge adjacent --> truncate k
vector top N (cosine <=>)   /
```

1. **Both paths first.** Each path is limited to `RETRIEVE_TOP_N` (50 by
   default) so one path cannot flood the fusion with a thousand rows.
2. **Fusion.** `score = sum(1 / (RRF_K + rank))` over the paths that returned
   the chunk, rank starting at 1. A chunk found by both paths therefore beats a
   chunk found by one, even when that chunk was rank 1 in its single path.
3. **Merge.** Chunks of the same `(document_id, version_id)` whose
   `chunk_index` differs by exactly 1 become one candidate: text joined by a
   newline, `page_start` = min of the run, `page_end` = max, `merged_from` keeps
   the ids. A gap (3 then 5) is not a run, so it stays two candidates.
4. **Truncate.** Only now is the list cut to `FINAL_K` (20) / the caller's k.
   Merging before the cut keeps a document whose chunks sit at ranks 21-23 from
   disappearing entirely; cutting before the merge would have deleted them.

### Determinism

Two chunks can share a score: 1/(60+r) repeats across paths and is not
injective. Python's sort is stable, but stability only preserves the input
order, and the input order comes from two SQL queries. So the sort key carries
an explicit total order:

```python
def sort_key(candidate: Candidate) -> tuple:
    """Total order: higher score first, then chunk id ascending."""
    return (-candidate.rrf_score, candidate.chunk_id)
```

`chunk_id` is unique, so the key is unique, so the result depends on the
candidate set alone. See `tests/test_determinism.py` and
`docs/checks/ac2-determinism.log`.

## Requirements

- Python 3.11 or newer (tested on 3.11.9)
- PostgreSQL 16 with the pgvector extension, version 0.8.x (tested on 16.4 and
  pgvector 0.8.7). The HNSW index needs pgvector 0.5 or newer; iterative scan
  on filtered queries needs 0.8 or newer.

## Install

```
python -m venv .venv
.venv/Scripts/activate        # Windows
source .venv/bin/activate     # Linux or macOS
pip install -r requirements.txt
```

Expected: `Successfully installed` followed by the pinned versions, ending with
`pytest-8.3.4`.

## Database

Create a database and let the migration install the extension:

```
createdb kb_hybrid
set KB_DSN=postgresql+psycopg://USER:PASSWORD@PG_HOST:5432/kb_hybrid
python -m alembic upgrade head
```

Expected: `INFO  [alembic.runtime.migration] Running upgrade  -> 0001_initial`.
The migration runs `CREATE EXTENSION IF NOT EXISTS vector` and creates
`kb_document`, `kb_document_version`, `kb_chunk`, a GIN index on the stored
tsvector and an HNSW index with `vector_cosine_ops`.

## Corpus

```
python tools/build_corpus.py
```

Expected: `chunks= 318 documents= 46`, and four files under `data/corpus/`.
The corpus is generated from a fixed seed, so re-running it reproduces the same
JSON byte for byte. It holds 318 fictional chunks across 46 documents and 60
document versions: bulk procedure text, duplicate pairs with identical wording,
the keyword-only and vector-only fixtures for AC1, an archived document and an
inactive chunk for AC3, and a contiguous plus a gapped run for AC4.

Load it:

```
python -m app.seed_cli
```

Expected: `{"chunks": 318, "documents": 46, "versions": 60}`.

## Run

Command line:

```
python -m app --query "门岗凭条核验" --org org-demo-01 --site site-demo-01
```

Expected: a JSON object with `trace` and `candidates`; the trace shows
`retrieve_top_n=50`, `rrf_k=60`, `hnsw_ef_search=100`, `final_k=20` and the
counts at each stage.

HTTP:

```
uvicorn app.api:app_from_env --factory
curl -X POST /kb/hybrid-search -H "content-type: application/json" \
  -d "{\"query\":\"门岗凭条核验\",\"org_id\":\"org-demo-01\",\"site_id\":\"site-demo-01\"}"
```

Expected: HTTP 200 with `candidates` and `trace`. Requesting with an unknown
`org_id` returns 200 and an empty candidate list; a missing `org_id` is rejected
with 422.

## Test

The suite needs a PostgreSQL 16 database with pgvector. It rebuilds the schema
through the migration and reseeds the corpus in a session-scoped fixture, so
point it at a scratch database, not production.

```
set KB_TEST_DSN=postgresql+psycopg://USER:PASSWORD@PG_HOST:5432/kb_hybrid_test
python -m pytest -q
```

Expected: `100 passed`, exit code 0, in a few seconds. Without `KB_TEST_DSN` the
database-backed tests skip instead of failing, and the pure-Python tests still
run.

Evidence logs:

```
python tools/run_checks.py
echo %ERRORLEVEL%
```

Expected: `PASS ac1-both-paths.log` and the same for ac2, ac3 and ac4, then
`AC_TOTAL=4` and `EXIT=0`. The logs land in `docs/checks/`; each carries the
fixed five-column header `AC编号 | 状态项 | 期望值 | 实测值 | 证据文件` and a
final `RESULT=PASS` line.

## Parameters

| Variable | Default | Meaning |
| --- | --- | --- |
| `KB_DSN` | none | runtime connection string; the `postgresql+psycopg://` driver name is required |
| `KB_TEST_DSN` | none | test database; falls back to `KB_DSN` |
| `RETRIEVE_TOP_N` | 50 | rows taken from each path before fusion |
| `RRF_K` | 60 | denominator offset in `1 / (k + rank)` |
| `HNSW_EF_SEARCH` | 100 | `hnsw.ef_search`, applied with `SET LOCAL` per search |
| `FINAL_K` | 20 | candidates returned after merge and truncation |
| `KEYWORD_QUERY_MODE` | `or` | `or` or `and` between keyword lexemes |
| `KB_STATEMENT_TIMEOUT_MS` | 15000 | transaction-local statement timeout |

`EMBED_DIM` is read and validated but fixed at 1024, because that is the
dimension of the `vector(1024)` column; changing it is a migration, not a
setting. The trace lists every parameter together with whether it came from the
environment or from the default (`sources`), which is what makes a log line
enough to replay a search.

## Trace

```json
{
  "query": "门岗凭条核验",
  "k": 20,
  "scope": {"org_id": "...", "site_id": "...", "restricted": false},
  "params": {"retrieve_top_n": 50, "rrf_k": 60, "hnsw_ef_search": 100, "final_k": 20},
  "keyword_hits": 50,
  "vector_hits": 50,
  "fused_candidates": 66,
  "merged_candidates": 28,
  "returned": 20,
  "path_mix_after_cut": {"both": 18, "keyword_only": 1, "vector_only": 1, "total": 20},
  "filters": "kb_document.status=active, ...",
  "order": "keyword_topn -> vector_topn -> rrf -> merge_adjacent -> truncate",
  "elapsed_ms": 11.4
}
```

`docs/checks/trace-sample.log` holds a real one from the check run.

## Integration point with S3-KB-012

The keyword path is defined by a protocol, not by a concrete class:

```python
class KeywordSearcher(Protocol):
    def search(self, conn, query: str, ctx: UserContext, limit: int, mode: str) -> list[KeywordHit]: ...
```

To use the real S3-KB-012 implementation, pass it in:

```python
searcher = HybridSearcher(engine, config, keyword_searcher=YourS3KB012Searcher())
```

Nothing else changes: the vector path, the fusion, the merge and the trace stay
as they are, because the protocol returns `KeywordHit` records with the same
fields the local `PgKeywordSearcher` produces. This repository ships that local
implementation (plain lexeme OR over jieba tokens, `ts_rank_cd`, chunk-id
tiebreak) so it stands alone; it does not claim to be the other ticket's code.

## Layout

```
app/config.py      environment parsing, validation, trace block
app/db.py          engine and DSN handling, extension check, timeout
app/models.py      kb_document / kb_document_version / kb_chunk and indexes
app/scope.py       UserContext and the visibility predicate shared by both paths
app/tokenizer.py   one tokenizer for indexing and querying
app/embedding.py   deterministic local embedder and vector helpers
app/keyword.py     KeywordSearcher protocol, PgKeywordSearcher, StubKeywordSearcher
app/vector.py      cosine search with SET LOCAL hnsw.ef_search
app/rrf.py         fuse_rrf and the deterministic sort key
app/merge.py       merge_adjacent and page-range handling
app/hybrid.py      hybrid_search orchestration and trace
app/api.py         FastAPI router
app/seed.py        corpus loader
data/corpus/       generated fictional corpus (JSON)
migrations/        Alembic revision 0001_initial
tests/             unit and database-backed tests
tools/             corpus builder and check-log generator
docs/checks/       machine-readable evidence, one log per acceptance criterion
```
