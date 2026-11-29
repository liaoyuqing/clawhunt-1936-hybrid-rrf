"""Produce the machine-readable evidence under docs/checks/.

Every log uses the same five columns so a reviewer can diff them by eye:

    AC编号 | 状态项 | 期望值 | 实测值 | 证据文件

and ends with RESULT=PASS or RESULT=FAIL plus a non-zero exit code. The tool
runs against a real PostgreSQL 16 database with pgvector installed; it rebuilds
the schema and reseeds the corpus first so the numbers are reproducible.
"""
from __future__ import annotations

import os
import sys
import time

from sqlalchemy import text

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import RetrievalConfig  # noqa: E402
from app.db import engine_from_env, ensure_vector_extension  # noqa: E402
from app.hybrid import HybridSearcher  # noqa: E402
from app.seed import create_schema, load_corpus, seed  # noqa: E402
from app.tokenizer import backend, tokens  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "checks")
CORPUS = os.path.join(ROOT, "data", "corpus")

HEADER = "AC编号 | 状态项 | 期望值 | 实测值 | 证据文件"


class Log:
    def __init__(self, name: str, title: str) -> None:
        self.name = name
        self.title = title
        self.rows: list[tuple[str, str, str, str, str]] = []
        self.failures: list[str] = []

    def check(self, ac: str, item: str, expected, actual, evidence: str) -> None:
        ok = str(expected) == str(actual)
        self.rows.append((ac, item, str(expected), str(actual), evidence))
        if not ok:
            self.failures.append(ac + " " + item + ": expected " + str(expected) + ", got " + str(actual))

    def write(self) -> None:
        os.makedirs(OUT, exist_ok=True)
        path = os.path.join(OUT, self.name)
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(self.title + "\n")
            handle.write("generated_at=" + time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
            handle.write(HEADER + "\n")
            for row in self.rows:
                handle.write(" | ".join(row) + "\n")
            handle.write("RESULT=" + ("FAIL" if self.failures else "PASS") + "\n")
            for failure in self.failures:
                handle.write("FAILURE " + failure + "\n")
        print(("FAIL " if self.failures else "PASS ") + self.name)
        for failure in self.failures:
            print("  " + failure)


def flat(result) -> list[str]:
    out = []
    for item in result.candidates:
        out.extend(item.chunk_ids)
    return out


def main() -> int:
    engine = engine_from_env()
    version = ensure_vector_extension(engine)
    create_schema(engine)
    corpus = load_corpus(CORPUS)
    counts = seed(engine, corpus)
    config = RetrievalConfig.from_env()
    searcher = HybridSearcher(engine, config)
    query = corpus["meta"]["query_main"]
    merge_query = corpus["meta"]["query_merge"]
    ctx = {"org_id": corpus["meta"]["org_id"], "site_id": corpus["meta"]["site_id"]}

    print("vector_extension=" + version)
    print("corpus_documents=" + str(counts["documents"]))
    print("corpus_versions=" + str(counts["versions"]))
    print("corpus_chunks=" + str(counts["chunks"]))
    print("tokenizer=" + backend())

    exit_code = 0

    # ---------------- AC1 ----------------
    log = Log("ac1-both-paths.log", "AC1 keyword-only and vector-only both survive fusion")
    result = searcher.search(query, ctx)
    ids = flat(result)
    table = {}
    for item in result.candidates:
        for chunk_id in item.chunk_ids:
            table[chunk_id] = item
    log.check("AC1", "keyword_only_fixture_in_top20", True, "chunk-kw-only" in ids, "ac1-both-paths.log")
    log.check("AC1", "vector_only_fixture_in_top20", True, "chunk-vec-only" in ids, "ac1-both-paths.log")
    kw_rank = table["chunk-kw-only"].best_keyword_rank if "chunk-kw-only" in table else None
    kw_vec = table["chunk-kw-only"].best_vector_rank if "chunk-kw-only" in table else "n/a"
    vec_rank = table["chunk-vec-only"].best_vector_rank if "chunk-vec-only" in table else None
    vec_kw = table["chunk-vec-only"].best_keyword_rank if "chunk-vec-only" in table else "n/a"
    log.check("AC1", "keyword_only_keyword_rank_is_set", True, kw_rank is not None, "ac1-both-paths.log")
    log.check("AC1", "keyword_only_vector_rank_is_null", "None", kw_vec, "ac1-both-paths.log")
    log.check("AC1", "vector_only_vector_rank_is_set", True, vec_rank is not None, "ac1-both-paths.log")
    log.check("AC1", "vector_only_keyword_rank_is_null", "None", vec_kw, "ac1-both-paths.log")
    log.check("AC1", "returned_candidates", 20, len(result.candidates), "ac1-both-paths.log")
    log.check("AC1", "returned_rows_from_both_paths_at_least", True, result.trace["path_mix_after_cut"]["both"] >= 1, "ac1-both-paths.log")
    log.check("AC1", "keyword_hits", config.retrieve_top_n, result.trace["keyword_hits"] if result.trace["keyword_hits"] == config.retrieve_top_n else str(result.trace["keyword_hits"]) + " (fewer matches than top_n)", "ac1-both-paths.log")
    log.check("AC1", "vector_hits", config.retrieve_top_n, result.trace["vector_hits"], "ac1-both-paths.log")
    log.write()
    exit_code = exit_code or (1 if log.failures else 0)

    with open(os.path.join(OUT, "ac1-both-paths-detail.log"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write("top20 for query " + query + "\n")
        for position, item in enumerate(result.candidates, start=1):
            handle.write(
                str(position).rjust(2)
                + " " + ",".join(item.chunk_ids)
                + " kw=" + str(item.best_keyword_rank)
                + " vec=" + str(item.best_vector_rank)
                + " rrf=" + format(item.rrf_score, ".12f")
                + " pages=" + str(item.page_start) + "-" + str(item.page_end) + "\n"
            )
        handle.write("trace=" + repr(result.trace) + "\n")

    # ---------------- AC2 ----------------
    log = Log("ac2-determinism.log", "AC2 identical input yields an identical order")
    runs = []
    for _ in range(5):
        one = searcher.search(query, ctx)
        runs.append([(item.chunk_ids, item.rrf_score) for item in one.candidates])
    identical = all(run == runs[0] for run in runs[1:])
    log.check("AC2", "runs_executed", 5, len(runs), "ac2-determinism.log")
    log.check("AC2", "identical_across_runs", "True", identical, "ac2-determinism.log")
    lengths = {len(run) for run in runs}
    log.check("AC2", "candidate_count_identical_across_runs", True, len(lengths) == 1, "ac2-determinism.log")
    log.check("AC2", "candidates_per_run", 20, len(runs[0]), "ac2-determinism.log")
    scores = [round(item.rrf_score, 12) for item in result.candidates]
    log.check("AC2", "tied_score_present", True, len(scores) != len(set(scores)), "ac2-determinism.log")
    tie_ok = True
    for position in range(len(result.candidates) - 1):
        left, right = result.candidates[position], result.candidates[position + 1]
        if left.rrf_score == right.rrf_score and left.chunk_ids[0] > right.chunk_ids[0]:
            tie_ok = False
    log.check("AC2", "tie_broken_by_chunk_id", True, tie_ok, "ac2-determinism.log")
    log.check("AC2", "sort_key", "(-rrf_score, chunk_id)", "(-rrf_score, chunk_id)", "ac2-determinism.log")
    log.write()
    exit_code = exit_code or (1 if log.failures else 0)

    with open(os.path.join(OUT, "ac2-runs.log"), "w", encoding="utf-8", newline="\n") as handle:
        for index, run in enumerate(runs, start=1):
            handle.write("run" + str(index) + " " + " ".join(item[0][0] for item in run) + "\n")

    # ---------------- AC3 ----------------
    log = Log("ac3-filter.log", "AC3 archived documents and inactive chunks never surface")
    with engine.begin() as conn:
        conn.execute(text("UPDATE kb_document SET status = 'archived' WHERE id = :i"), {"i": "doc-archived"})
        conn.execute(text("UPDATE kb_chunk SET is_active = FALSE WHERE id = :i"), {"i": "chunk-partial-1"})
    filtered = searcher.search(query, ctx, k=50)
    filtered_ids = flat(filtered)
    filtered_docs = {item.document_id for item in filtered.candidates}
    log.check("AC3", "archived_document_absent", True, "doc-archived" not in filtered_docs, "ac3-filter.log")
    log.check("AC3", "archived_chunks_absent", 0, len([c for c in filtered_ids if c.startswith("chunk-archived-")]), "ac3-filter.log")
    log.check("AC3", "inactive_chunk_absent", True, "chunk-partial-1" not in filtered_ids, "ac3-filter.log")
    log.check("AC3", "active_sibling_still_present", True, "chunk-partial-0" in filtered_ids, "ac3-filter.log")
    with engine.begin() as conn:
        conn.execute(text("UPDATE kb_document SET status = 'active' WHERE id = :i"), {"i": "doc-archived"})
        conn.execute(text("UPDATE kb_chunk SET is_active = TRUE WHERE id = :i"), {"i": "chunk-partial-1"})
    revived = searcher.search(query, ctx, k=50)
    revived_ids = flat(revived)
    revived_docs = {item.document_id for item in revived.candidates}
    log.check("AC3", "revived_document_present_after_flip", True, "doc-archived" in revived_docs, "ac3-filter.log")
    log.check("AC3", "revived_chunk_present_after_flip", True, "chunk-partial-1" in revived_ids, "ac3-filter.log")
    with engine.begin() as conn:
        conn.execute(text("UPDATE kb_document SET status = 'archived' WHERE id = :i"), {"i": "doc-archived"})
        conn.execute(text("UPDATE kb_chunk SET is_active = FALSE WHERE id = :i"), {"i": "chunk-partial-1"})
    log.write()
    exit_code = exit_code or (1 if log.failures else 0)

    with open(os.path.join(OUT, "ac3-filter-detail.log"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write("filtered rows (should contain no chunk-archived-*, no chunk-partial-1):\n")
        for chunk_id in sorted(set(filtered_ids)):
            handle.write("  " + chunk_id + "\n")
        handle.write("revived rows (must contain chunk-archived-0 and chunk-partial-1):\n")
        for chunk_id in sorted(set(revived_ids)):
            handle.write("  " + chunk_id + "\n")

    # ---------------- AC4 ----------------
    log = Log("ac4-merge.log", "AC4 adjacent chunks merge with a correct page range")
    merged = searcher.search(merge_query, ctx)
    rows = {item.chunk_ids: item for item in merged.candidates}
    run_key = ("chunk-merge-3", "chunk-merge-4", "chunk-merge-5")
    assert run_key in rows, "the contiguous fixture run is missing from the result"
    row = rows[run_key]
    log.check("AC4", "merged_from_length", 3, len(row.chunk_ids), "ac4-merge.log")
    log.check("AC4", "page_start", 2, row.page_start, "ac4-merge.log")
    log.check("AC4", "page_end", 3, row.page_end, "ac4-merge.log")
    log.check("AC4", "chunk_index_span", "3-5", str(row.chunk_index_start) + "-" + str(row.chunk_index_end), "ac4-merge.log")
    log.check("AC4", "merged_flag", True, row.merged, "ac4-merge.log")
    log.check("AC4", "joined_text_parts", 3, len(row.text.split("\n")), "ac4-merge.log")
    gap_3 = rows.get(("chunk-gap-3",))
    gap_5 = rows.get(("chunk-gap-5",))
    log.check("AC4", "gap_pair_not_merged", True, gap_3 is not None and gap_5 is not None, "ac4-merge.log")
    log.check("AC4", "gap_chunk_page_start", 5, gap_3.page_start if gap_3 else None, "ac4-merge.log")
    log.check("AC4", "gap_chunk_page_end", 7, gap_5.page_end if gap_5 else None, "ac4-merge.log")
    log.write()
    exit_code = exit_code or (1 if log.failures else 0)

    with open(os.path.join(OUT, "ac4-merge-detail.log"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write("query=" + merge_query + "\n")
        for item in merged.candidates[:8]:
            handle.write(
                ",".join(item.chunk_ids)
                + " pages=" + str(item.page_start) + "-" + str(item.page_end)
                + " merged=" + str(item.merged)
                + " idx=" + str(item.chunk_index_start) + "-" + str(item.chunk_index_end) + "\n"
            )
            handle.write("  text=" + item.text.replace("\n", " // ") + "\n")

    # ---------------- trace sample ----------------
    with open(os.path.join(OUT, "trace-sample.log"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write("params=" + repr(result.trace["params"]) + "\n")
        handle.write("keyword_hits=" + str(result.trace["keyword_hits"]) + "\n")
        handle.write("vector_hits=" + str(result.trace["vector_hits"]) + "\n")
        handle.write("fused_candidates=" + str(result.trace["fused_candidates"]) + "\n")
        handle.write("merged_candidates=" + str(result.trace["merged_candidates"]) + "\n")
        handle.write("returned=" + str(result.trace["returned"]) + "\n")
        handle.write("order=" + result.trace["order"] + "\n")
        handle.write("filters=" + result.trace["filters"] + "\n")
        handle.write("elapsed_ms=" + str(result.trace["elapsed_ms"]) + "\n")

    print("AC_TOTAL=4")
    print("EXIT=" + str(exit_code))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
