"""Load a corpus JSON directory into PostgreSQL.

Embeddings come from the hint block when a chunk carries one (the fixtures
that must sit at a known cosine distance from the query); otherwise the chunk
text is embedded with the same HashingEmbedder the query path uses.
"""
from __future__ import annotations

import json
import os
from typing import Mapping

from sqlalchemy import text
from sqlalchemy.engine import Engine

from .embedding import HashingEmbedder, unit_from_query
from .models import kb_chunk, kb_document, kb_document_version, metadata
from .tokenizer import tokenized_text

CORPUS_FILES = ("documents.json", "versions.json", "chunks.json", "meta.json")


def load_corpus(corpus_dir: str) -> dict:
    payload = {}
    for name in CORPUS_FILES:
        with open(os.path.join(corpus_dir, name), encoding="utf-8") as handle:
            payload[name[:-len(".json")]] = json.load(handle)
    return payload


def create_schema(engine: Engine) -> None:
    """Drop and recreate the tables through the Alembic migration.

    Tests and the check-log tool both go through this, so the schema under test
    is the same one a deployment gets from `alembic upgrade head` - a table that
    exists only in metadata.create_all would be a silent divergence.
    """
    metadata.drop_all(engine)
    with engine.begin() as conn:
        # The version marker survives drop_all; without this the upgrade would
        # think the database is already at head and create nothing.
        conn.execute(text("DROP TABLE IF EXISTS alembic_version"))
    upgrade_to_head(engine.url.render_as_string(hide_password=False))


def upgrade_to_head(url: str) -> None:
    from alembic import command
    from alembic.config import Config

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config = Config(os.path.join(here, "alembic.ini"))
    config.set_main_option("script_location", os.path.join(here, "migrations"))
    previous = os.environ.get("KB_DSN")
    os.environ["KB_DSN"] = url
    try:
        command.upgrade(config, "head")
    finally:
        if previous is None:
            os.environ.pop("KB_DSN", None)
        else:
            os.environ["KB_DSN"] = previous


def truncate_corpus(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE kb_chunk, kb_document_version, kb_document CASCADE"))


def seed(engine: Engine, corpus: Mapping[str, object], reset: bool = True) -> dict:
    if reset:
        truncate_corpus(engine)
    embedder = HashingEmbedder(1024)
    meta = corpus["meta"]
    query_vecs = {
        "main": embedder.embed(meta["query_main"]),
        "merge": embedder.embed(meta["query_merge"]),
    }

    documents = []
    for row in corpus["documents"]:
        documents.append(dict(row))
    versions = [dict(row) for row in corpus["versions"]]

    chunks = []
    for row in corpus["chunks"]:
        item = dict(row)
        hint = item.pop("embedding_hint", None)
        if hint:
            key = "main" if hint["query"] == meta["query_main"] else "merge"
            base = query_vecs[key]
            vector = unit_from_query(
                base, hint["mode"], salt=str(item["id"]), eps=hint.get("eps")
            )
        else:
            vector = embedder.embed(item["content"])
        item["content_tokens"] = tokenized_text(item["content"])
        # pgvector's SQLAlchemy type takes a Python sequence and renders the
        # literal itself; to_vector_literal is only for raw SQL parameters.
        item["embedding"] = vector
        item["tsv"] = None
        chunks.append(item)

    with engine.begin() as conn:
        if documents:
            conn.execute(kb_document.insert(), documents)
        if versions:
            conn.execute(kb_document_version.insert(), versions)
        for offset in range(0, len(chunks), 100):
            batch = chunks[offset:offset + 100]
            for row in batch:
                row.pop("tsv", None)
            conn.execute(kb_chunk.insert(), batch)

    with engine.connect() as conn:
        total = conn.execute(text("SELECT count(*) FROM kb_chunk")).scalar_one()
    return {"chunks": int(total), "documents": len(documents), "versions": len(versions)}
