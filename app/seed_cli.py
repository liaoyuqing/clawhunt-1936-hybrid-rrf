"""Load data/corpus into the configured database: python -m app.seed_cli."""
from __future__ import annotations

import argparse
import json
import os

from .db import engine_from_env, ensure_vector_extension
from .seed import create_schema, load_corpus, seed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="app.seed_cli", description="load the test corpus")
    parser.add_argument("--corpus", default=None)
    parser.add_argument(
        "--keep-schema",
        action="store_true",
        help="reuse the existing tables instead of migrating from scratch",
    )
    args = parser.parse_args(argv)

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    corpus_dir = args.corpus or os.path.join(here, "data", "corpus")

    engine = engine_from_env()
    ensure_vector_extension(engine)
    if not args.keep_schema:
        create_schema(engine)
    counts = seed(engine, load_corpus(corpus_dir))
    print(json.dumps(counts, ensure_ascii=False, sort_keys=True))
    engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
