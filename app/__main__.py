"""Command line entry point: python -m app --query ... --org ... --site ..."""
from __future__ import annotations

import argparse
import json

from .config import RetrievalConfig
from .db import engine_from_env
from .hybrid import HybridSearcher


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="app", description="hybrid search")
    parser.add_argument("--query", required=True)
    parser.add_argument("--org", required=True)
    parser.add_argument("--site", required=True)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    searcher = HybridSearcher(engine_from_env(), RetrievalConfig.from_env())
    result = searcher.search(
        args.query,
        {"org_id": args.org, "site_id": args.site},
        k=args.k,
    )
    payload = {
        "trace": result.trace,
        "candidates": [item.as_dict() for item in result.candidates],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
