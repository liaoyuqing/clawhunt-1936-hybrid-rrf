"""HTTP surface. Thin by design: retrieval lives in hybrid.py and the handler
only converts dicts to dataclasses and back."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException
from pydantic import BaseModel, Field

from .hybrid import HybridSearcher
from .scope import ScopeError


class SearchRequest(BaseModel):
    query: str = Field(..., description="free text, Chinese or latin")
    org_id: str = Field(..., description="tenant scope")
    site_id: str = Field(..., description="site scope")
    document_ids: list[str] | None = Field(
        default=None,
        description="optional ACL allow-list; omitted means every visible document",
    )
    k: int | None = Field(default=None, ge=1, le=200)


def build_router(searcher: HybridSearcher) -> APIRouter:
    router = APIRouter(prefix="/kb", tags=["knowledge-base"])

    @router.post("/hybrid-search")
    def hybrid_search(payload: SearchRequest) -> dict[str, Any]:
        user_ctx: dict[str, Any] = {"org_id": payload.org_id, "site_id": payload.site_id}
        if payload.document_ids is not None:
            user_ctx["document_ids"] = payload.document_ids
        try:
            result = searcher.search(payload.query, user_ctx, k=payload.k)
        except (ScopeError, ValueError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return {
            "candidates": [item.as_dict() for item in result.candidates],
            "trace": result.trace,
        }

    @router.get("/retrieval-config")
    def retrieval_config() -> dict[str, Any]:
        return searcher.config.as_trace()

    return router


def create_app(searcher: HybridSearcher) -> FastAPI:
    app = FastAPI(title="kb hybrid search", version="1.0.0")
    app.include_router(build_router(searcher))
    return app


def app_from_env() -> FastAPI:  # pragma: no cover - wiring only
    from .config import RetrievalConfig
    from .db import engine_from_env

    return create_app(HybridSearcher(engine_from_env(), RetrievalConfig.from_env()))
