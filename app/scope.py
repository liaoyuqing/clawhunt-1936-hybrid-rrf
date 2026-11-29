"""Visibility scope carried by the caller (user_ctx).

Both retrieval paths apply the identical predicate, so a chunk that the
caller may not see can never enter either candidate list - and therefore can
never earn an RRF vote.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence


class ScopeError(ValueError):
    """Raised when user_ctx is missing a mandatory scope key."""


@dataclass(frozen=True)
class UserContext:
    """Who is asking, and therefore which rows are visible."

    org_id and site_id are mandatory. document_ids, when set, is the explicit
    allow-list produced upstream by the ACL service (S3-KB-012 hands the same
    list to the keyword path), so the two paths stay consistent.
    """

    org_id: str
    site_id: str
    document_ids: tuple[str, ...] | None = None

    @classmethod
    def from_mapping(cls, ctx: Mapping[str, object]) -> "UserContext":
        if not isinstance(ctx, Mapping):
            raise ScopeError("user_ctx must be a mapping")
        org = str(ctx.get("org_id") or "").strip()
        site = str(ctx.get("site_id") or "").strip()
        if not org:
            raise ScopeError("user_ctx.org_id is required")
        if not site:
            raise ScopeError("user_ctx.site_id is required")
        raw = ctx.get("document_ids")
        allowed: tuple[str, ...] | None
        if raw is None:
            allowed = None
        else:
            if isinstance(raw, (str, bytes)):
                raise ScopeError("user_ctx.document_ids must be a sequence of ids")
            if not isinstance(raw, Iterable):
                raise ScopeError("user_ctx.document_ids must be a sequence of ids")
            allowed = tuple(sorted({str(item) for item in raw}))
        return cls(org_id=org, site_id=site, document_ids=allowed)

    @property
    def restricted(self) -> bool:
        return self.document_ids is not None

    def as_trace(self) -> dict:
        return {
            "org_id": self.org_id,
            "site_id": self.site_id,
            "document_id_count": None if self.document_ids is None else len(self.document_ids),
            "restricted": self.restricted,
        }


#: Predicate shared by the keyword and the vector SQL. Parameters:
#: org_id, site_id, doc_ids (NULL means unrestricted).
SCOPE_PREDICATE = """
  d.org_id = CAST(:org_id AS text)
  AND d.site_id = CAST(:site_id AS text)
  AND d.deleted_at IS NULL
  AND d.status = 'active'
  AND c.is_active = TRUE
  AND c.deleted_at IS NULL
  AND (CAST(:doc_ids AS text[]) IS NULL OR c.document_id = ANY(CAST(:doc_ids AS text[])))
"""

ACTIVE_FILTER_LABEL = "kb_document.status=active, kb_document.deleted_at IS NULL, kb_chunk.is_active, scope org/site/allow-list"


def scope_params(ctx: UserContext) -> dict:
    return {
        "org_id": ctx.org_id,
        "site_id": ctx.site_id,
        "doc_ids": None if ctx.document_ids is None else list(ctx.document_ids),
    }


def document_ids_of(rows: Sequence[Mapping]) -> list[str]:
    """Small helper used by the check scripts."""
    return [str(row["document_id"]) for row in rows]
