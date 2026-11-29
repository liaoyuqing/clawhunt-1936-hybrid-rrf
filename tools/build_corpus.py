"""Build the fictional test corpus under data/corpus/.

Deterministic: a fixed seed drives every choice, so re-running produces
byte-identical JSON. No real person, company or document appears here; all
titles and sentences are invented for this test bed.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Iterable

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.tokenizer import tokens  # noqa: E402

SEED = 20261129
ORG = "org-demo-01"
SITE = "site-demo-01"

#: Query used by AC1 and AC2. Every fixture that must react to it is built
#: from this exact string so the three artefacts cannot drift apart.
Q_MAIN = "门岗凭条核验"
#: Query used by AC4; no other chunk contains these terms.
Q_MERGE = "归档凭证页码"

NORMAL_TOPICS = [
    "场地预订", "会员权益", "合同续签", "活动排期", "设备巡检",
    "停车管理", "保洁标准", "能耗抄表", "消防演练", "安保交接",
    "入驻手续", "退租验收", "发票开具", "服务台排班", "快递代收",
    "会议室调度", "餐饮供应", "绿化养护", "电梯维保", "引导标识",
]

ACTORS = ["前台", "运营专员", "值班经理", "工程主管", "客户成功经理", "安保班长"]
ACTIONS = [
    "在系统中登记并留存截图",
    "当班完成核对后交回纸质回执",
    "于当日下班前汇总为周报",
    "按季度抽样复核两次",
    "先与对接人确认再执行",
    "在工单系统内发起并跟踪到底",
    "于次日上午完成口头交接",
    "以书面形式报备值班负责人",
]
TAILS = [
    "遇异常先止损再上报，不得自行处置。",
    "记录保留两年，供内部审计抽查。",
    "涉及费用的一律以分为单位登记。",
    "相关模板统一存放于内部知识库。",
    "外协人员进入前须完成安全告知。",
    "同一事项连续两次异常即升级处理。",
    "本流程与月度考核指标直接挂钩。",
    "演练结果纳入下季度改进清单。",
]


def _normal_content(topic: str, actor: str, action: str, tail: str, index: int) -> str:
    return (
        "第" + str(index) + "条 " + topic + "作业由" + actor + action + "；"
        "每次执行后更新台账，编号与本条一致；" + tail
    )


def build() -> dict:
    rng = random.Random(SEED)
    documents: list[dict] = []
    versions: list[dict] = []
    chunks: list[dict] = []

    def add_document(doc_id: str, title: str, status: str, version_count: int) -> list[str]:
        documents.append(
            {"id": doc_id, "org_id": ORG, "site_id": SITE, "title": title, "status": status}
        )
        made = []
        for version_no in range(1, version_count + 1):
            version_id = doc_id + "-v" + str(version_no)
            versions.append(
                {
                    "id": version_id,
                    "org_id": ORG,
                    "site_id": SITE,
                    "document_id": doc_id,
                    "version_no": version_no,
                }
            )
            made.append(version_id)
        return made

    def add_chunk(
        chunk_id: str,
        document_id: str,
        version_id: str,
        chunk_index: int,
        content: str,
        page_start: int,
        page_end: int | None = None,
        is_active: bool = True,
        hint: dict | None = None,
    ) -> None:
        row = {
            "id": chunk_id,
            "org_id": ORG,
            "site_id": SITE,
            "document_id": document_id,
            "version_id": version_id,
            "chunk_index": chunk_index,
            "page_start": page_start,
            "page_end": page_start if page_end is None else page_end,
            "content": content,
            "is_active": is_active,
        }
        if hint:
            row["embedding_hint"] = hint
        chunks.append(row)

    # ---- bulk background documents: 14 documents x 2 versions x 8 chunks ----
    for doc_no in range(1, 15):
        title = "作业指导书 第" + str(doc_no).zfill(2) + " 册"
        version_ids = add_document("doc-bg-" + str(doc_no).zfill(2), title, "active", 2)
        for version_no, version_id in enumerate(version_ids, start=1):
            for slot in range(8):
                topic = NORMAL_TOPICS[(doc_no * 3 + slot * 7 + version_no) % len(NORMAL_TOPICS)]
                actor = ACTORS[(doc_no + slot + version_no) % len(ACTORS)]
                action = ACTIONS[(doc_no * 2 + slot + version_no) % len(ACTIONS)]
                tail = TAILS[(doc_no + slot * 3 + version_no) % len(TAILS)]
                content = _normal_content(topic, actor, action, tail, slot + 1)
                add_chunk(
                    "chunk-bg-" + str(doc_no).zfill(2) + "-v" + str(version_no) + "-" + str(slot).zfill(2),
                    "doc-bg-" + str(doc_no).zfill(2),
                    version_id,
                    slot,
                    content,
                    page_start=1 + slot // 2,
                )

    # ---- ledger volume: enough lexeme matches for the keyword path to fill ----
    # Two goals: the keyword path must reach its top-N (so the fusion is
    # exercised at full width), and the fused list must be longer than k (so the
    # truncation step is real). One document per batch keeps every run short, so
    # merging collapses each batch into a single candidate instead of eating the
    # whole list. None of these chunks contains all three query lexemes, which is
    # what keeps the keyword-only fixture at rank 1.
    for batch in range(1, 25):
        doc_id = "doc-ledger-" + str(batch).zfill(2)
        version_id = doc_id + "-v1"
        documents.append(
            {
                "id": doc_id,
                "org_id": ORG,
                "site_id": SITE,
                "title": "门岗存根台账 第" + str(batch).zfill(2) + "册",
                "status": "active",
            }
        )
        versions.append(
            {
                "id": version_id,
                "org_id": ORG,
                "site_id": SITE,
                "document_id": doc_id,
                "version_no": 1,
            }
        )
        for slot in range(3):
            content = (
                "存根第" + str(slot + 1) + "页 门岗凭条存根按日装订，存根编号与台账逐条对照，"
                "归档后保留两年备查。"
            )
            add_chunk(
                "chunk-ledger-" + str(batch).zfill(2) + "-" + str(slot),
                doc_id,
                version_id,
                slot,
                content,
                page_start=1 + slot // 2,
            )
    # ---- deliberate duplicate pairs: identical text in two documents ----
    # Equal text yields equal ts_rank_cd, which is what makes the RRF tiebreak
    # observable rather than hypothetical.
    add_document("doc-dup-a", "重复样例 甲", "active", 1)
    add_document("doc-dup-b", "重复样例 乙", "active", 1)
    for pair in range(4):
        shared = "第" + str(pair + 1) + "条 同一段落被两份文档同时收录，用于验证并列得分下的稳定排序。"
        add_chunk("chunk-dup-a" + str(pair), "doc-dup-a", "doc-dup-a-v1", pair, shared, page_start=1)
        add_chunk("chunk-dup-b" + str(pair), "doc-dup-b", "doc-dup-b-v1", pair, shared, page_start=1)

    # ---- AC1 fixtures ----
    # kw-only: hits every lexeme of Q_MAIN and is pushed to the far side of the
    # sphere, so the vector path will never return it.
    add_document("doc-kw-only", "关键词命中样例", "active", 1)
    add_chunk(
        "chunk-kw-only",
        "doc-kw-only",
        "doc-kw-only-v1",
        0,
        "门岗凭条核验须在值守台完成：来访者出示凭条，值守人核对编号与有效时段，两者一致方可放行。",
        page_start=1,
        hint={"mode": "far", "query": Q_MAIN},
    )
    # vec-only: shares no lexeme with Q_MAIN (guarded below) but sits closest to
    # the query vector, so only the vector path can find it.
    add_document("doc-vec-only", "语义近邻样例", "active", 1)
    add_chunk(
        "chunk-vec-only",
        "doc-vec-only",
        "doc-vec-only-v1",
        0,
        "入场人员的身份确认步骤包括出示有效证件、前台领取临时卡片、由接待人全程陪同。",
        page_start=1,
        hint={"mode": "near", "query": Q_MAIN, "eps": 0.012},
    )

    # ---- AC3 fixtures: one archived document, one inactive chunk ----
    # Both are placed at the very front of the vector path, so if the filter
    # were missing they would be the first thing a reader sees.
    add_document("doc-archived", "已下线样例", "archived", 1)
    for slot in range(3):
        content = "第" + str(slot + 1) + "条 门岗凭条核验的历史描述，本文档已整体下线，仅用于反向对照。"
        add_chunk(
            "chunk-archived-" + str(slot),
            "doc-archived",
            "doc-archived-v1",
            slot,
            content,
            page_start=slot + 1,
            hint={"mode": "near", "query": Q_MAIN, "eps": 0.004 + slot * 0.001},
        )
    add_document("doc-partial", "部分切片失效样例", "active", 1)
    for slot in range(4):
        content = "第" + str(slot + 1) + "条 门岗凭条核验的分段说明，其中一段因重写被置为失效。"
        add_chunk(
            "chunk-partial-" + str(slot),
            "doc-partial",
            "doc-partial-v1",
            slot,
            content,
            page_start=slot + 1,
            is_active=(slot != 1),
            hint={"mode": "near", "query": Q_MAIN, "eps": 0.002} if slot == 1 else None,
        )
    # ---- AC4 fixtures ----
    add_document("doc-merge", "相邻切片样例", "active", 1)
    merge_pages = {3: 2, 4: 2, 5: 3}
    for chunk_index, page in merge_pages.items():
        content = "第" + str(chunk_index) + "段 归档凭证页码的连续段落，用于验证相邻切片合并后的页码区间。"
        add_chunk(
            "chunk-merge-" + str(chunk_index),
            "doc-merge",
            "doc-merge-v1",
            chunk_index,
            content,
            page_start=page,
            hint={"mode": "near", "query": Q_MERGE},
        )
    add_document("doc-gap", "非相邻对照样例", "active", 1)
    for chunk_index, page in {3: 5, 5: 7}.items():
        content = "第" + str(chunk_index) + "段 归档凭证页码的断档段落，索引不连续时不得合并。"
        add_chunk(
            "chunk-gap-" + str(chunk_index),
            "doc-gap",
            "doc-gap-v1",
            chunk_index,
            content,
            page_start=page,
            hint={"mode": "near", "query": Q_MERGE},
        )

    # ---- guards: the vector-only fixture must share no lexeme with Q_MAIN ----
    vec_only = next(c for c in chunks if c["id"] == "chunk-vec-only")
    overlap = set(tokens(vec_only["content"])) & set(tokens(Q_MAIN))
    if overlap:
        raise SystemExit("vector-only fixture shares lexemes with Q_MAIN: " + repr(sorted(overlap)))

    if len(chunks) < 200:
        raise SystemExit("corpus too small: " + str(len(chunks)))

    return {
        "meta": {
            "org_id": ORG,
            "site_id": SITE,
            "seed": SEED,
            "query_main": Q_MAIN,
            "query_merge": Q_MERGE,
            "chunk_count": len(chunks),
            "document_count": len(documents),
            "version_count": len(versions),
        },
        "documents": documents,
        "versions": versions,
        "chunks": chunks,
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join("data", "corpus"))
    args = parser.parse_args(list(argv) if argv is not None else None)

    payload = build()
    os.makedirs(args.out, exist_ok=True)
    splits = {
        "documents.json": payload["documents"],
        "versions.json": payload["versions"],
        "chunks.json": payload["chunks"],
        "meta.json": payload["meta"],
    }
    for name, data in splits.items():
        path = os.path.join(args.out, name)
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        print("wrote", path, len(data) if isinstance(data, list) else "")
    print("chunks=", payload["meta"]["chunk_count"], "documents=", len(payload["documents"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())