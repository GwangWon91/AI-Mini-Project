"""
작업자(worker) 노드와 평가 노드
──────────────────────────────────────────────────────────────
  researcher          근거 자료 수집
  competitor_analyst  분석 대상 기업별 현황 분석
  writer              보고서 작성 (답변 스트리밍)
  step_evaluator      최종 보고서 평가 (5개 항목, 판정·기록 후 종료)
"""
from __future__ import annotations

import asyncio
import time

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.evaluators import evaluate_report
from app.agent.prompts import (
    COMPETITOR_ANALYST_SYSTEM,
    WRITER_SYSTEM,
    format_evidence,
    format_findings,
)
from app.agent.state import AgentState
from app.agent.tracing import traced
from app.events import BranchEnd, BranchStart, Evaluation, Progress, Token, emit
from app.llm import BudgetExceeded, ainvoke_tracked, astream_tracked
from app.retrieval import index_exists, search_docs, search_web, web_search_enabled


# ──────────────────────────────────────────────────────────────
# researcher : 근거 자료 수집
# ──────────────────────────────────────────────────────────────
POOR_EVIDENCE_SAMPLE = [
    {"kind": "web", "source": "", "title": "업계 동향", "content": "해당 기술에 대한 관심이 커지고 있습니다."},
    {"kind": "web", "source": "", "title": "시장 전망", "content": "여러 기업이 개발을 진행하고 있습니다."},
]


@traced("researcher")
async def researcher(state: AgentState) -> dict:
    item_id, query = state["item_id"], state["query"]
    research_count = state.get("research_count", 0) + 1
    feedback = state.get("research_feedback", "")
    if feedback:
        emit(Progress(node="researcher", message=f"[재시도] 직전 평가 미통과 이유 반영 : {feedback}"))

    # 점검용 테스트 모드: 출처 없는 일반론 근거만 만듭니다.
    if state.get("test_mode"):
        emit(Progress(node="researcher", message="[테스트 모드] 부실한 근거를 생성합니다."))
        return {"evidence": POOR_EVIDENCE_SAMPLE, "research_count": research_count}

    if research_count > 1:
        # 재검색 : 웹에서 최신 자료를 더 찾아 기존 근거에 이어 붙임 (이미 있는 출처, 출처 없는 근거는 제외)
        evidence = [e for e in state.get("evidence", []) if e.get("source")]
        known = {e["source"] for e in evidence}
        web = await search_web(f"{state['item_name']} {query} 최신 뉴스", max_results=5)
        added = [w for w in web if w["source"] not in known]
        emit(Progress(node="researcher", message=f"재검색 웹 {len(web)}건 중 새 근거 {len(added)}건 추가"))
        return {"evidence": evidence + added, "research_count": research_count}

    if not index_exists(item_id):
        emit(Progress(node="researcher", message=f"'{item_id}' 문서 인덱스가 없습니다. scripts/ingest.py 를 먼저 실행하세요."))
    docs = await search_docs(item_id, query, k=4)
    emit(Progress(node="researcher", message=f"문서 검색 {len(docs)}건"))

    web = []
    if web_search_enabled():
        web = await search_web(f"{state['item_name']} {query}", max_results=3)
        emit(Progress(node="researcher", message=f"웹 검색 {len(web)}건"))
    else:
        emit(Progress(node="researcher", message="TAVILY_API_KEY 가 없어 웹 검색을 건너뜁니다."))

    return {"evidence": docs + web, "research_count": research_count}


# ──────────────────────────────────────────────────────────────
# competitor_analyst : 분석 대상 기업별 현황 분석
#  - 기업마다 근거를 추가로 찾고, LLM으로 현황과 TRL을 추정합니다.
#  - 기업 하나의 분석을 "갈래(branch)"라고 부르며, 갈래마다 시작/종료 이벤트를 남깁니다.
# ──────────────────────────────────────────────────────────────
POOR_ANALYSIS_SAMPLE = (
    "- 현황 요약: 기술 개발을 진행 중인 것으로 보이며 향후 성과가 기대됩니다.\n"
    "- 불확실한 점: 시장 상황은 변할 수 있습니다."
)


async def analyze_competitor(state: AgentState, competitor: str) -> dict:
    """
    기업 하나를 분석해 {"competitor": 기업명, "analysis": 분석 내용, "sources": [...], "evidence": [...]} 를 돌려줍니다.
    analysis 의 근거 번호 [n]은 이 갈래의 evidence 번호이며, Supervisor 가 전체 근거 번호로 바꿉니다.
    """
    feedback = state.get("analyst_feedback", {}).get(competitor, "")
    if feedback:
        emit(Progress(node="competitor_analyst", message=f"[{competitor}] [재시도] 직전 평가 미통과 이유 반영 : {feedback}"))

    # 점검용 테스트 모드: TRL과 근거 번호가 없는 일반론 분석을 만듭니다.
    if state.get("test_mode"):
        emit(Progress(node="competitor_analyst", message=f"[{competitor}] [테스트 모드] 부실한 분석을 생성합니다."))
        return {"competitor": competitor, "analysis": POOR_ANALYSIS_SAMPLE, "sources": [], "evidence": []}

    item_name = state["item_name"]
    search_query = f"{competitor} {item_name}"

    docs = await search_docs(state["item_id"], search_query, k=3)
    web = await search_web(search_query, max_results=2)
    evidence = docs + web

    request = f"분석 아이템: {item_name}\n분석 대상 기업: {competitor}\n\n근거 자료:\n{format_evidence(evidence)}"
    if feedback:
        request += f"\n\n직전 분석의 평가 결과 부족한 점: {feedback}\n이 부분을 보완해 형식에 맞게 다시 작성하세요."
    messages = [
        SystemMessage(content=COMPETITOR_ANALYST_SYSTEM),
        HumanMessage(content=request),
    ]
    analysis = await ainvoke_tracked(messages, node="competitor_analyst")
    return {
        "competitor": competitor,
        "analysis": analysis,
        "sources": [e["source"] for e in evidence],
        "evidence": evidence,
    }


BRANCH_TIMEOUT_SEC = 30   # 갈래 하나의 시간 제한


@traced("competitor_analyst")
async def competitor_analyst(state: AgentState) -> dict:
    """Send로 나뉜 갈래 하나에서 기업 한 곳을 분석합니다."""
    competitor = state["competitor"]
    emit(BranchStart(node="competitor_analyst", branch=competitor))
    started = time.perf_counter()

    try:
        finding = await asyncio.wait_for(analyze_competitor(state, competitor), timeout=BRANCH_TIMEOUT_SEC)
    except Exception as e:
        # 실패한 갈래는 기록만 하고 나머지 갈래는 계속 진행
        reason = f"시간 제한 {BRANCH_TIMEOUT_SEC}초 초과" if isinstance(e, asyncio.TimeoutError) else f"{type(e).__name__}: {e}"
        emit(Progress(node="competitor_analyst", message=f"[{competitor}] 분석 실패 ({reason})"))
        finding = {"competitor": competitor, "analysis": f"분석 실패 ({reason})", "sources": [], "evidence": []}

    elapsed = int((time.perf_counter() - started) * 1000)
    emit(BranchEnd(node="competitor_analyst", branch=competitor, duration_ms=elapsed))
    return {"competitor_findings": [finding]}


# ──────────────────────────────────────────────────────────────
# writer : 보고서 작성 (작성 중인 내용을 Frontend로 스트리밍)
# ──────────────────────────────────────────────────────────────
POOR_OUTPUT_SAMPLE = (
    "## 1. 요약\n해당 기술은 업계에서 많은 관심을 받고 있으며 향후 성장이 기대됩니다. "
    "여러 기업이 개발을 진행하고 있고 시장 상황에 따라 경쟁이 치열해질 것으로 보입니다.\n\n"
    "## 2. 기술 개요\n이 기술은 성능과 효율을 높이기 위한 차세대 기술입니다. "
    "다양한 분야에서 활용될 수 있으며 중요성이 계속 커지고 있습니다.\n\n"
    "## 3. 경쟁사별 현황\n주요 기업들은 각자의 전략에 따라 기술 개발에 힘쓰고 있습니다. "
    "각 기업의 기술 수준은 상당히 높은 편으로 판단됩니다.\n\n"
    "## 4. 시사점\n지속적인 투자와 연구 개발이 필요합니다.\n\n"
    "## 5. 한계와 불확실성\n시장 상황은 변할 수 있습니다.\n"
)


@traced("writer")
async def writer(state: AgentState) -> dict:
    # 점검용 테스트 모드: 근거 없이 일반론만 담긴 "부실한 결과"를 만듭니다.
    if state.get("test_mode"):
        emit(Progress(node="writer", message="[테스트 모드] 부실한 중간 결과를 생성합니다."))
        emit(Token(node="writer", text=POOR_OUTPUT_SAMPLE))
        return {"draft": POOR_OUTPUT_SAMPLE}

    messages = [
        SystemMessage(content=WRITER_SYSTEM),
        HumanMessage(content=(
            f"사용자 질문: {state['query']}\n"
            f"분석 아이템: {state['item_name']}\n"
            f"분석 대상 기업: {', '.join(state.get('competitors', []))}\n\n"
            f"근거 자료:\n{format_evidence(state.get('evidence', []))}\n\n"
            f"경쟁사 분석 결과:\n{format_findings(state.get('competitor_findings', []))}"
        )),
    ]
    try:
        draft = await astream_tracked(messages, node="writer")
    except BudgetExceeded:
        # 비용 상한 도달 : LLM 없이 지금까지 모은 결과로 마무리
        sources = "\n".join(f"- [{i}] {e['title']} | {e['source']}" for i, e in enumerate(state.get("evidence", []), start=1))
        draft = (
            "## 비용 상한 도달\nLLM 보고서 작성을 생략하고 지금까지 모은 결과를 정리합니다.\n\n"
            f"## 경쟁사 분석 결과\n{format_findings(state.get('competitor_findings', []))}\n\n"
            f"## 근거 자료 목록\n{sources}\n"
        )
        emit(Token(node="writer", text=draft))
    return {"draft": draft}


# ──────────────────────────────────────────────────────────────
# step_evaluator : 최종 보고서 평가
#  - 5개 항목을 판정해 항목마다 evaluation 이벤트(stage="final:항목명")를 남기고 종료합니다.
#  - 재작성하지 않습니다. (판정·기록이 목적이고, 재작성은 비용 상한을 넘김)
# ──────────────────────────────────────────────────────────────
@traced("step_evaluator")
async def step_evaluator(state: AgentState) -> dict:
    attempt = state.get("eval_attempts", 0) + 1
    results = await evaluate_report(state)
    for name, passed, reason in results:
        emit(Evaluation(stage=f"final:{name}", passed=passed, reason=reason, attempt=attempt))

    passed_count = sum(1 for _, passed, _ in results if passed)
    reason = f"최종 평가 {passed_count}/{len(results)}개 항목 통과"
    emit(Progress(node="step_evaluator", message=reason))
    return {
        "eval_passed": passed_count == len(results),
        "eval_reason": reason,
        "eval_attempts": attempt,
        "final_eval": [{"stage": name, "passed": passed, "reason": r} for name, passed, r in results],
    }
