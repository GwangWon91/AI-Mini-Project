"""
Supervisor
──────────────────────────────────────────────────────────────
작업자(worker) 노드 중 다음에 무엇을 실행할지 결정합니다.

작업자 목록
  researcher          질문에 필요한 근거 자료 수집 (문서 + 웹)
  competitor_analyst  분석 대상 기업별 현황 분석
  writer              보고서 작성
"""
from __future__ import annotations

from langgraph.types import Send

from app.agent.state import AgentState
from app.agent.tracing import traced
from app.config import settings
from app.events import Progress, Route, emit
from app.llm import budget_exceeded, spent_usd

WORKERS = ["researcher", "competitor_analyst", "writer"]

# 판단 기준
MAX_RESEARCH = 2            # 멈춤 조건 : 검색은 최대 2번
MIN_EVIDENCE = 3            # 근거가 이보다 적으면 재검색
MIN_WEB_FOR_LATEST = 5      # 최신 정보형 질문에 필요한 웹 근거 수
LATEST_KEYWORDS = ("최근", "최신", "새로", "이후", "발표", "소식")
COMPARE_KEYWORDS = ("비교", "TRL", "경쟁", "현황")


@traced("supervisor")
async def supervisor(state: AgentState) -> dict:
    """지금 상태(질문, 모은 근거, 검색 횟수, 분석 결과)를 보고 다음 작업을 정합니다."""
    query = state["query"]
    evidence = state.get("evidence", [])
    web_count = sum(1 for e in evidence if e["kind"] == "web")
    research_count = state.get("research_count", 0)

    asks_latest = any(k in query for k in LATEST_KEYWORDS)
    asks_compare = any(k in query for k in COMPARE_KEYWORDS) or any(c in query for c in state.get("competitors", []))

    if research_count == 0:
        next_worker, reason = "researcher", "아직 모은 근거가 없음"
    elif budget_exceeded():
        next_worker, reason = "writer", f"비용 상한 도달 (${spent_usd():.5f} / ${settings.cost_limit_usd:.5f}) : 남은 작업 생략"
    elif research_count < MAX_RESEARCH and len(evidence) < MIN_EVIDENCE:
        next_worker, reason = "researcher", f"근거가 {len(evidence)}건뿐이라 재검색"
    elif research_count < MAX_RESEARCH and asks_latest and web_count < MIN_WEB_FOR_LATEST:
        next_worker, reason = "researcher", f"최신 정보 질문인데 웹 근거가 {web_count}건뿐이라 재검색"
    elif asks_compare and not state.get("competitor_findings"):
        next_worker, reason = "competitor_analyst", "경쟁사 비교 질문이라 기업별 분석"
    else:
        next_worker, reason = "writer", "필요한 근거가 모여 보고서 작성"

    emit(Route(source="supervisor", target=next_worker, reason=reason))
    return {"next": next_worker}


def route_from_supervisor(state: AgentState) -> str | list[Send]:
    """조건부 엣지: Supervisor가 정한 다음 노드 이름을 돌려줍니다."""
    if state["next"] == "competitor_analyst":
        # Fan-out : 기업마다 갈래를 나눠 동시에 실행
        competitors = state.get("competitors", [])
        emit(Progress(node="competitor_analyst", message=f"분석 대상 {len(competitors)}개 기업: {', '.join(competitors)}"))
        return [Send("competitor_analyst", {**state, "competitor": c}) for c in competitors]
    return state["next"]
