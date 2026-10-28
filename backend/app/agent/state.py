"""
그래프 상태(State)
──────────────────────────────────────────────────────────────
모든 노드가 함께 읽고 쓰는 공유 데이터입니다.
노드는 상태 전체를 돌려주지 않고, "바꾸고 싶은 항목만" 담은 dict를 돌려줍니다.
LangGraph가 그 dict를 기존 상태에 반영합니다.
"""
from __future__ import annotations

from typing import Annotated, TypedDict


def merge_findings(old: list[dict] | None, new: list[dict] | None) -> list[dict]:
    """Fan-in : 갈래 결과를 기업 이름 기준으로 합칩니다. 같은 기업이 다시 오면(재시도) 새 결과로 바꿉니다."""
    merged = {f["competitor"]: f for f in (old or [])}
    for f in new or []:
        merged[f["competitor"]] = f
    return list(merged.values())


class AgentState(TypedDict, total=False):
    # ── 입력 ─────────────────────────────
    run_id: str
    item_id: str
    item_name: str
    competitors: list[str]      # 분석 대상 기업 (items.yaml)
    query: str                  # 사용자 질문
    test_mode: bool             # 점검용 테스트 모드 (True면 writer가 부실한 결과를 만듦)
    competitor: str             # Fan-out 갈래 하나가 맡은 기업 (Send로 전달)

    # ── Supervisor ──────────────────────
    next: str                   # 다음에 실행할 노드 이름
    research_count: int         # researcher 실행(검색) 횟수

    # ── 작업 결과 ────────────────────────
    evidence: list[dict]                # researcher 가 모은 근거 자료
    competitor_findings: Annotated[list[dict], merge_findings]   # 경쟁사별 분석 결과 (Fan-in : 기업별로 합침, 재시도 결과는 교체)
    draft: str                          # writer 가 작성한 보고서 초안

    # ── 단계별 평가 (Supervisor) ──────────
    research_evaluated: int             # 평가를 마친 근거 수집 횟수
    research_feedback: str              # 근거 수집 미통과 이유 (다음 시도의 입력)
    analyst_runs: int                   # 기업별 분석 실행 횟수
    analyst_evaluated: int              # 평가를 마친 기업별 분석 횟수
    analyst_targets: list[str]          # 이번에 분석할 기업 (재시도 시 미통과 기업만)
    analyst_feedback: dict[str, str]    # 기업별 미통과 이유 (다음 시도의 입력)

    # ── 평가 ─────────────────────────────
    eval_passed: bool
    eval_reason: str
    eval_attempts: int
    final_eval: list[dict]              # 최종 보고서 항목별 판정 (안정성 확인용)
