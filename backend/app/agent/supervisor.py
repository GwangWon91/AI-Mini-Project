"""
Supervisor
──────────────────────────────────────────────────────────────
작업자(worker) 노드 중 다음에 무엇을 실행할지 결정합니다.
작업자의 중간 결과(근거 수집, 기업별 분석)도 여기서 평가합니다.

작업자 목록
  researcher          질문에 필요한 근거 자료 수집 (문서 + 웹)
  competitor_analyst  분석 대상 기업별 현황 분석
  writer              보고서 작성
"""
from __future__ import annotations

import re

from langgraph.types import Send

from app.agent.state import AgentState
from app.agent.tracing import traced
from app.config import settings
from app.events import Evaluation, Progress, Route, emit
from app.llm import budget_exceeded, spent_usd

WORKERS = ["researcher", "competitor_analyst", "writer"]

# 판단 기준
MAX_RESEARCH = 2            # 멈춤 조건 : 검색은 최대 2번 (근거 수집 재시도 상한 포함)
MAX_ANALYST = 2             # 멈춤 조건 : 기업별 분석은 최대 2번 (재시도 상한)
MIN_EVIDENCE = 3            # 근거 수집 통과 기준 : 근거 수
MIN_WEB_FOR_LATEST = 5      # 최신 정보형 질문에 필요한 웹 근거 수
LATEST_KEYWORDS = ("최근", "최신", "새로", "이후", "발표", "소식")
COMPARE_KEYWORDS = ("비교", "TRL", "경쟁", "현황")

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
TRL_LINE = re.compile(r"TRL\s*추정\s*[:：]\s*\**\s*(?:TRL\s*)?(판단\s*불가|[1-9])")
BASIS_LINE = re.compile(r"추정\s*근거\s*[:：]\s*(.+)")


# ──────────────────────────────────────────────────────────────
# 단계별 평가 기준 (코드로 판정)
# ──────────────────────────────────────────────────────────────
def evaluate_research(evidence: list[dict]) -> tuple[bool, str]:
    """근거 수집 평가 : 근거 수와 출처 유무를 확인합니다."""
    problems = []
    if len(evidence) < MIN_EVIDENCE:
        problems.append(f"근거 {len(evidence)}건 (기준 {MIN_EVIDENCE}건 이상)")
    no_source = sum(1 for e in evidence if not e.get("source"))
    if no_source:
        problems.append(f"출처 없는 근거 {no_source}건")
    if problems:
        return False, ", ".join(problems)
    return True, f"근거 {len(evidence)}건, 모두 출처 있음"


def merge_branch_evidence(evidence: list[dict], findings: list[dict]) -> tuple[list[dict], list[dict]]:
    """
    기업별 분석의 근거 번호 [n](갈래 안의 번호)을 전체 근거 목록의 번호로 바꿉니다.
    분석에서 인용한 근거만 전체 목록 뒤에 붙이고(이미 있는 출처는 기존 번호 사용), 갈래 범위 밖 번호는 [?]로 바꿉니다.
    """
    evidence = list(evidence)
    index = {e.get("source") or e["title"]: i for i, e in enumerate(evidence, start=1)}
    merged = []
    for f in findings:
        local = f.get("evidence")
        if local is None:   # 이미 전체 번호로 바뀐 결과
            merged.append(f)
            continue

        def to_global(m: re.Match) -> str:
            numbers = []
            for n in m.group(1).split(","):
                k = int(n)
                if not 1 <= k <= len(local):
                    return "[?]"
                e = local[k - 1]
                key = e.get("source") or e["title"]
                if key not in index:
                    evidence.append(e)
                    index[key] = len(evidence)
                numbers.append(str(index[key]))
            return "[" + ", ".join(numbers) + "]"

        analysis = CITATION.sub(to_global, f["analysis"])
        merged.append({k: v for k, v in f.items() if k != "evidence"} | {"analysis": analysis})
    return evidence, merged


def evaluate_findings(findings: list[dict], competitors: list[str], evidence_count: int) -> dict[str, str]:
    """기업별 분석 평가 : 미통과 기업과 이유를 돌려줍니다. (비어 있으면 통과)"""
    problems = {}
    by_name = {f["competitor"]: f for f in findings}
    for c in competitors:
        f = by_name.get(c)
        if f is None:
            problems[c] = "분석 결과 없음"
            continue
        text = f["analysis"]
        trl = TRL_LINE.search(text)
        cites = [int(n) for group in CITATION.findall(text) for n in group.split(",")]
        if text.startswith("분석 실패"):
            problems[c] = text
        elif trl is None:
            problems[c] = "TRL 누락"
        elif "[?]" in text or any(not 1 <= n <= evidence_count for n in cites):
            problems[c] = f"근거 번호가 근거 목록(1~{evidence_count}) 범위 밖"
        elif trl.group(1)[0].isdigit() and not cites:
            problems[c] = "TRL 근거 번호 [n] 없음"
        elif not trl.group(1)[0].isdigit():
            basis = BASIS_LINE.search(text)
            if basis is None or len(basis.group(1).strip()) < 5:
                problems[c] = "판단 불가 이유 없음"
    return problems


@traced("supervisor")
async def supervisor(state: AgentState) -> dict:
    """지금 상태(질문, 모은 근거, 검색 횟수, 분석 결과)를 보고 중간 결과를 평가한 뒤 다음 작업을 정합니다."""
    query = state["query"]
    evidence = state.get("evidence", [])
    competitors = state.get("competitors", [])
    research_count = state.get("research_count", 0)
    analyst_runs = state.get("analyst_runs", 0)
    update: dict = {}

    # 단계별 평가 1 : 근거 수집 후
    research_failed = False
    if research_count > state.get("research_evaluated", 0):
        passed, eval_reason = evaluate_research(evidence)
        emit(Evaluation(stage="researcher", passed=passed, reason=eval_reason, attempt=research_count))
        update |= {"research_evaluated": research_count, "research_feedback": "" if passed else eval_reason}
        research_failed = not passed

    # 단계별 평가 2 : 기업별 분석 후 (근거 번호를 전체 목록 번호로 바꾼 뒤 평가)
    analyst_failed: dict[str, str] = {}
    if analyst_runs > state.get("analyst_evaluated", 0):
        evidence, findings = merge_branch_evidence(evidence, state.get("competitor_findings", []))
        analyst_failed = evaluate_findings(findings, competitors, len(evidence))
        ok = len(competitors) - len(analyst_failed)
        if analyst_failed:
            eval_reason = f"기업 {ok}/{len(competitors)}곳 통과 : " + "; ".join(f"{c} {p}" for c, p in analyst_failed.items())
        else:
            eval_reason = f"기업 {ok}/{len(competitors)}곳 모두 TRL·근거 번호 확인"
        emit(Evaluation(stage="competitor_analyst", passed=not analyst_failed, reason=eval_reason, attempt=analyst_runs))
        update |= {
            "evidence": evidence,
            "competitor_findings": findings,
            "analyst_evaluated": analyst_runs,
            "analyst_feedback": analyst_failed,
        }

    web_count = sum(1 for e in evidence if e["kind"] == "web")
    asks_latest = any(k in query for k in LATEST_KEYWORDS)
    asks_compare = any(k in query for k in COMPARE_KEYWORDS) or any(c in query for c in competitors)

    # 재시도 상한 또는 비용 상한으로 재시도하지 않을 때 : 현재 결과로 다음 단계 진행
    if research_failed and (research_count >= MAX_RESEARCH or budget_exceeded()):
        limit = f"재시도 상한({MAX_RESEARCH}회)" if research_count >= MAX_RESEARCH else "비용 상한"
        emit(Progress(node="supervisor", message=f"[researcher] {limit} 도달 : 미통과 근거로 다음 단계 진행"))
    if analyst_failed and (analyst_runs >= MAX_ANALYST or budget_exceeded()):
        limit = f"재시도 상한({MAX_ANALYST}회)" if analyst_runs >= MAX_ANALYST else "비용 상한"
        emit(Progress(node="supervisor", message=f"[competitor_analyst] {limit} 도달 : 미통과 기업({', '.join(analyst_failed)})은 현재 결과로 보고서 작성"))

    if research_count == 0:
        next_worker, reason = "researcher", "아직 모은 근거가 없음"
    elif research_failed and research_count < MAX_RESEARCH and not budget_exceeded():
        next_worker, reason = "researcher", f"근거 수집 미통과로 재시도 ({research_count + 1}/{MAX_RESEARCH}회차)"
    elif analyst_failed and analyst_runs < MAX_ANALYST and not budget_exceeded():
        next_worker, reason = "competitor_analyst", f"기업별 분석 미통과 기업만 재시도 ({analyst_runs + 1}/{MAX_ANALYST}회차)"
        update |= {"analyst_targets": list(analyst_failed), "analyst_runs": analyst_runs + 1}
    elif budget_exceeded():
        next_worker, reason = "writer", f"비용 상한 도달 (${spent_usd():.5f} / ${settings.cost_limit_usd:.5f}) : 남은 작업 생략"
    elif research_count < MAX_RESEARCH and asks_latest and web_count < MIN_WEB_FOR_LATEST:
        next_worker, reason = "researcher", f"최신 정보 질문인데 웹 근거가 {web_count}건뿐이라 재검색"
    elif asks_compare and analyst_runs == 0:
        next_worker, reason = "competitor_analyst", "경쟁사 비교 질문이라 기업별 분석"
        update |= {"analyst_targets": competitors, "analyst_runs": 1}
    elif analyst_failed:
        next_worker, reason = "writer", "기업별 분석 재시도 상한 도달 : 현재 결과로 보고서 작성"
    else:
        next_worker, reason = "writer", "필요한 근거가 모여 보고서 작성"

    emit(Route(source="supervisor", target=next_worker, reason=reason))
    return {"next": next_worker, **update}


def route_from_supervisor(state: AgentState) -> str | list[Send]:
    """조건부 엣지: Supervisor가 정한 다음 노드 이름을 돌려줍니다."""
    if state["next"] == "competitor_analyst":
        # Fan-out : 기업마다 갈래를 나눠 동시에 실행 (재시도 시 미통과 기업만)
        targets = state.get("analyst_targets") or state.get("competitors", [])
        emit(Progress(node="competitor_analyst", message=f"분석 대상 {len(targets)}개 기업: {', '.join(targets)}"))
        return [Send("competitor_analyst", {**state, "competitor": c}) for c in targets]
    return state["next"]
