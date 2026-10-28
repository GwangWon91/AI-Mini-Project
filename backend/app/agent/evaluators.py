"""
최종 보고서 평가
──────────────────────────────────────────────────────────────
  Answer Relevance        LLM Judge
  Faithfulness            LLM Judge (문장별 뒷받침 여부) + 코드 (비율 계산)
  Citation Accuracy       코드 (번호 존재 · 범위) + LLM Judge (번호의 근거가 문장을 뒷받침하는지)
  Completeness            코드 (기업별 TRL)
  Uncertainty Disclosure  코드 (섹션 유무 · 근거 없는 TRL 단정) + LLM Judge (내용)

LLM Judge 는 1회만 호출해 LLM이 필요한 부분을 한 번에 판정합니다. (비용 상한 대비)
판정할 문장은 코드가 뽑고, LLM은 문장마다 예/아니오만 판정합니다. (판정 안정성)
"""
from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.prompts import JUDGE_SYSTEM
from app.llm import BudgetExceeded, ainvoke_tracked

FAITHFULNESS_MIN = 0.8          # 근거로 뒷받침되는 문장 비율 기준
CITATION_SUPPORT_MIN = 0.8      # 근거 번호의 자료가 문장을 뒷받침하는 비율 기준
MAX_CLAIMS = 25                 # Judge에 보낼 문장 수 상한
JUDGE_EVIDENCE_CHARS = 500      # Judge에 보낼 근거 본문 길이 (비용 절감)

SECTION = re.compile(r"^##\s*(\d)\..*$", re.M)
COMPANY = re.compile(r"^###\s*(.+)$", re.M)
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
TRL = re.compile(r"TRL\s*(?:추정)?\**\s*[:：]?\s*\**\s*(판단\s*불가|[1-9])(?!\d)")


def split_sections(report: str) -> dict[str, str]:
    """'## 1.' ~ '## 5.' 섹션 번호별 본문"""
    marks = list(SECTION.finditer(report))
    return {m.group(1): report[m.end():(marks[i + 1].start() if i + 1 < len(marks) else len(report))]
            for i, m in enumerate(marks)}


def company_blocks(section3: str, competitors: list[str]) -> dict[str, str]:
    """3장에서 '### 기업명' 블록을 찾아 기업별 본문을 돌려줍니다. (없으면 빈 문자열)"""
    marks = list(COMPANY.finditer(section3))
    blocks = {}
    for c in competitors:
        for i, m in enumerate(marks):
            if c.lower() in m.group(1).lower():
                blocks[c] = section3[m.end():(marks[i + 1].start() if i + 1 < len(marks) else len(section3))]
                break
        else:
            blocks[c] = ""
    return blocks


def cited_numbers(text: str) -> list[int]:
    return [int(n) for group in CITATION.findall(text) for n in group.split(",")]


def extract_claims(sections: dict[str, str], competitors: list[str]) -> list[dict]:
    """1~4장에서 판정할 문장을 정해진 규칙으로 뽑습니다. (같은 보고서면 항상 같은 문장)"""
    claims = []
    for no in ("1", "2", "3", "4"):
        company = ""
        for line in sections.get(no, "").splitlines():
            header = COMPANY.match(line)
            if header:
                company = header.group(1).strip()
                continue
            text = re.sub(r"^\s*[-*]\s*|\*\*", "", line).strip()
            for sentence in re.split(r"(?<=[.!?])\s+", text):
                if len(sentence) < 15 and "TRL" not in sentence:
                    continue
                claims.append({
                    "id": len(claims) + 1,
                    "text": f"[{company}] {sentence}" if company else sentence,
                    "cited": cited_numbers(sentence),
                })
    return claims[:MAX_CLAIMS]


async def judge(query: str, report: str, evidence: list[dict], claims: list[dict]) -> tuple[dict | None, str]:
    """LLM Judge 1회 호출. (판정 결과, 실패 이유) 를 돌려줍니다."""
    # 출처 없는 자료는 근거로 인정하지 않음 (단계별 평가 researcher 기준과 같음)
    evidence_text = "\n".join(
        f"[{i}] {e['title']} | {e['content'][:JUDGE_EVIDENCE_CHARS]}" if e.get("source")
        else f"[{i}] (출처 없는 자료 : 근거로 인정하지 않음)"
        for i, e in enumerate(evidence, start=1)
    ) or "(근거 자료 없음)"
    claim_text = "\n".join(f"{c['id']}. {c['text']}" for c in claims) or "(문장 없음)"
    messages = [
        SystemMessage(content=JUDGE_SYSTEM),
        HumanMessage(content=(
            f"사용자 질문: {query}\n\n근거 자료:\n{evidence_text}\n\n"
            f"보고서:\n{report}\n\n문장 목록:\n{claim_text}"
        )),
    ]
    try:
        raw = await ainvoke_tracked(messages, node="step_evaluator", json_mode=True)
    except BudgetExceeded:
        return None, "비용 상한 도달로 LLM Judge 생략"
    try:
        return json.loads(raw), ""
    except json.JSONDecodeError:
        return None, "LLM Judge 응답 해석 실패"


async def evaluate_report(state: dict) -> list[tuple[str, bool, str]]:
    """최종 보고서를 5개 항목으로 평가해 [(항목명, 통과 여부, 이유)] 를 돌려줍니다."""
    report = state.get("draft", "")
    evidence = state.get("evidence", [])
    competitors = state.get("competitors", [])
    sections = split_sections(report)
    blocks = company_blocks(sections.get("3", ""), competitors)
    claims = extract_claims(sections, competitors)

    result, judge_error = await judge(state["query"], report, evidence, claims)
    skipped = f"LLM 판정 생략 ({judge_error})"
    verdicts = {c.get("id"): c for c in (result or {}).get("claims", [])}
    results = []

    # Answer Relevance
    if result is None:
        results.append(("Answer Relevance", False, skipped))
    else:
        ar = result.get("answer_relevance", {})
        results.append(("Answer Relevance", bool(ar.get("passed")), ar.get("reason", "")))

    # Faithfulness : 근거로 뒷받침되는 문장 수 / 전체 문장 수
    if result is None:
        results.append(("Faithfulness", False, skipped))
    elif not claims:
        results.append(("Faithfulness", False, "판정할 문장 없음"))
    else:
        supported = sum(1 for c in claims if verdicts.get(c["id"], {}).get("supported"))
        ratio = supported / len(claims)
        results.append(("Faithfulness", ratio >= FAITHFULNESS_MIN,
                        f"뒷받침 {supported}/{len(claims)} = {ratio:.2f} (기준 {FAITHFULNESS_MIN} 이상)"))

    # Citation Accuracy : 코드 (번호 존재 · 범위) + LLM (뒷받침 여부)
    problems = []
    out_of_range = sorted({n for n in cited_numbers(report) if not 1 <= n <= len(evidence)})
    if out_of_range:
        problems.append(f"범위 밖 번호 {out_of_range} (근거 {len(evidence)}건)")
    missing = [f"{no}장" for no in ("2", "4") if not cited_numbers(sections.get(no, ""))]
    missing += [c for c, block in blocks.items() if not cited_numbers(block)]
    if missing:
        problems.append(f"근거 번호 누락 : {', '.join(missing)}")
    cited_claims = [c for c in claims if c["cited"]]
    if result is None:
        problems.append(skipped)
    elif cited_claims:
        ok = sum(1 for c in cited_claims if verdicts.get(c["id"], {}).get("cited_supports"))
        ratio = ok / len(cited_claims)
        if ratio < CITATION_SUPPORT_MIN:
            problems.append(f"번호의 근거가 뒷받침 {ok}/{len(cited_claims)} = {ratio:.2f} (기준 {CITATION_SUPPORT_MIN} 이상)")
    if problems:
        results.append(("Citation Accuracy", False, "; ".join(problems)))
    else:
        support = f", 번호의 근거가 뒷받침 {ok}/{len(cited_claims)}" if cited_claims else ""
        results.append(("Citation Accuracy", True, f"범위 밖 번호 0건, 누락 없음{support}"))

    # Completeness : 설정한 기업 수 = TRL 이 있는 기업 수
    with_trl = [c for c, block in blocks.items() if TRL.search(block)]
    lacking = [c for c in competitors if c not in with_trl]
    reason = f"TRL 있는 기업 {len(with_trl)}/{len(competitors)}곳"
    results.append(("Completeness", not lacking, reason + (f" (누락 : {', '.join(lacking)})" if lacking else "")))

    # Uncertainty Disclosure : 코드 (섹션 유무, 근거 없는 TRL 단정) + LLM (내용)
    problems = []
    if len(sections.get("5", "").strip()) < 20:
        problems.append("한계와 불확실성 서술 없음 또는 20자 미만")
    asserted = [c for c, block in blocks.items()
                if (m := TRL.search(block)) and m.group(1)[0].isdigit() and not cited_numbers(block)]
    if asserted:
        problems.append(f"근거 없이 TRL 단정 : {', '.join(asserted)}")
    if result is None:
        problems.append(skipped)
    elif not result.get("uncertainty", {}).get("passed"):
        problems.append(result.get("uncertainty", {}).get("reason", "구체적인 한계 서술 부족"))
    reason = "; ".join(problems) if problems else result.get("uncertainty", {}).get("reason", "")
    results.append(("Uncertainty Disclosure", not problems, reason))

    return results
