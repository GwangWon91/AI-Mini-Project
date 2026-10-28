"""
최종 보고서 평가 안정성 확인
──────────────────────────────────────────────────────────────
질문을 1회 실행하고, 같은 보고서를 한 번 더 평가해 항목별 판정이 같은지 비교합니다.
  1회차 : 그래프 실행 중 step_evaluator 의 평가
  2회차 : 같은 보고서·근거로 evaluate_report 를 다시 호출

사용법 (backend 폴더에서 실행)
    uv run python scripts/check_eval_stability.py                  # hbf Q2, 정상 모드
    uv run python scripts/check_eval_stability.py --item hbf --q q2 --test
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))   # backend/ 를 import 경로에 추가

from app.agent.evaluators import evaluate_report
from app.agent.graph import graph
from app.config import get_item, settings
from app.llm import start_cost_tracking, spent_usd


async def main(item_id: str, q: str, test_mode: bool) -> None:
    item = get_item(item_id)
    state = {
        "run_id": "stability",
        "item_id": item_id,
        "item_name": item["name"],
        "competitors": item["competitors"],
        "query": item["test_questions"][q],
        "test_mode": test_mode,
    }
    start_cost_tracking()
    final = await graph.ainvoke(state, config={"recursion_limit": settings.recursion_limit})
    run_cost = spent_usd()

    start_cost_tracking()   # 2회차 평가는 점검용이라 비용 상한을 새로 적용
    second = await evaluate_report(final)

    first = {r["stage"]: r for r in final["final_eval"]}
    diff = 0
    print(f"\n[{item_id} {q.upper()} · {'테스트' if test_mode else '정상'} 모드] 실행 비용 ${run_cost:.5f}, 2회차 평가 비용 ${spent_usd():.5f}\n")
    for name, passed, reason in second:
        a = first[name]
        same = a["passed"] == passed
        diff += not same
        mark = "같음" if same else "다름"
        print(f"- {name} : 1회차 {'통과' if a['passed'] else '미통과'} / 2회차 {'통과' if passed else '미통과'} ({mark})")
        print(f"    1회차 이유 : {a['reason']}")
        print(f"    2회차 이유 : {reason}")
    print(f"\n판정이 다른 항목 : {diff}개 / {len(second)}개 (기준 1개 이하)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--item", default="hbf")
    parser.add_argument("--q", default="q2")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    asyncio.run(main(args.item, args.q, args.test))
