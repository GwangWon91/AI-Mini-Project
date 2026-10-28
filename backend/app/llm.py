"""
LLM / 임베딩 생성과 사용량 기록
- 모든 LLM 호출은 이 파일의 ainvoke_tracked / astream_tracked 를 거칩니다.
- 호출이 끝날 때마다 llm_usage 이벤트(토큰 수, 예상 비용)가 발생합니다.
- 실행 1회의 누적 비용을 모아 두고, 호출 전에 비용 상한을 넘었는지 확인합니다.
"""
from __future__ import annotations

from contextvars import ContextVar
from functools import lru_cache

from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.config import PRICING_PER_1M, settings
from app.events import LlmUsage, Progress, Token, emit


@lru_cache
def get_llm() -> ChatOpenAI:
    # stream_usage=True : 스트리밍 응답에서도 토큰 사용량을 받기 위한 옵션
    return ChatOpenAI(model=settings.llm_model, temperature=0, stream_usage=True)


@lru_cache
def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=settings.embedding_model)


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICING_PER_1M.get(model, (0.0, 0.0))
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


# 실행 1회의 누적 비용 (main.py 에서 실행마다 새로 시작)
_run_cost: ContextVar[dict | None] = ContextVar("run_cost", default=None)


class BudgetExceeded(Exception):
    """비용 상한에 도달해 LLM 호출을 하지 않았을 때 발생합니다."""


def start_cost_tracking() -> None:
    _run_cost.set({"usd": 0.0})


def spent_usd() -> float:
    cost = _run_cost.get()
    return cost["usd"] if cost else 0.0


def budget_exceeded() -> bool:
    return spent_usd() >= settings.cost_limit_usd


def _check_budget(node: str) -> None:
    """호출 전 확인 : 이미 상한에 도달했으면 호출하지 않습니다."""
    if budget_exceeded():
        message = f"[비용 상한] 누적 ${spent_usd():.5f} / 상한 ${settings.cost_limit_usd:.5f} 도달로 LLM 호출 생략"
        emit(Progress(node=node, message=message))
        raise BudgetExceeded(message)


def _emit_usage(node: str, message) -> None:
    usage = getattr(message, "usage_metadata", None) or {}
    input_tokens = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)
    cost_usd = estimate_cost(settings.llm_model, input_tokens, output_tokens)
    cost = _run_cost.get()
    if cost is not None:
        cost["usd"] += cost_usd
    emit(LlmUsage(
        node=node,
        model=settings.llm_model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=cost_usd,
    ))


async def ainvoke_tracked(messages: list[BaseMessage], node: str, json_mode: bool = False) -> str:
    """LLM을 한 번 호출하고 응답 텍스트를 돌려줍니다. (사용량 이벤트 자동 발생, json_mode=True 면 JSON 응답)"""
    _check_budget(node)
    llm = get_llm().bind(response_format={"type": "json_object"}) if json_mode else get_llm()
    response = await llm.ainvoke(messages)
    _emit_usage(node, response)
    return response.content


async def astream_tracked(messages: list[BaseMessage], node: str) -> str:
    """
    LLM 응답을 조각(token) 단위로 Frontend에 흘려보내면서 전체 텍스트를 돌려줍니다.
    조각들을 더해(+) 하나의 메시지로 합치면 마지막에 사용량 정보가 들어 있습니다.
    """
    _check_budget(node)
    full = None
    async for chunk in get_llm().astream(messages):
        if chunk.content:
            emit(Token(node=node, text=chunk.content))
        full = chunk if full is None else full + chunk
    if full is None:
        return ""
    _emit_usage(node, full)
    return full.content
