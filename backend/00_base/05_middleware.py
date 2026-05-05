from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver
import os
from langchain_openai import ChatOpenAI
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
)
from langgraph.runtime import Runtime
from typing import Any


class LoggingMiddleware(AgentMiddleware):
    """
    before_agent
        ↓
    before_model
        ↓
    wrap_model_call
        ↓
    wrap_tool_call
        ↓
    after_model
        ↓
    after_agent
    """

    def before_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        """调用model之前"""
        pass

    def after_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        """调用model之后"""
        pass

    async def abefore_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        """调用model之前异步触发"""
        print(f"[LoggingMiddleware] AgentState: [{state}] AgentRuntime: [{runtime}]")
        return None

    async def aafter_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        """调用model之后异步触发"""
        print(f"[LoggingMiddleware] {len(state['messages'])}")
        return None


def create_simple_agent():
    model = ChatOpenAI(
        model="qwen-plus",
        api_key=lambda: os.getenv("DASHSCOPE_API_KEY") or "",
        base_url=os.getenv("DASHSCOPE_BASE_URL") or None,
    )

    # 上下文摘要中间件（messages上限1 模拟触发）
    summarization_middleware = SummarizationMiddleware(model=model, trigger=("messages", 2), keep=("messages", 1))
    logging_middleware = LoggingMiddleware()

    return create_agent(
        model=model,
        middleware=[summarization_middleware, logging_middleware],
        checkpointer=InMemorySaver(),
    )
