import os
from langchain_tavily import TavilySearch
from langchain_openai import ChatOpenAI

# graphs.py
from typing import TypedDict, Annotated
from operator import add
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode


# 定义 AgentState
class AgentState(TypedDict):
    messages: Annotated[list, add]


def create_simple_agent():
    # 工具初始化（保持您原有逻辑）
    web_search = TavilySearch(
        max_results=1,
        topic="general",
    )

    model = ChatOpenAI(
        model="qwen-plus",
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url=os.getenv("DASHSCOPE_BASE_URL"),
    )

    # 构建StateGrap
    # 1. 定义AgentState
    # 2. 添加需要的node
    # 3. 通过edge关联node
    workflow = (
        StateGraph(AgentState)
        .add_node("model", model)
        .add_node("tools", ToolNode([web_search]))
        .add_edge(START, "model")
        .add_conditional_edges(
            "model",
            lambda x: "tools" if x["messages"][-1].tool_calls else END,
        )
        .add_edge("tools", "model")
    )

    return workflow.compile()
