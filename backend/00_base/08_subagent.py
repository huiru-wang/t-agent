import os
from datetime import date
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langgraph.checkpoint.memory import InMemorySaver
from langchain_tavily import TavilySearch

"""
INPUT:
{
    "messages": "帮我查下今天北京的天气"
}

多 Agent 演示：主 Agent 分发任务给子 Agent

架构：
User → 主Agent → task工具 → 子Agent (Travel/News/UserProfile)
                            ↓
                    SUB_AGENTS 注册表

核心概念：
- 主Agent：负责任务分发，不直接处理具体业务
- 子Agent：处理具体任务（旅行、新闻、用户画像）
- task工具：根据agent_name路由到对应子Agent
"""

SUB_AGENTS = {
    "TRAVEL_AGENT": {
        "system_prompt": "你是一个旅行助手。当用户询问天气、地点、景点等信息时，使用web_search工具搜索相关信息。",
    },
    "NEWS_AGENT": {
        "system_prompt": "你是一个新闻助手。当用户询问最新新闻时，使用web_search工具搜索相关新闻。",
    },
    "USER_PROFILE_AGENT": {
        "system_prompt": "你是一个用户画像助手。你专门提取用户的兴趣偏好并保存。询问用户他们关注哪些领域。",
    },
}


@tool("task", description="分发任务给专用子Agent处理")
def task(runtime: ToolRuntime, agent_name: str, query: str) -> str:
    """
    根据 agent_name 调用对应子Agent处理 query

    Args:
        agent_name: 子Agent名称，如 TRAVEL_AGENT, NEWS_AGENT, USER_PROFILE_AGENT
        query: 要处理的任务描述

    Returns:
        子Agent处理结果
    """
    config = SUB_AGENTS.get(agent_name)
    if not config:
        return f"未知Agent: {agent_name}，可用: {list(SUB_AGENTS.keys())}"

    web_search = TavilySearch(
        max_results=1,
        topic="general",
    )

    thread_id = runtime.context["thread_id"]

    sub_agent = create_agent(
        model=get_model(),
        system_prompt=config["system_prompt"] + f"今天日期：{date.today()}",
        tools=[web_search],
    )

    result = sub_agent.invoke(
        {"messages": query},
        {"configurable": {"thread_id": thread_id}},
    )

    print(f"SubAgent Result: {result}")

    # 提取最后一条AI消息
    ai_message = result["messages"][-1]
    return ai_message.content if hasattr(ai_message, "content") else str(ai_message)


def get_model() -> ChatOpenAI:
    return ChatOpenAI(
        model="qwen-plus",
        api_key=lambda: os.getenv("DASHSCOPE_API_KEY") or "",
        base_url=os.getenv("DASHSCOPE_BASE_URL") or None,
    )


def create_simple_agent():
    """主 Agent - 任务调度员"""
    return create_agent(
        model=get_model(),
        system_prompt="""你是任务调度员。
            1. 分析用户需求，选择合适的子Agent处理
            2. 可用子Agent：
            - TRAVEL_AGENT：处理旅行、天气、地点相关问题
            - NEWS_AGENT：处理新闻搜索请求
            - USER_PROFILE_AGENT：处理用户偏好提取

            调用task工具分发任务。
        """,
        tools=[task],
        checkpointer=InMemorySaver(),
    )
