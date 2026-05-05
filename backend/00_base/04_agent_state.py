import os
from langchain_tavily import TavilySearch
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent, AgentState
from langgraph.checkpoint.memory import InMemorySaver


class CustomAgentState(AgentState):
    user_id: str
    preferences: dict


def create_simple_agent():
    web_search = TavilySearch(
        max_results=1,
        topic="general",
    )

    model = ChatOpenAI(
        model="qwen-plus",
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url=os.getenv("DASHSCOPE_BASE_URL"),
    )

    return create_agent(
        model=model,
        system_prompt="you are an help assistant",
        state_schema=CustomAgentState,
        tools=[web_search],
        checkpointer=InMemorySaver(),
    )
