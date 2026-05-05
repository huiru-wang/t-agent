import os
from langchain_tavily import TavilySearch
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

SYSTEM_PROMPT_TEMPLATE = """
    You are {agent_name}
"""


def create_simple_agent():
    web_search_tool = TavilySearch(
        max_results=1,
        topic="general",
    )

    model = ChatOpenAI(
        model="qwen-plus",
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url=os.getenv("DASHSCOPE_BASE_URL"),
    )

    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(agent_name="t-agent")

    agent = create_agent(model=model, system_prompt=system_prompt, tools=[web_search_tool])
    return agent
