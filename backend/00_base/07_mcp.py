from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
import os
from datetime import date
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

"""
{
    "messages": "查下今天西湖的天气"
}
"""


async def create_simple_agent():
    AMAP_API_KEY = os.getenv("AMAP_API_KEY")

    client = MultiServerMCPClient(
        {"amap": {"transport": "http", "url": f"https://mcp.amap.com/mcp?key={AMAP_API_KEY}"}}
    )

    tools = await client.get_tools()

    model = ChatOpenAI(
        model="qwen-plus",
        api_key=lambda: os.getenv("DASHSCOPE_API_KEY") or "",
        base_url=os.getenv("DASHSCOPE_BASE_URL") or None,
    )

    return create_agent(
        model=model,
        system_prompt=f"You are a helpful assistant 。Tody is：{date.today()}",
        tools=tools,
        checkpointer=InMemorySaver(),
    )
