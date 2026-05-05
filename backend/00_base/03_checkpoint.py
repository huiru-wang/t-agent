import os
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langchain.agents import create_agent
from psycopg_pool import ConnectionPool
from langgraph.checkpoint.postgres import PostgresSaver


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

    DB_URI = (
        "postgresql://postgres:postgres@localhost:5432/app_db?sslmode=disable"
    )
    pool = ConnectionPool(DB_URI, max_size=4)
    checkpointer = PostgresSaver(pool)
    checkpointer.setup()

    return create_agent(
        model=model,
        tools=[web_search_tool],
        system_prompt="You are a helpful assistant",
        checkpointer=checkpointer,
    )


if __name__ == "__main__":
    create_simple_agent()
