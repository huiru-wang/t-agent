import asyncio
from langgraph_sdk import get_client


async def main():
    client = get_client(url="http://localhost:2024")

    state = await client.threads.get(
        thread_id="a610dd44-99a0-4e49-8e9c-f8755e28f014"
    )

    print(state)


if __name__ == "__main__":
    asyncio.run(main())
