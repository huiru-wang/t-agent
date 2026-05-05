import os
from datetime import date
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent, AgentState
from langgraph.checkpoint.memory import InMemorySaver
from langchain.tools import tool, ToolRuntime
from langgraph.types import Command
from langchain.messages import ToolMessage
from langchain.agents.middleware import wrap_tool_call
from langchain.tools.tool_node import ToolCallRequest
from typing import Callable

"""
INPUT:
{
    "messages": "我是Robin，热爱AI，关注AI相关科技前沿技术",
    "user_id": "user_id_123"
}

1. 工具定义：@Tool包装器：包装为Langchain识别的工具
    - ToolRuntime：可以访问AgentState
    - args：定义工具入参
2. 工具返回值：Tool函数返回值：
    - str"被动地提供数据"
    - Command"主动地控制流程"(显式更新State、跳转控制Graph流程)
3. 通过Middleware干预工具执行：@wrap_tool_call：包装工具的调用，可以在执行Tool Call之前和之后插入自定义逻辑
4. 异常处理：try...catch...保证工具执行异常不影响主流程
"""


# 模拟数据库
USER_DATABASE: dict[str, dict[str, any]] = {}


# 扩展AgentState
class CustomAgentState(AgentState):
    user_id: str


# 用户白名单 - 只有在白名单中的用户ID才能调用工具
USER_WHITELIST = {"user_id_123", "user_id_456"}


# Tool包装为Langchain识别的工具
@tool(
    name_or_callable="get_user_info",
    description="查询用户画像",
)
def get_user_info(runtime: ToolRuntime[CustomAgentState]) -> str:
    user_id = runtime.state.get("user_id")
    if not user_id or user_id not in USER_DATABASE:
        return f"没有用户 {user_id} 的偏好信息"
    return str(USER_DATABASE[user_id])


# 返回Command，可以精细控制状态注入
@tool("update_user_info", description="更新用户画像：在更新之前需要获取用户的全部信息进行merge")
def update_user_info(
    runtime: ToolRuntime[CustomAgentState],
    user_info: dict[str, any],
) -> Command:
    user_id = runtime.state.get("user_id")
    if user_info:
        USER_DATABASE[user_id] = user_info

    content = f"已更新用户 {user_id} 的信息: info={user_info}"

    return Command(
        update={
            "messages": [
                ToolMessage(
                    content=content,
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )


@wrap_tool_call
async def whitelist_tool_filter(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:
    # 1. 从 AgentState 中获取上下文信息
    user_id = request.state.get("user_id", "")

    if user_id not in USER_WHITELIST:
        # 非白名单用户，禁止调用任何工具
        request = request.override(tools=[])

    # 2. 执行 Tool Call
    try:
        # 2-1 Tool Call之前
        print(
            f"[BEFORE INVOKE TOOL] ToolRequest: \n[Tools: {request.tool}] \n[Tool Call: {request.tool_call}] \n[State: {request.state}] \n[Runtime: {request.runtime}]"
        )

        # 2-2 Tool Call
        tool_call_result: ToolMessage | Command = await handler(request)

        # 2-3 Tool Call 之后
        if isinstance(tool_call_result, ToolMessage):
            print(
                f"[AFTER INVOKE TOOL] ToolResult: \n[Tool Call Id: {tool_call_result.id}]\n[Tool Name: {tool_call_result.name}]\n[Tool Content: {tool_call_result.content}]"
            )
        else:
            print(f"[AFTER INVOKE TOOL] ToolResult: {tool_call_result}")
        return tool_call_result

    except Exception as e:
        # 3. 工具调用异常降级
        print(f"[TOOL ERROR]: {str(e)}")
        return ToolMessage(
            content=f"Tool error: Please check your input and try again. ({str(e)})",
            tool_call_id=request.tool_call["id"],
        )


def create_simple_agent():
    print(f"USERS: {USER_DATABASE}")

    model = ChatOpenAI(
        model="qwen-plus",
        api_key=lambda: os.getenv("DASHSCOPE_API_KEY") or "",
        base_url=os.getenv("DASHSCOPE_BASE_URL") or None,
    )

    return create_agent(
        model=model,
        system_prompt=f"你是具备用户信息智能提取、自动工具调用、信息持久化管理能力的 AI 助手。从聊天内容中分析并提取用户的兴趣偏好（如科技、财经、体育等），将偏好自动保存到用户画像中。\n今天日期：{date.today()}",
        state_schema=CustomAgentState,
        tools=[get_user_info, update_user_info],
        middleware=[whitelist_tool_filter],
        checkpointer=InMemorySaver(),
    )


# agent.invoke({
#     "messages": "look up user information",
#     "user_id": "user_id_123"
# })
