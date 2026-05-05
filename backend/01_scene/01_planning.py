import json
import os
import uuid
from typing import Literal
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent, AgentState
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field
from langchain.tools import tool, ToolRuntime
from langchain_tavily import TavilySearch
from langgraph.types import Command
from langchain.messages import ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.tools import BaseTool
from langchain.agents.middleware import dynamic_prompt, ModelRequest

"""
INPUT:
{
    "messages": "帮我制定下2026五一假期的西湖旅行计划，关注天气、景点、住宿"
}
{
    "messages": "明天要去西湖旅行，给点建议"
}
"""

# ======================= 模型工厂 =======================


def get_model():
    """获取模型实例"""
    return ChatOpenAI(
        model="qwen3.5-plus",
        api_key=lambda: os.getenv("DASHSCOPE_API_KEY") or "",
        base_url=os.getenv("DASHSCOPE_BASE_URL") or None,
    )


# ======================= PlanManage =======================


class SubTask(BaseModel):
    id: str = Field(default_factory=lambda: f"t{uuid.uuid4().hex[:8]}")
    description: str
    group: int = 0
    depends_on: list[str] = Field(default_factory=list)
    status: Literal["pending", "running", "completed", "failed"] = "pending"
    result: str | None = None


class Plan(BaseModel):
    id: str = Field(default_factory=lambda: f"plan_{uuid.uuid4().hex[:8]}")
    tasks: list[SubTask] = Field(default_factory=list)
    status: Literal["planning", "executing", "completed", "failed"] = "planning"
    current_group: int = 0


class PlanManage:
    """
    管理计划和子任务的状态
    """

    plans = {}

    def create_plan(self, plan: Plan) -> str:
        """创建新计划"""
        self.plans[plan.id] = plan
        return plan.id

    def get_plan(self, plan_id: str) -> Plan:
        """获取计划"""
        return self.plans.get(plan_id)

    def get_format_plan(self, plan_id: str) -> str:
        """获取格式化的计划描述，以表格形式展示所有子任务最新状态"""
        plan = self.get_plan(plan_id)
        if not plan:
            return "计划不存在"

        # 创建表格头部
        table_header = "| SubTaskId | SubTaskDescription | Group | Depends | Status | Result |\n"
        table_header += "|----|------|------|------|------|----------|\n"

        # 构建表格行
        table_rows = []
        for task in plan.tasks:
            # 截取结果摘要，如果太长则省略
            result_summary = (
                task.result[:50] + "..."
                if task.result and len(task.result) > 50
                else (task.result or "")
            )
            # 依赖任务列表转为字符串
            deps_str = ", ".join(task.depends_on) if task.depends_on else "无"

            row = f"| {task.id} | {task.description} | {task.group} | {deps_str} | {task.status} | {result_summary} |"
            table_rows.append(row)

        # 组装完整表格
        table_content = table_header + "\n".join(table_rows)

        return f"## 旅行计划详情 (ID: {plan.id})\n\n状态: {plan.status}\n当前处理组: {plan.current_group}\n\n{table_content}"

    def get_sub_task(self, plan_id: str, task_id: str) -> SubTask:
        """
        获取子任务对象
        """
        plan = self.get_plan(plan_id)
        if not plan:
            return None

        task = next((t for t in plan.tasks if t.id == task_id), None)
        return task

    def get_sub_task_command(self, plan_id: str, task_id: str) -> str:
        """
        获取子任务及其完整的执行命令（包含依赖任务结果）
        返回值: (task对象, 结构化执行prompt)
        """
        plan = self.get_plan(plan_id)
        if not plan:
            return None, ""

        task = next((t for t in plan.tasks if t.id == task_id), None)
        if not task:
            return None, ""

        # 构建完整的执行上下文
        command_parts = []
        command_parts.append(f"任务目标: {task.description}")

        # 添加依赖任务结果
        if task.depends_on:
            command_parts.append(f"\n{' '.join(task.depends_on)}的任务背景信息:")
            for dep_id in task.depends_on:
                dep_task = next((t for t in plan.tasks if t.id == dep_id), None)
                if dep_task and dep_task.result:
                    command_parts.append(f"\n{dep_task.result}")

        # 组装完整的命令
        command = "\n".join(command_parts)

        return command

    def update_task(self, plan_id: str, task_id: str, result: str, status: str) -> SubTask:
        """更新任务状态"""
        plan = self.get_plan(plan_id)
        if not plan:
            return None

        for i, task in enumerate(plan.tasks):
            if task.id == task_id:
                plan.tasks[i] = task.copy(update={"result": result, "status": status})

                # 检查是否需要更新计划整体状态
                all_completed = all(t.status in ["completed", "failed"] for t in plan.tasks)
                if all_completed:
                    plan.status = "completed"

                break

        return plan.tasks[i]


# 创建全局计划管理器实例
plan_manager = PlanManage()


# ======================= 全局状态 =======================


class PlannerAgentState(AgentState):
    plan_id: str | None


# ======================= System Prompt =======================


SYSTEM_PROMPT = "你是任务规划助手，负责将复杂任务分解为可执行的子任务，并调度执行。\n## 执行流程\n1. 用户提出需求 → 调用 create_plan 分解任务\n2. 对每个任务调用 execute_task 执行\n3. 重复 execute_task 直到所有任务完成\n\n## 分组机制\n- 同一 group 的任务可以并行执行\n- 只有当所有依赖任务完成后，下一组才会解锁"

PLAN_SYSTEM_PROMPT = """你是一个专业的任务规划专家。将复杂需求拆解为可执行的子任务，关注依赖关系和并行机会，确保任务链高效推进。

## 通用拆解框架
1. **信息收集**：分析完成任务需要的信息资源，并创建需要的子任务，注意子任务之间的信息采集尽量避免重复
2. **目标执行**：基于信息资源，创建子任务完成目标
3. **任务报告**：对任务的直接过程、结果给出完整的报告

## 任务属性规范
- **group**: 整数。同组任务可并行执行，高组必须依赖低组完成，建议任务数量 <= 5, group数量 <= 3
- **depends_on**: 字符串列表。仅能引用更早 group 的任务 ID（如 `["t1"]`）
- **id**: 使用 `t1`, `t2` 等简洁格式（禁止 UUID 等复杂标识）
- **description**: 明确动词开头（如"查询..."、"制定..."），包含具体交付物

## 输出规则
1. 必须仅返回 **纯 JSON**，无任何额外文本
2. 按执行顺序分组：
   - Group 0: 所有无依赖的并行任务（信息收集类）
   - Group 1: 依赖 Group 0 结果的任务（方案设计类）
   - Group 2: 依赖 Group 1 的执行类任务...
3. 禁止创建循环依赖

## 中性示例（非实际输出）
{
  "tasks": [
    {"id": "t1", "description": "查询2026年5月杭州天气", "group": 0, "depends_on": []},
    {"id": "t2", "description": "查询杭州景点", "group": 0, "depends_on": []},
    {"id": "t3", "description": "基于t1和t2，制定旅行计划", "group": 1, "depends_on": ["t1", "t2"]},
    {"id": "t4", "description": "总结报告", "group": 2, "depends_on": ["t3"]}
  ]
}
"""

EXECUTE_SYSTEM_PROMPT = "你是一个任务执行专家。根据任务描述执行任务并返回结果。\n\n执行任务时，你需要：\n1. 理解任务目标\n2. 利用可用工具完成任务\n3. 返回执行结果"


# ======================= Sub Agents =======================


async def spawn_sub_agent(system_prompt: str, tools: list = None, user_prompt: str = "") -> str:
    agent = create_agent(
        model=get_model(),
        system_prompt=system_prompt,
        tools=tools or [],
        checkpointer=InMemorySaver(),
    )
    # messages 必须是 list of messages
    result = await agent.ainvoke({"messages": [{"role": "user", "content": user_prompt}]})
    return result["messages"][-1].text


# ======================= Tools =======================


async def get_execute_agent_tools() -> list[BaseTool]:
    # mcp
    AMAP_API_KEY = os.getenv("AMAP_API_KEY")

    client = MultiServerMCPClient(
        {"amap": {"transport": "http", "url": f"https://mcp.amap.com/mcp?key={AMAP_API_KEY}"}}
    )
    tools = await client.get_tools()

    # web_search
    web_search = TavilySearch(
        max_results=1,
        topic="general",
    )

    tools.append(web_search)

    return tools


@tool(
    "create_plan",
    description="创建计划：分析用户需求，并分解为子任务",
)
async def create_plan(runtime: ToolRuntime[PlannerAgentState], query: str) -> Command:
    """创建计划：分析用户需求，分解为子任务"""

    plan_id = runtime.state.get("plan_id")
    if not plan_id:
        # 2. 启动subagent完成任务拆解
        response = await spawn_sub_agent(PLAN_SYSTEM_PROMPT, [], f"需求：{query}")

        # 3. 解析 JSON
        try:
            data = json.loads(response.strip())
            tasks = [SubTask(**t) for t in data["tasks"]]
        except Exception:
            tasks = [SubTask(id="t1", description=query, group=0, depends_on=[])]

        # 4. 创建计划
        plan = Plan(tasks=tasks, status="executing")
        plan_id = plan_manager.create_plan(plan)

    plan_desc = plan_manager.get_format_plan(plan_id)

    return Command(
        update={
            "plan_id": plan_id,
            "messages": [
                ToolMessage(
                    content=f"✅ 计划已创建！\n\n{plan_desc}",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )


@tool(
    "execute_task",
    description="执行单个计划任务",
)
async def execute_task(runtime: ToolRuntime[PlannerAgentState], task_id: str) -> Command:
    """执行单个任务：获取依赖结果 → LLM 执行 → 更新状态"""
    plan_id = runtime.state.get("plan_id")

    # 1. 获取任务信息
    task = plan_manager.get_sub_task(plan_id, task_id)
    if not task:
        error_msg = f"任务 {task_id} 不存在"
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=error_msg,
                        tool_call_id=runtime.tool_call_id,
                    )
                ],
            }
        )

    # 2. 构建执行上下文
    context = plan_manager.get_sub_task_command(plan_id=plan_id, task_id=task_id)
    print(f"[SUBTASK] Execute Context: {context}")

    # 更新任务状态为运行中
    plan_manager.update_task(plan_id, task_id, "", "running")

    # 3. sub_agent执行
    tools = await get_execute_agent_tools()
    response = await spawn_sub_agent(EXECUTE_SYSTEM_PROMPT, tools, f"执行以下任务：{context}")

    # 4. 更新状态
    plan_manager.update_task(plan_id, task_id, response, "completed")

    return Command(
        update={
            "messages": [
                ToolMessage(
                    content=f"任务 [{task_id}] 已完成，任务结果：{response}",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )


@dynamic_prompt
def dynamic_prompt(request: ModelRequest) -> str:
    """动态提示词每次模型调用注入任务最新状态"""
    state = request.state
    plan_id = state.get("plan_id")

    if plan_id:
        plan_status = plan_manager.get_format_plan(plan_id)
        print(f"[DYNAMIC_PROMPT] Plan Detail: {plan_status}")
        return f"{SYSTEM_PROMPT}\n\n## 当前计划状态\n{plan_status}"
    else:
        return SYSTEM_PROMPT


# ======================= Main Agent =======================


def create_simple_agent():
    return create_agent(
        model=get_model(),
        system_prompt=SYSTEM_PROMPT,
        state_schema=PlannerAgentState,
        middleware=[dynamic_prompt],
        tools=[create_plan, execute_task],
        checkpointer=InMemorySaver(),
    )
