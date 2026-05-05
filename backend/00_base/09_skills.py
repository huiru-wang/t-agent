import os
from datetime import date
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langgraph.checkpoint.memory import InMemorySaver

"""
{
    "messages": "帮我写个SQL：从t_task表中获取最新的一条记录"
}
"""

# 实际工程中需要专门的SKILLS模块来支持文件系统注册SKILLS
SKILLS = {
    "write_sql": {
        "name": "write_sql",
        "description": "根据需求实现SQL并验证SQL",
        "content": "这是一个SQL编写技能。需要调用 write_sql_standard 参考SQL编写规范。",
        "references": {
            "write_sql_standard": """## SQL编写规范
                                        1. SELECT 语句优化
                                        - 避免 SELECT *
                                        - 使用具体的列名

                                        2. 索引使用
                                        - WHERE 条件列建立索引
                                        - 避免在索引列上使用函数

                                        3. JOIN 优化
                                        - 小表驱动大表
                                        - 使用 EXPLAIN 分析查询

                                        返回格式：规范说明""",
        },
    }
}


def get_skills_desc() -> str:
    """获取所有可用技能描述"""
    lines = ["可用技能："]
    for name, info in SKILLS.items():
        lines.append(f"- {name}: {info['description']}")
    return "\n".join(lines)


@tool("load_skill", description=f"可用SKILLS: {get_skills_desc()}")
def load_skill(runtime: ToolRuntime, skill_name: str, reference_name: str | None = None) -> str:
    if skill_name not in SKILLS:
        return f"未知技能: {skill_name}，可用: {list(SKILLS.keys())}"

    content = SKILLS[skill_name]["content"]
    references = SKILLS[skill_name]["references"]
    reference_content = ""

    if reference_name and reference_name in references:
        reference_content = references[reference_name]

    return f"## {skill_name}\n\n{content}\n\n### Reference\n\n{reference_content}"


def create_simple_agent():
    model = ChatOpenAI(
        model="qwen-plus",
        api_key=lambda: os.getenv("DASHSCOPE_API_KEY") or "",
        base_url=os.getenv("DASHSCOPE_BASE_URL") or None,
    )

    return create_agent(
        model=model,
        system_prompt=f"你是一个技能助手。可以加载技能获取详细内容，支持渐进式加载引用技能。\n今天日期：{date.today()}",
        tools=[load_skill],
        checkpointer=InMemorySaver(),
    )
