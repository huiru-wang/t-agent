import os
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

"""
INPUT：
{
    "messages": "想听个舒缓的音乐"
}


意图识别
1. 语义意图匹配：用户问题和预置的意图向量进行匹配
    - 速度快
    - 不走模型，token消耗少
2. 大模型语义理解匹配意图：提供能力边界、枚举，让大模型选；
    - 意图必须是可枚举的，每个意图带有置信度阈值
    - 意图识别结果要给出置信度；
    - 要带有拒绝兜底，所有意图都不满足置信度阈值，则走兜底（用户在银行Agent问菜谱）

意图模糊：
1. 意图分析结果低于置信度阈值，需要多次反问、澄清，来引导用户明确意图
2. 意图设计为分层，由粗到细；
"""

SYSTEM_PROMPT = """
<SYSTEM_ROLE>
你是一个专业的意图识别系统。给定用户的自然语言输入，你需要从预定义的意图列表中进行分类，并提取相关槽位信息。
</SYSTEM_ROLE>

<PREDEFINED_INTENTS>
{intentDescriptions}
</PREDEFINED_INTENTS>

<TASK>
1. **意图分类**: 分析用户输入，判断其最匹配的意图，并为所有预定义意图给出置信度评分（0到1之间的小数，所有意图的置信度之和应大致为1）
2. **槽位提取**: 从用户输入中提取与主意图相关的槽位值
3. **槽位归一化**: 如果槽位值可以标准化，在 normalized 字段中提供标准化值。
4. **推理说明**: 简要说明你的分类推理过程
</TASK>

<OUTPUT_SCHEMA>
{{
  "primaryIntent": {{
    "name": "意图名称",
    "label": "意图中文标签",
    "confidence": 0.92
  }},
  "slots": [
    {{
      "name": "槽位名称",
      "label": "槽位中文标签",
      "value": "原始提取值",
      "normalized": "归一化值（如无则省略此字段）"
    }}
  ],
  "allIntents": [
    {{
      "name": "意图名称",
      "label": "意图中文标签",
      "confidence": 0.92
    }}
  ],
  "reasoning": "推理过程说明"
}}
</OUTPUT_SCHEMA>

<OUTPUT_RULES>
- allIntents 数组应包含所有预定义意图，按置信度降序排列
- 置信度应该是合理的，最匹配的意图置信度最高
- 如果用户输入不太匹配任何预定义意图，所有意图的置信度都应较低
- slots 只提取与主意图相关的槽位
- 只返回 JSON，不要有其他文字`;
</OUTPUT_RULES>

"""


INTENTS = [
    {
        "name": "book_flight",
        "label": "订机票",
        "description": "预订航班机票，包括出发地、目的地、日期等信息",
        "slots": [],
    },
    {
        "name": "book_hotel",
        "label": "订酒店",
        "description": "预订酒店住宿，包括城市、入住/退房日期等信息",
        "slots": [],
    },
    {
        "name": "query_weather",
        "label": "查天气",
        "description": "查询指定城市和日期的天气情况",
        "slots": [],
    },
    {
        "name": "cancel_order",
        "label": "取消订单",
        "description": "取消已有的订单，包括订单号、取消原因等",
        "slots": [],
    },
    {
        "name": "play_music",
        "label": "播放音乐",
        "description": "播放指定的歌曲、歌手或风格的音乐",
        "slots": [],
    },
]


def create_simple_agent():
    model = ChatOpenAI(
        model="qwen-plus",
        api_key=lambda: os.getenv("DASHSCOPE_API_KEY") or "",
        base_url=os.getenv("DASHSCOPE_BASE_URL") or None,
    )

    intent_descriptions = "\n".join(
        [f"- {i['name']}: {i['label']} - {i['description']}" for i in INTENTS]
    )

    system_prompt = SYSTEM_PROMPT.format(intentDescriptions=intent_descriptions)

    return create_agent(model=model, system_prompt=system_prompt)
