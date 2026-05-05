import os
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import dynamic_prompt, ModelRequest
from langchain_community.embeddings import DashScopeEmbeddings


"""
INPUT:
{
    "messages": "介绍下霄汉科技公司的考勤政策"
}

使用内存向量数据库，传统RAG和Agentic RAG结合

启动LangGraph服务：`langgraph dev --allow-blocking`

UserQuery -> 语义召回 -> 嵌入上下文 -> LLM Call -> Tool Call -> Response
                                        ⬆️           ⬇️
                                            语义召回
"""


# ======================= 加载、分片、向量化、存储 =======================


# 全局变量存储 VectorStore
_vector_store = None


def get_vector_store():
    global _vector_store
    if _vector_store is None:
        # 1. 修正：使用正确的 DashScope Embedding 初始化
        embeddings = DashScopeEmbeddings(
            model="text-embedding-v2",
            # 注意：DashScope 的 Key 需要单独传入或通过环境变量，不要混用 OpenAI 的参数
            dashscope_api_key=os.getenv("DASHSCOPE_API_KEY"),
        )
        _vector_store = InMemoryVectorStore(embeddings)
    return _vector_store


def load_docs():
    doc = """
    ## 霄汉科技 - 员工考勤与工时管理规定 (2025版)
    发布部门： 人力资源中心 & 行政管理部
    生效日期： 2025年1月1日
    适用范围： 全体正式员工（杭州总部、上海分部、深圳办事处及远程员工）
    
    ### 1. 核心工作制度
    我司实行标准工时制与弹性工时制相结合的管理模式。
    标准工时： 适用于行政、财务及运维岗位。
    周一至周五：09:00 - 18:00（含1小时午休）。
    弹性工时： 适用于研发、产品及设计岗位。
    核心在岗时间：10:00 - 16:00。
    每日需完成8小时有效工时。
    
    ### 2. 打卡与签到规则
    打卡方式： 杭州总部员工需通过企业微信进行人脸识别打卡。异地员工需通过GPS定位打卡。
    迟到/早退界定：
    标准工时员工，09:15后打卡视为迟到。
    弹性工时员工，若核心时间未在岗且未报备，视为缺勤。
    忘打卡处理： 每月有3次补卡机会，超过3次需提交《未打卡说明单》并扣除相应工时工资。

    ### 3. 周末与节假日管理
    周六办公政策： 公司实行大小周工作制。
    大周（单周）： 周六为正常工作日，上班时间为 10:00 - 17:00（核心项目组强制到岗）。
    小周（双周）： 周六为休息日。
    判定规则：2026年5月2日属于大周，为工作日。
    法定节假日： 严格遵循国家法定节假日安排。杭州总部员工在法定节假日加班需提前申请调休或支付300%薪资。
    """

    vector_store = get_vector_store()

    # 文档切分并存储
    vector_store.add_documents(
        documents=[Document(page_content=doc.strip(), metadata={"source": "local_doc"})]
    )


# ======================= 召回、LLM生成 =======================


@dynamic_prompt
def prompt_with_context(request: ModelRequest) -> str:
    """语义召回 -> 嵌入上下文"""

    last_query = request.state["messages"][-1].text
    vector_store = get_vector_store()
    retrieved_docs = vector_store.similarity_search(last_query, k=1)
    docs_content = "\n\n".join(doc.page_content for doc in retrieved_docs)

    print(f"[USER QUERY: {last_query}]\n[DOCS: {docs_content}]")

    return (
        "你是一个问答助手。使用以下检索到的内容来回答问题。\n"
        f"相关文档：\n{docs_content}\n\n"
        "如果文档中没有相关信息，请如实说明。"
    )


@tool("retrieve_knowledge", description="检索霄汉科技公司政策")
def retrieve_knowledge(query: str):
    """主动语义召回工具"""
    vector_store = get_vector_store()
    retrieved_docs = vector_store.similarity_search(query, k=3)
    serialized = "\n\n".join(
        f"[文档{i + 1}] {doc.page_content}" for i, doc in enumerate(retrieved_docs)
    )
    return serialized, retrieved_docs


def create_simple_agent():
    load_docs()

    model = ChatOpenAI(
        model="qwen-plus",
        api_key=lambda: os.getenv("DASHSCOPE_API_KEY") or "",
        base_url=os.getenv("DASHSCOPE_BASE_URL") or None,
    )

    return create_agent(
        model=model,
        system_prompt="你是霄汉科技公司的AI助手",
        middleware=[prompt_with_context],
        tools=[retrieve_knowledge],
        checkpointer=InMemorySaver(),
    )
