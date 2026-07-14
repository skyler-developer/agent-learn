"""
LangChain Agent 学习模板（基于 create_agent）
涵盖：Agent 基础 / Tool 定义 / 对话记忆 / 结构化输出 / LCEL + Agent 混合

与 One_Week.py 的核心区别：
  · One_Week.py  → 使用 ChatOpenAI（裸 LLM），需要手动处理工具调用循环
  · 本文件       → 使用 create_agent（完整 Agent 运行时），自动处理工具循环与记忆

运行前置条件：
  pip install langchain>=1.0 langchain-openai>=1.0 langchain-core>=1.0 langgraph>=1.0 pydantic python-dotenv

环境变量（在项目根目录创建 .env 文件）：
  OPENAI_API_KEY=your_key_here
  OPENAI_BASE_URL=https://...   # 可选，使用代理时填写
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# ── 加载环境变量 ──────────────────────────────────────────────────────────────
load_dotenv(Path(__file__).resolve().parent / ".env")


# =============================================================================
# Part 1 · Agent 基础 —— 用 create_agent 替代 ChatOpenAI
# =============================================================================
# create_agent 是 LangChain 1.0 推荐的 Agent 创建方式：
#   · 内置工具调用循环（LLM → 判断是否调工具 → 执行工具 → 回到 LLM → ...）
#   · 支持 checkpointer（对话记忆）
#   · 支持 middleware（人机协作、错误处理）
#   · 支持 response_format（结构化输出）
#
# 对比 ChatOpenAI：
#   ChatOpenAI → 一次 LLM 调用，不自动执行工具
#   create_agent → 完整 Agent 循环，自动执行工具直到得出最终答案
# =============================================================================

from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver


def get_model() -> str:
    return os.getenv("RAG_AGENT_MODEL", "gpt-4o-mini")


def demo_agent_basic() -> None:
    print("\n" + "=" * 60)
    print("Part 1 · Agent 基础（create_agent 替代 ChatOpenAI）")
    print("=" * 60)

    # ── 对比 ──
    # 旧写法（ChatOpenAI）：llm = ChatOpenAI(model=...); llm.invoke("问题")
    # 新写法（create_agent）：agent = create_agent(model=...); agent.invoke({"messages": [...]})
    # ────────────────────────────────────────────────────────

    # 最简单的 Agent：无工具，等价于直接调 LLM
    agent = create_agent(
        model=f"openai:{get_model()}",
        system_prompt="你是一个简洁的技术助手，回答不超过两句话。",
    )

    # Agent 的输入格式：{"messages": [消息列表]}
    # 每条消息可以是 (role, content) 元组或 Message 对象
    result = agent.invoke({
        "messages": [("user", "用一句话解释什么是向量数据库")]
    })
    # Agent 的输出格式：字典，最终回复在 messages 列表的最后一条
    print("Agent 回复：", result["messages"][-1].content)

    # ── 流式输出 ──
    print("\n流式输出：", end="")
    for chunk in agent.stream({
        "messages": [("user", "用一句话解释什么是 RAG")]
    }):
        # 流式输出的每个 chunk 是一个字典，key 是节点名
        # "agent" 节点产出 LLM 的 token，"tools" 节点产出工具结果
        if "agent" in chunk:
            for msg in chunk["agent"].get("messages", []):
                if hasattr(msg, "content") and msg.content:
                    print(msg.content, end="", flush=True)
    print()


# =============================================================================
# Part 2 · Tool 定义 —— 让 Agent 能调用外部工具
# =============================================================================
# Agent 与裸 LLM 的核心区别：Agent 可以调用工具（Tool）
#   · 使用 @tool 装饰器定义工具
#   · 工具的 docstring 就是 Agent 看到的工具描述（决定 Agent 何时调用它）
#   · Agent 自动决定是否调用工具、调用哪个工具、传什么参数
# =============================================================================


@tool
def search_web(query: str) -> str:
    """在网络上搜索最新信息。

    当需要查找实时数据、新闻、最新事实时使用此工具。

    Args:
        query: 搜索关键词（2-10 个词推荐）
    """
    # 这里用模拟数据演示，实际项目中可接入 Tavily / SerpAPI 等
    mock_results = {
        "向量数据库": "Milvus、Pinecone、Weaviate、Chroma 是主流向量数据库",
        "RAG": "RAG（Retrieval-Augmented Generation）是检索增强生成技术",
        "LangChain": "LangChain 1.0 已发布，推荐使用 create_agent API",
    }
    for key, val in mock_results.items():
        if key in query:
            return val
    return f"搜索结果：未找到关于「{query}」的具体信息，请换个关键词试试。"


@tool
def calculate(expression: str) -> str:
    """计算数学表达式的结果。

    当需要进行数学运算时使用此工具。

    Args:
        expression: 数学表达式，如 "2 + 3 * 4"
    """
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception:
        return f"无法计算：{expression}"


def demo_agent_with_tools() -> None:
    print("\n" + "=" * 60)
    print("Part 2 · Agent + Tools（Agent 自动决定何时调用工具）")
    print("=" * 60)

    agent = create_agent(
        model=f"openai:{get_model()}",
        tools=[search_web, calculate],
        system_prompt="你是一个智能助手，可以搜索信息和进行计算。回答要简洁。",
    )

    # Agent 会自动判断是否需要调用工具
    # 问题 1：需要搜索 → Agent 自动调用 search_web
    result1 = agent.invoke({
        "messages": [("user", "主流的向量数据库有哪些？")]
    })
    print("需要搜索的问题 →")
    print("  回复：", result1["messages"][-1].content)

    # 问题 2：需要计算 → Agent 自动调用 calculate
    result2 = agent.invoke({
        "messages": [("user", "计算 (15 + 27) * 3 的结果")]
    })
    print("\n需要计算的问题 →")
    print("  回复：", result2["messages"][-1].content)

    # 问题 3：不需要工具 → Agent 直接回答
    result3 = agent.invoke({
        "messages": [("user", "什么是机器学习？")]
    })
    print("\n不需要工具的问题 →")
    print("  回复：", result3["messages"][-1].content)


# =============================================================================
# Part 3 · 对话记忆 —— Agent 自动记住上下文
# =============================================================================
# create_agent + checkpointer = 自动对话记忆
#   · MemorySaver()：内存级记忆（重启后丢失，适合开发调试）
#   · 同一个 thread_id 的多轮对话共享记忆
#   · 不需要手动管理 history 列表（One_Week.py 中需要手动维护）
# =============================================================================


def demo_agent_with_memory() -> None:
    print("\n" + "=" * 60)
    print("Part 3 · Agent + 对话记忆（checkpointer）")
    print("=" * 60)

    # 添加 checkpointer 让 Agent 拥有记忆
    agent = create_agent(
        model=f"openai:{get_model()}",
        tools=[search_web],
        system_prompt="你是一个友好的助手，能记住用户说过的话。",
        checkpointer=MemorySaver(),
    )

    # 同一个 thread_id = 同一次会话，Agent 自动记住上下文
    config = {"configurable": {"thread_id": "demo-session-1"}}

    # 第一轮：告诉 Agent 我的名字
    result1 = agent.invoke(
        {"messages": [("user", "你好！我叫小明，我正在学习 AI。")]},
        config=config,
    )
    print("第 1 轮回复：", result1["messages"][-1].content)

    # 第二轮：Agent 记得我的名字（无需手动传递 history）
    result2 = agent.invoke(
        {"messages": [("user", "你还记得我叫什么名字吗？我在学什么？")]},
        config=config,
    )
    print("第 2 轮回复：", result2["messages"][-1].content)

    # 不同的 thread_id = 不同的会话，互不影响
    config_other = {"configurable": {"thread_id": "demo-session-2"}}
    result3 = agent.invoke(
        {"messages": [("user", "你知道我叫什么名字吗？")]},
        config=config_other,
    )
    print("\n不同 session 回复（不知道名字）：", result3["messages"][-1].content)


# =============================================================================
# Part 4 · 结构化输出 —— response_format 替代 PydanticOutputParser
# =============================================================================
# 在 Agent 中获取结构化输出的推荐方式：
#   · 方式 1：create_agent 的 response_format 参数（Agent 级别）
#   · 方式 2：ChatOpenAI.with_structured_output()（模型级别，无工具循环）
#
# 对比 One_Week.py：
#   旧写法：prompt | llm | PydanticOutputParser  → 需要 format_instructions
#   新写法：create_agent(response_format=...)   → Agent 自动处理
# =============================================================================

from pydantic import BaseModel, Field as PydanticField


class TechConcept(BaseModel):
    """技术概念学习卡片"""
    name: str = PydanticField(description="技术概念名称")
    definition: str = PydanticField(description="一句话定义")
    use_case: str = PydanticField(description="典型使用场景")


def demo_agent_structured_output() -> None:
    print("\n" + "=" * 60)
    print("Part 4 · Agent 结构化输出（response_format）")
    print("=" * 60)

    # ── 方式 1：Agent + response_format ──
    # Agent 会在执行完所有工具调用后，以结构化格式返回结果
    agent = create_agent(
        model=f"openai:{get_model()}",
        tools=[search_web],
        system_prompt="你是一个技术教育专家，擅长用简洁清晰的语言解释复杂概念。",
        response_format=TechConcept,
    )

    result = agent.invoke({
        "messages": [("user", "请为我生成「自注意力机制」的学习卡片")]
    })

    # 结构化结果在 structured_response 中
    if "structured_response" in result:
        concept: TechConcept = result["structured_response"]
        print("结构化输出 →")
        print(f"  name       : {concept.name}")
        print(f"  definition : {concept.definition}")
        print(f"  use_case   : {concept.use_case}")
    else:
        # 某些情况下可能走普通消息路径
        print("文本回复：", result["messages"][-1].content)

    # ── 方式 2：纯 LLM + with_structured_output（不需要 Agent 循环时）──
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model=get_model(), temperature=0)
    structured_llm = llm.with_structured_output(TechConcept)

    concept2: TechConcept = structured_llm.invoke("解释技术概念：Transformer 注意力机制")
    print(f"\nwith_structured_output 结果 →")
    print(f"  name       : {concept2.name}")
    print(f"  definition : {concept2.definition}")
    print(f"  use_case   : {concept2.use_case}")


# =============================================================================
# Part 5 · 综合示例 —— 带 Tool + 记忆 + 结构化输出的完整 Agent
# =============================================================================
# 场景：技术概念学习助手
#   · 用户输入技术概念 → Agent 自动搜索补充信息
#   · Agent 生成结构化学习卡片
#   · 多轮对话有记忆
# =============================================================================


@tool
def lookup_tech_term(term: str) -> str:
    """查询技术术语的定义和相关信息。

    当需要了解某个技术概念的准确定义时使用。

    Args:
        term: 要查询的技术术语
    """
    knowledge = {
        "自注意力机制": "Self-Attention 是 Transformer 的核心机制，通过计算序列中每个元素与其他元素的相关性来捕获全局依赖关系。",
        "向量数据库": "Vector Database 专门用于存储和检索高维向量，是 RAG 系统的核心基础设施。",
        "RLHF": "Reinforcement Learning from Human Feedback（人类反馈强化学习），是训练 ChatGPT 等模型的关键技术。",
        "LoRA": "Low-Rank Adaptation 是一种参数高效的微调方法，通过低秩矩阵近似减少可训练参数量。",
    }
    return knowledge.get(term, f"未找到「{term}」的详细信息，请尝试其他术语。")


def demo_full_agent() -> None:
    print("\n" + "=" * 60)
    print("Part 5 · 综合示例：技术概念学习 Agent")
    print("=" * 60)

    agent = create_agent(
        model=f"openai:{get_model()}",
        tools=[lookup_tech_term, search_web],
        system_prompt=(
            "你是一个技术教育助手。当用户询问技术概念时：\n"
            "1. 先用 lookup_tech_term 查询准确定义\n"
            "2. 如需补充最新信息，使用 search_web\n"
            "3. 综合信息后给出清晰简洁的解释\n"
            "记住用户提过的问题和偏好。"
        ),
        checkpointer=MemorySaver(),
        response_format=TechConcept,
    )

    config = {"configurable": {"thread_id": "learning-session"}}

    concepts = ["自注意力机制", "向量数据库", "RLHF"]

    for concept_name in concepts:
        result = agent.invoke(
            {"messages": [("user", f"请为我生成「{concept_name}」的学习卡片")]},
            config=config,
        )

        # 渲染卡片
        if "structured_response" in result:
            tc: TechConcept = result["structured_response"]
            card = (
                f"\n┌─────────────────────────────────┐\n"
                f"│  📚 {tc.name:<28}│\n"
                f"├─────────────────────────────────┤\n"
                f"│ 定义：{tc.definition}\n"
                f"│ 场景：{tc.use_case}\n"
                f"└─────────────────────────────────┘"
            )
            print(card)
        else:
            print(f"\n[{concept_name}] 回复：", result["messages"][-1].content)

    # 验证记忆：Agent 应该记得之前问过的概念
    follow_up = agent.invoke(
        {"messages": [("user", "我刚才问了哪几个技术概念？")]},
        config=config,
    )
    print("\n记忆验证：", follow_up["messages"][-1].content)


# =============================================================================
# Part 6 · ChatOpenAI vs create_agent 速查对比
# =============================================================================
# ┌──────────────────┬──────────────────────────┬──────────────────────────┐
# │ 场景              │ ChatOpenAI（裸 LLM）      │ create_agent（Agent）     │
# ├──────────────────┼──────────────────────────┼──────────────────────────┤
# │ 单次问答          │ ✅ llm.invoke("...")      │ ✅ agent.invoke({...})    │
# │ 工具调用          │ ❌ 需手动循环             │ ✅ 自动循环               │
# │ 对话记忆          │ ❌ 需手动管理 history     │ ✅ checkpointer 自动管理  │
# │ 结构化输出        │ with_structured_output()  │ response_format 参数      │
# │ 流式输出          │ ✅ llm.stream()           │ ✅ agent.stream()         │
# │ LCEL 链式调用     │ ✅ prompt | llm | parser  │ ❌ Agent 自身是完整循环    │
# │ Human-in-the-loop │ ❌                        │ ✅ middleware              │
# │ 简单数据提取      │ ✅ 更轻量                 │ ⚠️ 杀鸡用牛刀             │
# └──────────────────┴──────────────────────────┴──────────────────────────┘
# =============================================================================


# =============================================================================
# 入口
# =============================================================================

if __name__ == "__main__":
    # 逐部分运行，注释掉不需要的部分即可
    demo_agent_basic()              # Part 1: Agent 基础
    demo_agent_with_tools()         # Part 2: Agent + 工具
    demo_agent_with_memory()        # Part 3: Agent + 记忆
    demo_agent_structured_output()  # Part 4: 结构化输出
    demo_full_agent()               # Part 5: 综合示例
