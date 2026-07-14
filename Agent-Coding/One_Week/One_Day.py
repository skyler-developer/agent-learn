"""
LangChain 核心概念学习模板
涵盖：LLM / Prompt Templates / Output Parsers / LCEL

运行前置条件：
  pip install langchain>=1.0 langchain-openai>=1.0 langchain-core>=1.0 pydantic python-dotenv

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
# Part 1 · LLM —— 大语言模型
# =============================================================================
# LangChain 将不同厂商的模型统一为两种接口：
#   · LLM        : 输入字符串 → 输出字符串（旧式接口）
#   · ChatModel  : 输入消息列表 → 输出 AIMessage（现代主流接口）
# 推荐始终使用 ChatModel，因为几乎所有现代模型都基于对话接口。
# =============================================================================

from langchain_openai import ChatOpenAI

def get_model()-> str:
    return os.getenv("RAG_AGENT_MODEL", "gpt-4o-mini")

def demo_llm() -> None:
    print("\n" + "=" * 60)
    print("Part 1 · LLM 基础调用")
    print("=" * 60)

    llm = ChatOpenAI(
        model=get_model(),
        temperature=0,          # 0 = 确定性输出，适合测试
        # base_url / api_key 会自动从环境变量读取
    )

    # invoke()：同步调用，返回 AIMessage
    response = llm.invoke("用一句话解释什么是向量数据库")
    print("AIMessage.content :", response.content)

    # stream()：流式输出，逐 token 打印
    print("\n流式输出：", end="")
    for chunk in llm.stream("用一句话解释什么是 RAG"):
        print(chunk.content, end="", flush=True)
    print()

    # batch()：批量并发调用，返回列表
    results = llm.batch([
        "什么是 Embedding？",
        "什么是 Tokenizer？",
    ])
    for i, r in enumerate(results, 1):
        print(f"batch[{i}]: {r.content}")


# =============================================================================
# Part 2 · Prompt Templates —— 提示模板
# =============================================================================
# 核心思想：把"固定结构"和"动态数据"分离
#   · PromptTemplate      : 纯文本占位符模板
#   · ChatPromptTemplate  : 多角色消息模板（最常用）
#   · MessagesPlaceholder : 插入完整消息列表（用于对话历史）
# =============================================================================

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
    PromptTemplate,
)
from langchain_core.messages import AIMessage, HumanMessage


def demo_prompt_templates() -> None:
    print("\n" + "=" * 60)
    print("Part 2 · Prompt Templates")
    print("=" * 60)

    # ── 2-A  PromptTemplate：最简单的文本模板 ──
    text_prompt = PromptTemplate.from_template(
        "请把以下内容翻译成{language}：\n{text}"
    )
    formatted = text_prompt.invoke({"language": "英文", "text": "今天天气真好"})
    print("PromptTemplate 格式化结果：\n", formatted.text)

    # ── 2-B  ChatPromptTemplate：多角色消息模板 ──
    chat_prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个专业的{domain}专家，回答要简洁准确。"),
        ("human", "{question}"),
    ])
    messages = chat_prompt.invoke({
        "domain": "机器学习",
        "question": "什么是过拟合？",
    })
    print("\nChatPromptTemplate 生成的消息列表：")
    for msg in messages.messages:
        print(f"  [{msg.type}] {msg.content}")

    # ── 2-C  MessagesPlaceholder：动态插入对话历史 ──
    history_prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个有记忆的 AI 助手。"),
        MessagesPlaceholder(variable_name="history"),   # 插入历史消息
        ("human", "{question}"),
    ])
    history_messages = history_prompt.invoke({
        "history": [
            HumanMessage("你好"),
            AIMessage("你好！有什么可以帮你的？"),
        ],
        "question": "你还记得我刚才说了什么吗？",
    })
    print("\nMessagesPlaceholder 生成的消息数量：", len(history_messages.messages))


# =============================================================================
# Part 3 · Output Parsers —— 输出解析器
# =============================================================================
# LLM 输出纯文本，Output Parser 负责将其结构化：
#   · StrOutputParser      : 直接提取 AIMessage.content 字符串（最常用）
#   · JsonOutputParser     : 解析 JSON 格式输出
#   · PydanticOutputParser : 解析为 Pydantic 模型（类型安全）
#   · CommaSeparatedListOutputParser : 解析逗号分隔的列表
# =============================================================================

from langchain_core.output_parsers import (
    JsonOutputParser,
    StrOutputParser,
    CommaSeparatedListOutputParser,
)
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field as PydanticField


# 定义期望的结构化输出
class TechConcept(BaseModel):
    name: str = PydanticField(description="技术概念名称")
    definition: str = PydanticField(description="一句话定义")
    use_case: str = PydanticField(description="典型使用场景")


def demo_output_parsers() -> None:
    print("\n" + "=" * 60)
    print("Part 3 · Output Parsers")
    print("=" * 60)

    llm = ChatOpenAI(model=get_model(), temperature=0)

    # ── 3-A  StrOutputParser：最简解析，提取字符串 ──
    str_parser = StrOutputParser()
    raw_response = llm.invoke("用一句话解释什么是神经网络")
    parsed_str = str_parser.invoke(raw_response)
    print("StrOutputParser 结果：", parsed_str)

    # ── 3-B  PydanticOutputParser：结构化解析 ──
    pydantic_parser = PydanticOutputParser(pydantic_object=TechConcept)

    # 解析器会自动生成"格式指令"，告诉 LLM 如何输出
    format_instructions = pydantic_parser.get_format_instructions()

    structured_prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个技术文档专家。请严格按照指定格式输出。"),
        ("human", "解释技术概念：{concept}\n\n{format_instructions}"),
    ])

    messages = structured_prompt.invoke({
        "concept": "Transformer 注意力机制",
        "format_instructions": format_instructions,
    })
    raw = llm.invoke(messages)
    concept: TechConcept = pydantic_parser.invoke(raw)
    print(f"\nPydanticOutputParser 解析结果：")
    print(f"  name       : {concept.name}")
    print(f"  definition : {concept.definition}")
    print(f"  use_case   : {concept.use_case}")

    # ── 3-C  CommaSeparatedListOutputParser ──
    list_parser = CommaSeparatedListOutputParser()
    list_prompt = ChatPromptTemplate.from_messages([
        ("human", "列举5个著名的深度学习框架，只列名称，用英文逗号分隔。"),
    ])
    list_chain = list_prompt | llm | list_parser
    frameworks: list[str] = list_chain.invoke({})
    print(f"\nCommaSeparatedListOutputParser 解析结果：{frameworks}")


# =============================================================================
# Part 4 · LCEL —— LangChain Expression Language
# =============================================================================
# LCEL 是 LangChain 的链式调用语法，核心是 Runnable 协议：
#   · 所有组件（LLM / Prompt / Parser / Tool）都实现了 Runnable 接口
#   · 用 | 运算符串联，数据从左向右流动
#   · 链本身也是 Runnable，可以嵌套组合
#
# Runnable 统一接口：
#   · .invoke(input)         → 同步调用
#   · .stream(input)         → 同步流式
#   · .batch([input, ...])   → 并发批量
#   · .ainvoke(input)        → 异步调用
#   · .astream(input)        → 异步流式
# =============================================================================

from langchain_core.runnables import RunnableLambda, RunnablePassthrough, RunnableParallel


def demo_lcel() -> None:
    print("\n" + "=" * 60)
    print("Part 4 · LCEL（LangChain Expression Language）")
    print("=" * 60)

    llm = ChatOpenAI(model=get_model(), temperature=0)

    # ── 4-A  最简单的链：prompt | llm | parser ──
    simple_prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个技术翻译专家。"),
        ("human", "把以下内容翻译成{language}：{text}"),
    ])
    simple_chain = simple_prompt | llm | StrOutputParser()

    result = simple_chain.invoke({"language": "英文", "text": "深度学习改变了世界"})
    print("简单链调用结果：", result)

    # ── 4-B  流式输出 ──
    print("\n流式输出（逐 token）：", end="")
    for chunk in simple_chain.stream({"language": "日文", "text": "你好世界"}):
        print(chunk, end="", flush=True)
    print()

    # ── 4-C  批量并发调用 ──
    batch_results = simple_chain.batch([
        {"language": "英文", "text": "人工智能"},
        {"language": "法文", "text": "机器学习"},
        {"language": "西班牙文", "text": "自然语言处理"},
    ])
    print("\n批量调用结果：")
    for r in batch_results:
        print(f"  · {r}")

    # ── 4-D  RunnableLambda：将任意函数包装为 Runnable ──
    def word_count(text: str) -> str:
        count = len(text.split())
        return f"{text}（共 {count} 个词）"

    augmented_chain = simple_chain | RunnableLambda(word_count)
    augmented_result = augmented_chain.invoke({"language": "英文", "text": "向量检索"})
    print("\nRunnableLambda 增强后：", augmented_result)

    # ── 4-E  RunnablePassthrough：透传原始输入（RAG 中常用）──
    # 场景：需要同时保留原始 query 和 LLM 输出
    passthrough_chain = RunnableParallel({
        "original_input": RunnablePassthrough(),    # 原样透传
        "llm_answer": simple_chain,                 # LLM 回答
    })
    passthrough_result = passthrough_chain.invoke({
        "language": "英文",
        "text": "大语言模型",
    })
    print("\nRunnablePassthrough 结果：")
    print("  original_input :", passthrough_result["original_input"])
    print("  llm_answer     :", passthrough_result["llm_answer"])

    # ── 4-F  RunnableParallel：并行执行多条链 ──
    # 场景：同一个输入，同时调用两个不同任务
    translate_prompt = ChatPromptTemplate.from_messages([
        ("human", "把「{concept}」翻译成英文，只输出英文名称。"),
    ])
    explain_prompt = ChatPromptTemplate.from_messages([
        ("human", "用一句话解释「{concept}」是什么。"),
    ])

    parallel_chain = RunnableParallel({
        "english_name": translate_prompt | llm | StrOutputParser(),
        "explanation": explain_prompt | llm | StrOutputParser(),
    })

    parallel_result = parallel_chain.invoke({"concept": "注意力机制"})
    print("\nRunnableParallel 并行结果：")
    print("  english_name :", parallel_result["english_name"])
    print("  explanation  :", parallel_result["explanation"])


# =============================================================================
# Part 5 · 综合示例 —— 将四个核心组件组合成一个完整 Pipeline
# =============================================================================
# 场景：用户输入一个技术概念 → 生成结构化的学习卡片
#
# 流程：
#   raw_input (str)
#     → prompt (加入 system 角色 + 格式要求)
#     → llm    (生成回答)
#     → parser (解析为 TechConcept 对象)
#     → format (格式化为学习卡片字符串)
# =============================================================================

def demo_full_pipeline() -> None:
    print("\n" + "=" * 60)
    print("Part 5 · 综合示例：结构化学习卡片生成器")
    print("=" * 60)

    llm = ChatOpenAI(model=get_model(), temperature=0.2)
    parser = PydanticOutputParser(pydantic_object=TechConcept)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "你是一个技术教育专家，擅长用简洁清晰的语言解释复杂概念。\n"
            "请严格按照以下 JSON 格式输出，不要有任何额外文字：\n"
            "{format_instructions}",
        ),
        ("human", "请为我生成「{concept}」的学习卡片。"),
    ]).partial(format_instructions=parser.get_format_instructions())
    # .partial() 预填充固定参数，调用时只需传 concept

    def render_card(concept: TechConcept) -> str:
        return (
            f"\n┌─────────────────────────────────┐\n"
            f"│  📚 {concept.name:<28}│\n"
            f"├─────────────────────────────────┤\n"
            f"│ 定义：{concept.definition}\n"
            f"│ 场景：{concept.use_case}\n"
            f"└─────────────────────────────────┘"
        )

    # 完整 Pipeline：prompt | llm | parser | render_card
    pipeline = prompt | llm | parser | RunnableLambda(render_card)

    concepts = ["自注意力机制", "向量数据库", "RLHF"]
    cards = pipeline.batch([{"concept": c} for c in concepts])

    for card in cards:
        print(card)


# =============================================================================
# 入口
# =============================================================================

if __name__ == "__main__":
    # 逐部分运行，注释掉不需要的部分即可
    demo_llm()
    demo_prompt_templates()
    demo_output_parsers()
    demo_lcel()
    demo_full_pipeline()
