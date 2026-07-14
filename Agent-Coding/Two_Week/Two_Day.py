"""
RAG 评估学习模板
涵盖：RAGAs / TruLens / 手动 LLM-as-a-Judge

运行前置条件：
  uv add ragas trulens trulens-providers-openai datasets pandas "setuptools<80" wrapt

环境变量（在 RAG-Agent-Coding/.env 文件中配置）：
  OPENAI_API_KEY=...
  OPENAI_BASE_URL=https://...           # Chat 模型代理地址
  OPENAI_EMBEDDING_API_BASE=https://...  # Embedding 模型代理地址
  RAG_AGENT_MODEL=...                    # Chat 模型名
  RAG_AGENT_EMBEDDING_MODEL=...          # Embedding 模型名

整体流程图：
  被评估对象：Naive RAG Pipeline（问题 → 检索 → 生成）

  评估方法：
    1. RAGAs     —— 离线批量评估四指标（Faithfulness / Answer Relevancy / Context Precision / Context Recall）
    2. TruLens   —— 全链路追踪 + RAG Triad（Groundedness / Context Relevance / Answer Relevance）
    3. 手动实现   —— 用 LangChain 手写 LLM-as-a-Judge，理解指标背后的原理

核心概念对照表：
  ┌─────────────────────────┬──────────────────────────┬────────────────────────┐
  │       RAGAs 指标         │     TruLens 三元组        │      手动实现            │
  ├─────────────────────────┼──────────────────────────┼────────────────────────┤
  │  Faithfulness（忠实度）   │  Groundedness（有据可依）  │  逐条声明验证            │
  │  Answer Relevancy（答案相关性）  │  Answer Relevance        │  直接评分               │
  │  Context Precision（上下文精确率） │  Context Relevance       │  直接评分               │
  │  Context Recall（上下文召回率） │  —                        │  —                     │
  └─────────────────────────┴──────────────────────────┴────────────────────────┘

⚠️ 兼容性说明：
  RAGAs 0.2.x 和 TruLens 1.4.x 与 langchain 1.x / langchain-community 0.4.x 存在
  兼容性问题（部分旧导入路径已被移除）。本文件开头通过 sys.modules shim 修复，
  无需修改第三方库源码。
"""

from __future__ import annotations

import os
import sys
import time
import types
import shutil
from pathlib import Path

# =============================================================================
# 兼容性修复：RAGAs + TruLens 与 langchain 1.x 的兼容问题
# =============================================================================
# 这些 shim 必须在导入 ragas / trulens 之前执行

# Fix 1: TruLens 需要 langchain.schema（langchain 1.x 中已移至 langchain_core.outputs）
_schema_mod = types.ModuleType("langchain.schema")
from langchain_core.outputs import Generation as _Generation, LLMResult as _LLMResult

_schema_mod.Generation = _Generation
_schema_mod.LLMResult = _LLMResult
sys.modules["langchain.schema"] = _schema_mod

# Fix 2: RAGAs 需要 langchain_community.chat_models.vertexai（langchain-community 0.4+ 已移除）
_vertexai_mod = types.ModuleType("langchain_community.chat_models.vertexai")


class _ChatVertexAI:  # stub，RAGAs 仅用于 isinstance 检查
    pass


_vertexai_mod.ChatVertexAI = _ChatVertexAI
sys.modules["langchain_community.chat_models.vertexai"] = _vertexai_mod

# Fix 3: RAGAs 还需要 langchain_community.llms.VertexAI
from langchain_community import llms as _llms_mod

if not hasattr(_llms_mod, "VertexAI"):

    class _VertexAI:  # stub
        pass

    _llms_mod.VertexAI = _VertexAI


# =============================================================================
# 加载环境变量
# =============================================================================

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_DIR / ".env")

KNOWLEDGE_DIR = PROJECT_DIR / "knowledge"
VECTOR_DB_DIR = PROJECT_DIR / ".rag" / "chroma_rag_eval"


# =============================================================================
# 辅助函数：获取模型配置（与 One_Week / Two_Week 保持一致）
# =============================================================================


def get_model() -> str:
    return os.getenv("RAG_AGENT_MODEL", "gpt-4o-mini")


def get_embedding_model() -> str:
    return os.getenv("RAG_AGENT_EMBEDDING_MODEL", "text-embedding-3-small")


def _strip_endpoint(url: str | None, suffix: str) -> str | None:
    """去掉 URL 末尾的 /embeddings 或 /chat/completions 后缀。"""
    if url is None:
        return None
    suffix = suffix if suffix.startswith("/") else f"/{suffix}"
    if url.endswith(suffix):
        return url[: -len(suffix)]
    return url


from langchain_openai import ChatOpenAI, OpenAIEmbeddings


def get_llm(temperature: float = 0) -> ChatOpenAI:
    return ChatOpenAI(model=get_model(), temperature=temperature)


def get_embeddings() -> OpenAIEmbeddings:
    """创建 Embedding 模型实例（适配讯飞代理接口）"""
    kwargs: dict[str, object] = {
        "model": get_embedding_model(),
        "check_embedding_ctx_length": False,
    }
    embedding_base_url = _strip_endpoint(
        os.getenv("OPENAI_EMBEDDING_API_BASE"), "/embeddings"
    )
    if embedding_base_url:
        kwargs["base_url"] = embedding_base_url
    embedding_api_key = (
        os.getenv("OPENAI_EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY")
    )
    if embedding_api_key:
        kwargs["api_key"] = embedding_api_key
    return OpenAIEmbeddings(**kwargs)


# =============================================================================
# Part 0 · 构建被评估的 RAG Pipeline + 收集评估数据
# =============================================================================
# 这是一个最简单的 Naive RAG：问题 → 向量检索 → 拼 Prompt → LLM 生成
# 后续三个评估方法（RAGAs / TruLens / 手动）都评估这个 Pipeline 的质量

from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

KNOWLEDGE_FILE = KNOWLEDGE_DIR / "rag_eval_notes.txt"

# 评估数据集：预先准备的问题和标准答案（ground truth）
# ground_truth 用于 RAGAs 的 Context Recall 指标
EVAL_QUESTIONS = [
    "RAG 的核心流程包括哪些步骤？",
    "Hybrid Search 解决了什么问题？",
    "Re-ranking 为什么比向量检索更精确？",
    "ERR_5024 表示什么错误？",
]

EVAL_GROUND_TRUTHS = [
    "RAG 的核心流程包括文档加载、切分、向量化、存储、检索、生成六个步骤。",
    "Hybrid Search 解决了纯向量检索对专有名词、错误代码等精确匹配不敏感的问题。",
    "Re-ranking 使用 Cross-Encoder 模型，能捕捉问题和文档之间的交互信息，精度比 Bi-Encoder 更高。",
    "ERR_5024 表示网络连接超时，通常需要检查代理设置和防火墙规则。",
]


def build_knowledge_base() -> tuple[Chroma, list[Document]]:
    """准备知识文件 + 切分 + 入库，返回 (向量库, chunks 列表)。"""
    KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
    KNOWLEDGE_FILE.write_text(
        "RAG（检索增强生成）的核心流程包括文档加载、切分、向量化、存储、检索、生成六个步骤。\n\n"
        "Query Transformation（查询转换）是指在检索前对用户问题进行改写、扩展或抽象化，"
        "以提升检索效果。常见方法包括 Multi-Query、HyDE 和 Step-Back Prompting。\n\n"
        "Hybrid Search（混合检索）结合了向量检索（语义相似度）和关键词检索（如 BM25 算法），"
        "解决纯向量检索对专有名词、错误代码等精确匹配不敏感的问题。\n\n"
        "Re-ranking（重排序）使用 Cross-Encoder 模型对第一轮召回的候选文档进行精细排序，"
        "因为 Cross-Encoder 能捕捉问题和文档之间的交互信息，精度比 Bi-Encoder 更高，"
        "但计算成本也更高，所以只用于对少量候选结果精排。\n\n"
        "错误代码 ERR_5024 表示网络连接超时，通常需要检查代理设置和防火墙规则。\n\n"
        "BM25 是一种基于词频统计的关键词检索算法，是 TF-IDF 的改进版本，"
        "对精确关键词匹配（如产品型号、错误代码、专有名词）非常有效。\n\n"
        "RRF（Reciprocal Rank Fusion，倒数排名融合）用于合并多路检索结果，"
        "按照每个文档在各自排名列表中的名次进行加权融合，而不是直接比较分数。\n",
        encoding="utf-8",
    )

    docs = TextLoader(str(KNOWLEDGE_FILE), autodetect_encoding=True).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=120, chunk_overlap=20)
    chunks = splitter.split_documents(docs)

    if VECTOR_DB_DIR.exists():
        shutil.rmtree(VECTOR_DB_DIR)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=str(VECTOR_DB_DIR),
        collection_name="rag_eval_demo",
    )
    print(f"知识库构建完成：{len(chunks)} 个 chunk")
    return vectorstore, chunks


class SimpleRAG:
    """被评估的 RAG Pipeline：retrieve + generate。"""

    def __init__(self, vectorstore: Chroma):
        self.retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        self.llm = get_llm()
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "请仅根据以下上下文回答问题：\n{context}"),
            ("human", "{question}"),
        ])

    def retrieve(self, question: str) -> list[Document]:
        """向量检索，返回 Document 列表。"""
        return self.retriever.invoke(question)

    def generate(self, question: str, documents: list[Document]) -> str:
        """基于检索结果生成回答。"""
        context = "\n\n".join(d.page_content for d in documents)
        chain = self.prompt | self.llm | StrOutputParser()
        return chain.invoke({"context": context, "question": question})

    def ask(self, question: str) -> tuple[str, list[str]]:
        """完整 RAG 流程，返回 (答案, 上下文文本列表)。"""
        docs = self.retrieve(question)
        answer = self.generate(question, docs)
        return answer, [d.page_content for d in docs]


def demo_rag_pipeline() -> tuple[SimpleRAG, list[dict]]:
    """运行 RAG Pipeline，收集评估数据。"""
    print("\n" + "=" * 60)
    print("Part 0 · 构建 RAG Pipeline + 收集评估数据")
    print("=" * 60)

    vectorstore, _ = build_knowledge_base()
    rag = SimpleRAG(vectorstore)

    eval_data: list[dict] = []
    for q, gt in zip(EVAL_QUESTIONS, EVAL_GROUND_TRUTHS):
        answer, contexts = rag.ask(q)
        eval_data.append(
            {
                "question": q,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": gt,
            }
        )
        print(f"\n问题：{q}")
        print(f"  回答：{answer[:80]}...\n")
        print("\n".join(contexts))
        print(f"  检索到 {len(contexts)} 个上下文片段")

    return rag, eval_data


# =============================================================================
# Part 1 · RAGAs —— 离线批评估
# =============================================================================
# RAGAs 核心四指标：
#   · Faithfulness（忠实度）         —— 答案是否忠于上下文，有没有幻觉
#   · Answer Relevancy（答案相关性）  —— 答案是否切题回答了问题
#   · Context Precision（上下文精确率）—— 检索到的上下文有多少是真正相关的
#   · LLMContextRecall（上下文召回率）—— 检索到的上下文是否覆盖了标准答案的信息
#
# 特点：无需 ground truth 即可运行（除 Context Recall 外）
#       纯粹的离线批评估工具，输入 dataset，输出指标分数

from datasets import Dataset as HFDataset


def demo_ragas(eval_data: list[dict]) -> None:
    print("\n" + "=" * 60)
    print("Part 1 · RAGAs 离线批评估")
    print("=" * 60)

    from ragas import evaluate
    from ragas.metrics import (
        Faithfulness,
        AnswerRelevancy,
        ContextPrecision,
        LLMContextRecall,
    )
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.run_config import RunConfig

    # ── 1-A 构建 RAGAs 评估数据集 ──
    # RAGAs 要求的字段：question / answer / contexts / ground_truth
    # contexts 是 list[list[str]]：每个样本有一个上下文字符串列表
    dataset = HFDataset.from_dict(
        {
            "question": [d["question"] for d in eval_data],
            "answer": [d["answer"] for d in eval_data],
            "contexts": [d["contexts"] for d in eval_data],
            "ground_truth": [d["ground_truth"] for d in eval_data],
        }
    )
    print(f"评估数据集：{len(dataset)} 条")

    # ── 1-B 配置评估用 LLM 和 Embeddings ──
    # RAGAs 内部用 LLM-as-a-Judge 来打分，所以需要传入一个 LLM
    # LangchainLLMWrapper 把 LangChain 的 ChatOpenAI 包装成 RAGAs 能用的格式
    evaluator_llm = LangchainLLMWrapper(get_llm())
    evaluator_embeddings = LangchainEmbeddingsWrapper(get_embeddings())

    # ── 1-C 运行评估 ──
    # RunConfig 控制并发行为：
    #   max_workers —— 并发线程数，默认 16，对讯飞等限流严格的 API 会导致 500 错误
    #   max_retries —— 单次调用失败后的重试次数
    #   max_wait    —— 重试间隔最大等待秒数
    # 这里把 max_workers 降到 1（串行），配合 max_retries 重试，避免触发限流
    run_config = RunConfig(max_workers=1, max_retries=3, max_wait=30)

    print("正在评估（LLM-as-a-Judge，串行模式，可能需要 1-2 分钟）...")
    result = evaluate(
        dataset=dataset,
        metrics=[
            Faithfulness(),       # 答案是否忠于上下文
            AnswerRelevancy(),    # 答案是否切题
            ContextPrecision(),   # 检索精确率
            LLMContextRecall(),   # 检索召回率（需要 ground_truth）
        ],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        show_progress=True,
        run_config=run_config,
    )

    # ── 1-D 展示结果 ──
    # 打印 result 会显示各指标的平均值
    print("\n--- RAGAs 评估结果（平均值）---")
    print(result)

    # to_pandas() 返回逐条详细结果
    print("\n--- 逐条详细结果 ---")
    df = result.to_pandas()
    metric_cols = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]
    # RAGAs 0.2.x 会把输入列重命名：question→user_input, answer→response,
    # contexts→retrieved_contexts, ground_truth→reference
    question_col = "user_input" if "user_input" in df.columns else "question"
    for _, row in df.iterrows():
        print(f"\n问题：{row[question_col][:40]}...")
        for col in metric_cols:
            if col in df.columns:
                val = row[col]
                if isinstance(val, (int, float)):
                    print(f"  {col:25s}: {val:.4f}")
                else:
                    print(f"  {col:25s}: {val}")


# =============================================================================
# Part 2 · TruLens —— 全链路追踪 + RAG Triad
# =============================================================================
# TruLens 的核心是 RAG Triad（三元组）：
#
#         Query(问题)
#         /        \
#  ① Context     ② Answer
#  Relevance     Relevance
#     \          /
#      \        /
#     Context —— Response
#     ③ Groundedness
#
# 与 RAGAs 的关键区别：
#   · RAGAs 是离线批评估 → TruLens 是全链路追踪 + 实时监控
#   · RAGAs 只给分数     → TruLens 能下钻到每一步的输入输出（Tracing）
#   · TruLens 有 Dashboard 可视化界面
#
# @instrument 装饰器：让 TruLens 追踪方法的输入输出，形成调用链路
# Feedback：定义反馈函数，用 LLM-as-a-Judge 对调用链路中的数据打分
# Select：指定 Feedback 函数的输入来自调用链路的哪一步


def demo_trulens(vectorstore: Chroma) -> None:
    print("\n" + "=" * 60)
    print("Part 2 · TruLens 全链路追踪 + RAG Triad")
    print("=" * 60)

    from trulens.core import TruSession, Feedback, Select
    from trulens.providers.openai import OpenAI
    from trulens.apps.app import TruApp, instrument

    # ── 2-A 初始化 TruLens Session ──
    session = TruSession()
    session.reset_database()

    # ── 2-B 配置 OpenAI Provider（用于 LLM-as-a-Judge）──
    # TruLens 的 OpenAI Provider 直接使用 openai 库，读取环境变量
    # model_engine 指定评估用模型（使用项目配置的模型）
    provider = OpenAI(model_engine=get_model())

    # ── 2-C 定义 RAG Triad 反馈函数 ──
    # 每个 Feedback 指定一个 LLM 评判函数 + 从调用链路中选取输入

    # ① Context Relevance: question → context（检索到的上下文是否与问题相关）
    #    on_input() → 选取 main() 的输入（question）
    #    on(Select.RecordCalls.retrieve.rets) → 选取 retrieve() 的返回值（context）
    f_context_relevance = Feedback(
        provider.context_relevance, name="Context Relevance"
    ).on_input().on(Select.RecordCalls.retrieve.rets)

    # ② Groundedness: context → response（答案是否有据可依，防幻觉）
    #    on(Select.RecordCalls.retrieve.rets) → 选取 retrieve() 的返回值（source = context）
    #    on_output() → 选取 main() 的输出（statement = response）
    f_groundedness = Feedback(
        provider.groundedness_measure_with_cot_reasons, name="Groundedness"
    ).on(Select.RecordCalls.retrieve.rets).on_output()

    # ③ Answer Relevance: question → response（答案是否切题）
    #    on_input() → 选取 main() 的输入（prompt = question）
    #    on_output() → 选取 main() 的输出（response = answer）
    f_answer_relevance = Feedback(
        provider.relevance, name="Answer Relevance"
    ).on_input().on_output()

    # ── 2-D 用 @instrument 装饰 RAG 方法，让 TruLens 追踪每一步 ──
    # trulens.apps.app.instrument 是旧式装饰器（直接 @instrument，无需括号）
    # 兼容 Select.RecordCalls.xxx 选择器
    class TrackedRAG:
        """被 TruLens 追踪的 RAG App。

        注意：retrieve 返回 str（拼接后的上下文），而非 list[Document]，
        因为 TruLens 的 feedback 函数期望 context 参数是字符串。
        """

        def __init__(self, vectorstore: Chroma):
            self.retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
            self.llm = get_llm()
            self.prompt = ChatPromptTemplate.from_messages([
                ("system", "请仅根据以下上下文回答问题：\n{context}"),
                ("human", "{question}"),
            ])

        @instrument
        def retrieve(self, query: str) -> str:
            """检索并返回拼接后的上下文文本。"""
            docs = self.retriever.invoke(query)
            return "\n\n".join(d.page_content for d in docs)

        @instrument
        def generate(self, query: str, context: str) -> str:
            """基于上下文生成回答。"""
            chain = self.prompt | self.llm | StrOutputParser()
            return chain.invoke({"context": context, "question": query})

        @instrument
        def main(self, query: str) -> str:
            """RAG 主流程：retrieve → generate。"""
            context = self.retrieve(query)
            return self.generate(query, context)

    # ── 2-E 创建 TruApp ──
    tracked_rag = TrackedRAG(vectorstore)
    tru_app = TruApp(
        tracked_rag,
        app_name="RAG Eval Demo",
        app_version="v1",
        main_method=TrackedRAG.main,
        feedbacks=[f_context_relevance, f_groundedness, f_answer_relevance],
    )

    # ── 2-F 运行查询，TruLens 自动记录 + 评估 ──
    # TruLens 1.4.x：with tru_app 作为上下文管理器记录，但方法调用在原始 app 上
    print("运行查询并记录（TruLens 会自动调用 LLM 打分）...")
    for q in EVAL_QUESTIONS:
        with tru_app as recording:
            result = tracked_rag.main(q)
        print(f"\n问题：{q}")
        print(f"  回答：{result[:80]}...")

    # ── 2-G 查看结果 ──
    # 注意：反馈是异步计算的，可能需要等待片刻
    print("\n--- TruLens 评估结果 ---")
    try:
        import time

        time.sleep(3)  # 等待异步反馈计算完成
        records, feedback = session.get_records_and_feedback()
        # records 是 DataFrame，不能用 if records: 判断（会触发 ValueError）
        if len(records) > 0:
            print(f"记录数：{len(records)}")
            print(f"反馈指标：{feedback}")

            df = records  # get_records_and_feedback 已返回 DataFrame
            # 显示每条记录的输入和输出
            display_cols = [c for c in ["input", "output", "record_id"] if c in df.columns]
            if display_cols:
                for _, row in df.iterrows():
                    inp = str(row.get("input", ""))[:50]
                    out = str(row.get("output", ""))[:50]
                    print(f"  输入: {inp}...  输出: {out}...")
        else:
            print("（暂无记录，反馈可能仍在异步计算中）")
    except Exception as e:
        print(f"获取记录时出错：{e}")

    print("\n💡 提示：运行 session.start_dashboard() 可启动可视化界面")
    print("   在浏览器中查看每次调用的三元组分数、token 消耗、完整调用链路")


# =============================================================================
# Part 3 · 手动 LLM-as-a-Judge —— 理解指标原理
# =============================================================================
# RAGAs 和 TruLens 都用 LLM-as-a-Judge 来打分，但它们封装了内部逻辑。
# 本节手动实现三个核心指标，帮助理解指标背后的原理：
#
#   1. Faithfulness（忠实度）
#      原理：提取答案中的事实性声明 → 逐条验证是否被上下文支持 → 比例 = 忠实度
#      这是 RAGAs Faithfulness 和 TruLens Groundedness 的核心思路
#
#   2. Answer Relevancy（答案相关性）
#      原理：让 LLM 直接评估答案与问题的相关性，输出 0-1 分数
#
#   3. Context Relevance（上下文相关性）
#      原理：让 LLM 直接评估上下文与问题的相关性，输出 0-1 分数

from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser


class ClaimExtraction(BaseModel):
    """从答案中提取的声明列表。"""

    claims: list[str] = Field(description="从答案中提取的事实性声明列表")


class ClaimVerification(BaseModel):
    """单条声明的验证结果。"""

    is_supported: bool = Field(description="该声明是否被上下文支持")
    reason: str = Field(description="判断理由")


class RelevanceScore(BaseModel):
    """相关性评分。"""

    score: float = Field(description="相关性分数，0.0 到 1.0")
    reason: str = Field(description="评分理由")


def _invoke_with_retry(chain, chain_input: dict, max_retries: int = 3, delay: float = 5.0):
    """带重试的 chain.invoke 调用。

    讯飞等第三方 API 可能偶发 500 错误（如 EngineInternalError:1105
    "The system is busy"），重试可以缓解。
    """
    last_error = None
    for attempt in range(max_retries):
        try:
            return chain.invoke(chain_input)
        except Exception as e:
            last_error = e
            if attempt < max_retries - 1:
                print(f"    ⚠️ API 调用失败（第 {attempt + 1} 次），{delay}秒后重试..."
                      f"错误: {str(e)[:120]}")
                time.sleep(delay)
            else:
                print(f"    ❌ API 调用失败，已达最大重试次数 ({max_retries})")
    raise last_error


def manual_faithfulness(
    answer: str, contexts: list[str], llm: ChatOpenAI
) -> tuple[float, list[dict]]:
    """手动实现 Faithfulness：提取声明 → 逐条验证 → 计算比例。

    Returns:
        (忠实度分数, 每条声明的验证详情)
    """
    context_text = "\n\n".join(contexts)

    # Step 1: 从答案中提取事实性声明
    extract_parser = PydanticOutputParser(pydantic_object=ClaimExtraction)
    extract_prompt = ChatPromptTemplate.from_messages([
        ("system", "从以下答案中提取所有事实性声明。{format_instructions}"),
        ("human", "答案：{answer}"),
    ]).partial(format_instructions=extract_parser.get_format_instructions())

    extraction = _invoke_with_retry(extract_prompt | llm | extract_parser, {"answer": answer})
    claims = extraction.claims

    if not claims:
        return 1.0, []

    # Step 2: 逐条验证声明是否被上下文支持
    verify_parser = PydanticOutputParser(pydantic_object=ClaimVerification)
    verify_prompt = ChatPromptTemplate.from_messages([
        ("system", "判断以下声明是否被上下文支持。{format_instructions}"),
        ("human", "上下文：{context}\n\n声明：{claim}"),
    ]).partial(format_instructions=verify_parser.get_format_instructions())

    details: list[dict] = []
    supported = 0
    verify_chain = verify_prompt | llm | verify_parser
    for claim in claims:
        result = _invoke_with_retry(
            verify_chain, {"context": context_text, "claim": claim}
        )
        details.append({"claim": claim, "supported": result.is_supported, "reason": result.reason})
        if result.is_supported:
            supported += 1

    # Step 3: 忠实度 = 被支持的声明数 / 总声明数
    return supported / len(claims), details


def manual_answer_relevancy(question: str, answer: str, llm: ChatOpenAI) -> float:
    """手动实现 Answer Relevancy：让 LLM 直接评分。"""
    parser = PydanticOutputParser(pydantic_object=RelevanceScore)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "请评估以下答案对问题的相关性。分数范围 0.0-1.0，"
            "1.0 表示完全切题，0.0 表示完全无关。{format_instructions}",
        ),
        ("human", "问题：{question}\n\n答案：{answer}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    result = _invoke_with_retry(
        prompt | llm | parser, {"question": question, "answer": answer}
    )
    return result.score


def manual_context_relevance(question: str, contexts: list[str], llm: ChatOpenAI) -> float:
    """手动实现 Context Relevance：让 LLM 直接评分。"""
    context_text = "\n\n".join(contexts)
    parser = PydanticOutputParser(pydantic_object=RelevanceScore)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "请评估以下检索到的上下文与问题的相关性。分数范围 0.0-1.0，"
            "1.0 表示高度相关，0.0 表示完全无关。{format_instructions}",
        ),
        ("human", "问题：{question}\n\n上下文：{context}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    result = _invoke_with_retry(
        prompt | llm | parser, {"question": question, "context": context_text}
    )
    return result.score


def demo_manual_eval(eval_data: list[dict]) -> None:
    print("\n" + "=" * 60)
    print("Part 3 · 手动 LLM-as-a-Judge（理解指标原理）")
    print("=" * 60)

    llm = get_llm()

    for d in eval_data:
        print(f"\n问题：{d['question']}")

        # 手动 Faithfulness：提取声明 → 逐条验证
        faith, details = manual_faithfulness(d["answer"], d["contexts"], llm)
        print(f"  Faithfulness（忠实度）        : {faith:.2f}")
        for detail in details:
            tag = "✓" if detail["supported"] else "✗"
            print(f"    {tag} {detail['claim'][:50]}...")

        # 手动 Answer Relevancy：直接评分
        ans_rel = manual_answer_relevancy(d["question"], d["answer"], llm)
        print(f"  Answer Relevancy（答案相关性） : {ans_rel:.2f}")

        # 手动 Context Relevance：直接评分
        ctx_rel = manual_context_relevance(d["question"], d["contexts"], llm)
        print(f"  Context Relevance（上下文相关性）: {ctx_rel:.2f}")

    print("\n💡 对比总结：")
    print("  RAGAs Faithfulness     ≈ 手动 manual_faithfulness（提取声明 + 逐条验证）")
    print("  TruLens Groundedness   ≈ 手动 manual_faithfulness（原理相同，防幻觉）")
    print("  RAGAs Answer Relevancy ≈ TruLens Answer Relevance ≈ 手动 manual_answer_relevancy")
    print("  RAGAs Context Precision≈ TruLens Context Relevance ≈ 手动 manual_context_relevance")
    print()
    print("  核心原理都是 LLM-as-a-Judge：用另一个 LLM 来评判 RAG 系统的表现")


# =============================================================================
# 入口
# =============================================================================

if __name__ == "__main__":
    # Part 0: 构建 RAG Pipeline + 收集评估数据
    rag, eval_data = demo_rag_pipeline()

    # Part 1: RAGAs 离线批评估（四指标）
    demo_ragas(eval_data)

    # Part 2: TruLens 全链路追踪 + RAG Triad
    # 重新加载向量库（避免 Part 1 中可能的连接问题）
    vectorstore = Chroma(
        persist_directory=str(VECTOR_DB_DIR),
        embedding_function=get_embeddings(),
        collection_name="rag_eval_demo",
    )
    demo_trulens(vectorstore)

    # Part 3: 手动 LLM-as-a-Judge（理解指标原理）
    demo_manual_eval(eval_data)
