"""
Advanced RAG 技术学习模板
涵盖：Query Transformation / Hybrid Search / Re-ranking

运行前置条件：
  uv add rank_bm25   # BM25 关键词检索需要

环境变量（在 RAG-Agent-Coding/.env 文件中配置）：
  OPENAI_API_KEY=...
  OPENAI_BASE_URL=https://...           # Chat 模型代理地址
  OPENAI_EMBEDDING_API_BASE=https://...  # Embedding 模型代理地址
  RAG_AGENT_MODEL=...                    # Chat 模型名
  RAG_AGENT_EMBEDDING_MODEL=...          # Embedding 模型名

整体流程图：
  Naive RAG:    问题 → 向量化 → 检索 → 拼 prompt

  Advanced RAG: 问题 → [Query Transformation] → 检索(→[Hybrid Search]) → [Re-ranking] → 拼 prompt
                          ↑ 改进"问什么"              ↑ 改进"怎么找"          ↑ 改进"选哪些"
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from dotenv import load_dotenv

# ── 加载环境变量 ──────────────────────────────────────────────────────────────
# .env 在上上级目录 RAG-Agent-Coding/ 下
PROJECT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_DIR / ".env")

# ── 工作目录：复用 One_Week/Two_Day.py 建立的知识文件和向量库 ──────────────────
KNOWLEDGE_DIR = PROJECT_DIR / "knowledge"
VECTOR_DB_DIR = PROJECT_DIR / ".rag" / "chroma_advanced_rag"


# =============================================================================
# 辅助函数：获取模型配置（与 One_Week 保持一致）
# =============================================================================

def get_model() -> str:
    return os.getenv("RAG_AGENT_MODEL", "gpt-4o-mini")


def get_embedding_model() -> str:
    return os.getenv("RAG_AGENT_EMBEDDING_MODEL", "text-embedding-3-small")


def _strip_endpoint(url: str | None, suffix: str) -> str | None:
    """去掉 URL 末尾的 /embeddings 或 /chat/completions 后缀。
    OpenAI SDK 会自动拼接这些后缀，所以 base_url 不能包含它们。"""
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
    embedding_api_key = os.getenv("OPENAI_EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY")
    if embedding_api_key:
        kwargs["api_key"] = embedding_api_key
    return OpenAIEmbeddings(**kwargs)


# =============================================================================
# 准备工作：构建一个稍微丰富一点的知识库，便于观察 Advanced RAG 的效果
# =============================================================================

from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

KNOWLEDGE_FILE = KNOWLEDGE_DIR / "advanced_rag_notes.txt"


def build_knowledge_base() -> Chroma:
    """准备知识文件 + 切分 + 入库，返回向量库对象。"""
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
        collection_name="advanced_rag_demo",
    )
    print(f"知识库构建完成：{len(chunks)} 个 chunk，持久化到 {VECTOR_DB_DIR}")
    return vectorstore


# =============================================================================
# Part 1 · Query Transformation —— 查询转换
# =============================================================================
# 解决的问题：用户原始问题往往措辞模糊，或一个问题背后涉及多个方面，
#             直接拿原始问题去向量化检索效果不佳。
#
# 三种常见技术：
#   1-A Multi-Query   —— 从多个角度生成变体问题，分别检索后合并去重
#   1-B HyDE           —— 先让 LLM 生成一个"假设性答案"，再用这个答案去检索
#   1-C Step-Back      —— 把具体问题抽象为更通用的背景问题，先获取背景知识
# =============================================================================

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


def demo_query_transformation(vectorstore: Chroma) -> None:
    print("\n" + "=" * 60)
    print("Part 1 · Query Transformation")
    print("=" * 60)

    llm = get_llm()
    base_retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
    original_question = "Hybrid Search 解决了什么问题？"

    # ── 1-A Multi-Query：生成多个变体问题，分别检索后去重合并 ──
    multi_query_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "你是一个搜索优化专家。请针对用户的问题，从不同角度生成 3 个语义相近但表述不同的"
         "查询问题，帮助提升检索召回率。每行一个问题，不要编号，不要多余说明。"),
        ("human", "{question}"),
    ])
    multi_query_chain = multi_query_prompt | llm | StrOutputParser()

    variants_text = multi_query_chain.invoke({"question": original_question})
    variants = [line.strip() for line in variants_text.split("\n") if line.strip()]
    print(f"原始问题：{original_question}")
    print(f"生成的变体问题：")
    for v in variants:
        print(f"  · {v}")

    # 分别检索每个变体问题，合并去重（按 page_content 去重）
    seen: set[str] = set()
    merged_docs: list[Document] = []
    for q in [original_question, *variants]:
        for doc in base_retriever.invoke(q):
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                merged_docs.append(doc)
    print(f"\nMulti-Query 合并去重后共 {len(merged_docs)} 个 chunk：")
    for doc in merged_docs:
        print(f"  · {doc.page_content[:50]}...")

    # ── 1-B HyDE：先生成假设性答案，再用假设答案去检索 ──
    print("\n--- HyDE (Hypothetical Document Embeddings) ---")
    hyde_prompt = ChatPromptTemplate.from_messages([
        ("system", "请针对用户问题，写一段简短的、假设性的答案（即使你不确定是否准确），"
                    "这段答案将用于检索，不需要严谨，重点是措辞要接近真实文档。"),
        ("human", "{question}"),
    ])
    hyde_chain = hyde_prompt | llm | StrOutputParser()

    hypothetical_answer = hyde_chain.invoke({"question": original_question})
    print(f"生成的假设性答案：{hypothetical_answer}")

    # 注意：这里用"假设答案"而不是"原始问题"去检索
    hyde_docs = base_retriever.invoke(hypothetical_answer)
    print(f"用假设答案检索到的 chunk：")
    for doc in hyde_docs:
        print(f"  · {doc.page_content[:50]}...")

    # ── 1-C Step-Back Prompting：抽象化为更通用的背景问题 ──
    print("\n--- Step-Back Prompting ---")
    step_back_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "你是一个专家，擅长把具体问题转化为更通用、更抽象的背景问题，\n"
         "这个抽象问题应该有助于回答原始的具体问题。只输出抽象问题本身。"),
        ("human", "具体问题：{question}\n请生成对应的抽象背景问题："),
    ])
    step_back_chain = step_back_prompt | llm | StrOutputParser()

    step_back_question = step_back_chain.invoke({"question": original_question})
    print(f"具体问题：{original_question}")
    print(f"抽象背景问题：{step_back_question}")

    background_docs = base_retriever.invoke(step_back_question)
    detail_docs = base_retriever.invoke(original_question)
    print(f"背景知识 chunk 数：{len(background_docs)}，具体细节 chunk 数：{len(detail_docs)}")


# =============================================================================
# Part 2 · Hybrid Search —— 混合检索（向量检索 + BM25 关键词检索）
# =============================================================================
# 解决的问题：纯向量检索对专有名词、错误代码、精确编号等不敏感。
#
# BM25Retriever  —— 基于词频统计的关键词检索（类似升级版 TF-IDF）
# EnsembleRetriever —— 用 RRF（倒数排名融合）合并多路检索结果
# =============================================================================

from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers.ensemble import EnsembleRetriever


def demo_hybrid_search(vectorstore: Chroma, chunks: list[Document]) -> EnsembleRetriever:
    print("\n" + "=" * 60)
    print("Part 2 · Hybrid Search（向量检索 + BM25 关键词检索）")
    print("=" * 60)

    # ── 2-A 纯向量检索：对精确编号不敏感的例子 ──
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    query = "ERR_5024 是什么意思？"

    print(f"查询：{query}")
    print("\n--- 纯向量检索结果 ---")
    vector_results = vector_retriever.invoke(query)
    for doc in vector_results:
        print(f"  · {doc.page_content[:60]}...")

    # ── 2-B BM25 关键词检索：对精确编号敏感 ──
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 3

    print("\n--- 纯 BM25 关键词检索结果 ---")
    bm25_results = bm25_retriever.invoke(query)
    for doc in bm25_results:
        print(f"  · {doc.page_content[:60]}...")

    # ── 2-C EnsembleRetriever：按权重融合两路检索结果（RRF 算法）──
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.5, 0.5],   # 关键词检索和向量检索各占一半权重
    )

    print("\n--- 混合检索（Hybrid Search）结果 ---")
    hybrid_results = ensemble_retriever.invoke(query)
    for doc in hybrid_results:
        print(f"  · {doc.page_content[:60]}...")

    print("\n结论：混合检索能同时兼顾语义相关性和精确关键词匹配")
    return ensemble_retriever


# =============================================================================
# Part 3 · Re-ranking —— 重排序
# =============================================================================
# 解决的问题：第一轮检索（向量/混合）为了速度，用较粗糙的相似度计算，
#             召回的候选集精度不够高，需要更精细的模型二次排序。
#
# 两阶段检索：
#   第一阶段（快、粗）：向量/混合检索 → 召回较多候选（如 k=10）
#   第二阶段（慢、精）：LLM 或 Cross-Encoder 精细打分 → 只保留 top-n
#
# 本示例用"LLM 打分"模拟 Re-ranking（无需额外安装 Cross-Encoder 模型，
# 生产环境推荐使用专门的 rerank 模型，如 BAAI/bge-reranker 或 Cohere Rerank API）
# =============================================================================

from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser


class RelevanceScore(BaseModel):
    score: int = Field(description="相关性打分，0-10 分，10 分表示高度相关")
    reason: str = Field(description="打分的简要理由")


def llm_rerank(query: str, docs: list[Document], llm: ChatOpenAI, top_n: int = 3) -> list[Document]:
    """用 LLM 对候选文档逐一打分，模拟 Cross-Encoder Re-ranking 的效果。"""
    parser = PydanticOutputParser(pydantic_object=RelevanceScore)
    rerank_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "请评估下面的「文档片段」与「用户问题」的相关性，给出 0-10 的分数。\n"
         "{format_instructions}"),
        ("human", "用户问题：{query}\n\n文档片段：{document}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    rerank_chain = rerank_prompt | llm | parser

    scored: list[tuple[Document, int]] = []
    for doc in docs:
        result: RelevanceScore = rerank_chain.invoke({
            "query": query,
            "document": doc.page_content,
        })
        scored.append((doc, result.score))

    # 按分数从高到低排序，只保留 top_n
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return [doc for doc, score in scored[:top_n]]


def demo_reranking(ensemble_retriever: EnsembleRetriever) -> None:
    print("\n" + "=" * 60)
    print("Part 3 · Re-ranking（重排序）")
    print("=" * 60)

    llm = get_llm()
    query = "如何提升 RAG 的检索精度？"

    # ── 3-A 第一阶段：粗召回（候选数量较多）──
    print(f"查询：{query}")
    print("\n--- 第一阶段：粗召回（Hybrid Search，未排序）---")
    candidates = ensemble_retriever.invoke(query)
    for i, doc in enumerate(candidates):
        print(f"  [{i}] {doc.page_content[:60]}...")

    # ── 3-B 第二阶段：精排序（LLM 打分模拟 Cross-Encoder）──
    print("\n--- 第二阶段：Re-ranking（LLM 打分精排）---")
    reranked = llm_rerank(query, candidates, llm, top_n=2)
    for i, doc in enumerate(reranked):
        print(f"  [{i}] {doc.page_content[:60]}...")

    print("\n结论：粗召回负责“快且全”，精排序负责“慢且准”，两阶段配合使用")


# =============================================================================
# Part 4 · 完整 Advanced RAG Pipeline —— 串联三项技术
# =============================================================================
# 流程：
#   问题 → Step-Back 生成背景问题 → Hybrid Search 召回候选
#        → LLM Re-ranking 精排 → 拼入 Prompt → LLM 生成最终答案
# =============================================================================

def demo_full_advanced_rag_pipeline(vectorstore: Chroma, chunks: list[Document]) -> None:
    print("\n" + "=" * 60)
    print("Part 4 · 完整 Advanced RAG Pipeline")
    print("=" * 60)

    llm = get_llm()
    question = "遇到网络错误代码该怎么排查？RAG 又是如何优化检索精度的？"

    # ── Step 1: Query Transformation（Step-Back）──
    step_back_prompt = ChatPromptTemplate.from_messages([
        ("system", "把具体问题转化为更通用的背景问题，只输出问题本身。"),
        ("human", "{question}"),
    ])
    step_back_question = (step_back_prompt | llm | StrOutputParser()).invoke(
        {"question": question}
    )
    print(f"原始问题：{question}")
    print(f"Step-Back 背景问题：{step_back_question}")

    # ── Step 2: Hybrid Search（对原始问题 + 背景问题分别做混合检索）──
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 3
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever], weights=[0.5, 0.5]
    )

    seen: set[str] = set()
    candidates: list[Document] = []
    for q in [question, step_back_question]:
        for doc in ensemble_retriever.invoke(q):
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                candidates.append(doc)
    print(f"\nHybrid Search 召回候选数：{len(candidates)}")

    # ── Step 3: Re-ranking（LLM 精排，只保留最相关的几条）──
    top_docs = llm_rerank(question, candidates, llm, top_n=3)
    print(f"Re-ranking 后保留：{len(top_docs)} 条")
    for doc in top_docs:
        print(f"  · {doc.page_content[:60]}...")

    # ── Step 4: 拼 Prompt，生成最终答案 ──
    context = "\n\n".join(f"[{i+1}] {d.page_content}" for i, d in enumerate(top_docs))
    final_prompt = ChatPromptTemplate.from_messages([
        ("system", "请仅根据以下上下文回答用户问题：\n{context}"),
        ("human", "{question}"),
    ])
    answer = (final_prompt | llm | StrOutputParser()).invoke(
        {"context": context, "question": question}
    )
    print(f"\n最终回答：\n{answer}")


# =============================================================================
# 入口
# =============================================================================

if __name__ == "__main__":
    vectorstore = build_knowledge_base()

    # 重新加载一次 chunks，供 BM25 使用（BM25 不依赖向量库，需要原始 Document 列表）
    docs = TextLoader(str(KNOWLEDGE_FILE), autodetect_encoding=True).load()
    chunks = RecursiveCharacterTextSplitter(chunk_size=120, chunk_overlap=20).split_documents(docs)

    demo_query_transformation(vectorstore)
    ensemble_retriever = demo_hybrid_search(vectorstore, chunks)
    demo_reranking(ensemble_retriever)
    demo_full_advanced_rag_pipeline(vectorstore, chunks)
