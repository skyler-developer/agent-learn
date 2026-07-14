"""
Naive RAG 流程学习模板
涵盖：Document Loaders / Text Splitters / Embeddings / Vector Stores

运行前置条件：
  uv add langchain-chroma langchain-text-splitters langchain-community pypdf

环境变量（在 RAG-Agent-Coding/.env 文件中配置）：
  OPENAI_API_KEY=...
  OPENAI_BASE_URL=https://...           # Chat 模型代理地址
  OPENAI_EMBEDDING_API_BASE=https://...  # Embedding 模型代理地址
  RAG_AGENT_MODEL=...                    # Chat 模型名
  RAG_AGENT_EMBEDDING_MODEL=...          # Embedding 模型名
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from dotenv import load_dotenv

# ── 加载环境变量 ──────────────────────────────────────────────────────────────
# .env 在上级目录 RAG-Agent-Coding/ 下
PROJECT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_DIR / ".env")

# ── 工作目录：用于存放知识文件和向量库 ────────────────────────────────────────
KNOWLEDGE_DIR = PROJECT_DIR / "knowledge"
VECTOR_DB_DIR = PROJECT_DIR / ".rag" / "chroma_two_day"


# =============================================================================
# 辅助函数：获取模型配置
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


# =============================================================================
# Part 1 · Document Loaders —— 文档加载器
# =============================================================================
# 作用：把各种格式的文件读取成 LangChain 统一的 Document 对象
#
# Document 对象只有两个字段：
#   · page_content : str    —— 文本内容
#   · metadata     : dict   —— 来源信息（文件名、页码等）
#
# 常用 Loader：
#   · TextLoader     —— 纯文本 .txt/.md
#   · PyPDFLoader    —— PDF 文件（按页拆分）
#   · CSVLoader      —— CSV 文件（每行一个 Document）
#   · WebBaseLoader  —— 网页 URL
#   · DirectoryLoader—— 整个文件夹批量加载
# =============================================================================

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader


def demo_document_loaders() -> None:
    print("\n" + "=" * 60)
    print("Part 1 · Document Loaders")
    print("=" * 60)

    # ── 1-A  创建示例知识文件 ──
    KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
    sample_file = KNOWLEDGE_DIR / "rag_intro.txt"
    sample_file.write_text(
        "RAG（Retrieval-Augmented Generation，检索增强生成）是一种结合检索和生成的技术。\n"
        "它的核心思想是：先从外部知识库中检索与问题相关的文档片段，再将这些片段作为上下文\n"
        "拼入提示词，让大语言模型基于上下文生成回答。\n\n"
        "RAG 解决了三个关键问题：\n"
        "1. 知识时效性：模型可以访问最新文档，不受训练截止日期限制。\n"
        "2. 幻觉问题：模型基于检索到的真实文档回答，减少编造内容。\n"
        "3. 私有数据：可以接入企业内部知识库，无需重新训练模型。\n",
        encoding="utf-8",
    )

    # ── 1-B  TextLoader 加载文本文件 ──
    loader = TextLoader(str(sample_file), autodetect_encoding=True)
    docs = loader.load()
    print(f"加载了 {len(docs)} 个 Document")
    print(f"  page_content 前 50 字：{docs[0].page_content[:50]}...")
    print(f"  metadata：{docs[0].metadata}")

    # ── 1-C  手动创建 Document（演示用，实际场景从文件加载）──
    manual_doc = Document(
        page_content="Embedding 是把文本转换为高维向量的技术，语义相似的文本向量距离近。",
        metadata={"source": "manual", "topic": "embedding"},
    )
    print(f"\n手动创建的 Document：")
    print(f"  page_content：{manual_doc.page_content}")
    print(f"  metadata：{manual_doc.metadata}")


# =============================================================================
# Part 2 · Text Splitters —— 文本分割器
# =============================================================================
# 作用：把长文档切成小块（chunk），原因：
#   · LLM 有 context window 限制，塞不下整篇文档
#   · 检索时需要精准匹配，整篇文档向量化后语义太模糊
#
# 核心参数：
#   · chunk_size    : 每块的最大字符数
#   · chunk_overlap : 相邻块的重叠字符数（防止信息被截断在边界）
#
# RecursiveCharacterTextSplitter 是最常用的分割器：
#   它会依次尝试 ["\n\n", "\n", " ", ""] 作为分隔符，尽量在段落/句子边界切分
# =============================================================================

from langchain_text_splitters import RecursiveCharacterTextSplitter


def demo_text_splitters() -> None:
    print("\n" + "=" * 60)
    print("Part 2 · Text Splitters")
    print("=" * 60)

    # 加载刚才创建的文档
    docs = TextLoader(
        str(KNOWLEDGE_DIR / "rag_intro.txt"), autodetect_encoding=True
    ).load()

    # ── 2-A  创建分割器 ──
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,        # 每块最多 100 个字符（演示用，实际常用 500-1000）
        chunk_overlap=20,      # 相邻块重叠 20 个字符
        add_start_index=True,  # 在 metadata 中记录每块在原文的起始位置
    )

    chunks = splitter.split_documents(docs)
    print(f"原文长度：{len(docs[0].page_content)} 字符")
    print(f"切分后：{len(chunks)} 个 chunk")
    print()

    # ── 2-B  观察 overlap 的效果 ──
    for i, chunk in enumerate(chunks):
        print(f"--- chunk {i} (start_index={chunk.metadata.get('start_index')}) ---")
        print(chunk.page_content)
        print()

    # ── 2-C  对比不同 chunk_size 的效果 ──
    big_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    big_chunks = big_splitter.split_documents(docs)
    print(f"chunk_size=500 时：{len(big_chunks)} 个 chunk（更少、更大）")
    print(f"chunk_size=100 时：{len(chunks)} 个 chunk（更多、更小）")


# =============================================================================
# Part 3 · Embeddings —— 向量化/嵌入模型
# =============================================================================
# 作用：把文本转换成高维浮点向量，语义相似的文本在向量空间中距离近
#
# 两个核心方法：
#   · embed_query(str)    —— 向量化用户问题（单条）
#   · embed_documents(list) —— 向量化文档块（批量，入库时用）
#
# 向量相似度计算：
#   · 余弦相似度（Cosine Similarity）：最常用，衡量方向相似性
#   · 欧氏距离（L2）：衡量绝对距离
# =============================================================================

from langchain_openai import OpenAIEmbeddings
import math


def get_embeddings() -> OpenAIEmbeddings:
    """创建 Embedding 模型实例（适配讯飞代理接口）"""
    kwargs: dict[str, object] = {
        "model": get_embedding_model(),
        "check_embedding_ctx_length": False,  # 讯飞代理不支持 token 长度检查
    }
    # Embedding 的 base_url（去掉 /embeddings 后缀，SDK 会自动拼）
    embedding_base_url = _strip_endpoint(
        os.getenv("OPENAI_EMBEDDING_API_BASE"), "/embeddings"
    )
    if embedding_base_url:
        kwargs["base_url"] = embedding_base_url
    embedding_api_key = os.getenv("OPENAI_EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY")
    if embedding_api_key:
        kwargs["api_key"] = embedding_api_key
    return OpenAIEmbeddings(**kwargs)


def demo_embeddings() -> None:
    print("\n" + "=" * 60)
    print("Part 3 · Embeddings")
    print("=" * 60)

    embedding_model = get_embeddings()

    # ── 3-A  向量化单条文本 ──
    vec = embedding_model.embed_query("什么是 RAG？")
    print(f"向量维度：{len(vec)}")        # 讯飞模型可能是 1024 或 1536 维
    print(f"前 5 个分量：{vec[:5]}")

    # ── 3-B  语义相似度对比 ──
    texts = [
        "RAG 是检索增强生成技术",           # 与 RAG 相关
        "Retrieval-Augmented Generation",  # 与 RAG 相关（英文）
        "今天天气真好，适合出去玩",          # 无关
    ]
    vectors = embedding_model.embed_documents(texts)

    # 计算问题向量与每个文本向量的余弦相似度
    def cosine_similarity(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        return dot / (norm_a * norm_b)

    print("\n「什么是 RAG？」与各文本的相似度：")
    for text, vec_doc in zip(texts, vectors):
        sim = cosine_similarity(vec, vec_doc)
        print(f"  {sim:.4f}  {text}")

    # ── 3-C  embed_query vs embed_documents 的区别 ──
    print("\n注意：embed_query 用于问题，embed_documents 用于文档")
    print("  某些模型（如 OpenAI）两者完全相同，某些模型（如 BGE）会添加不同前缀")


# =============================================================================
# Part 4 · Vector Stores —— 向量数据库
# =============================================================================
# 作用：存储文本块 + 对应向量，并提供高效的相似度检索
#
# ChromaDB 的存储结构：
#   · chroma.sqlite3           —— 存文本、元数据（SQLite 擅长）
#   · <uuid>/data_level0.bin   —— 存向量索引（HNSW 图结构，毫秒级检索）
#
# 核心操作：
#   · from_documents()  —— 批量入库（文本 → 向量化 → 存储）
#   · similarity_search() —— 相似度检索（问题 → 向量化 → 找最近的 k 个）
#   · as_retriever()    —— 转为 Retriever 对象（LCEL 链式调用更方便）
# =============================================================================

from langchain_chroma import Chroma


def demo_vector_stores() -> None:
    print("\n" + "=" * 60)
    print("Part 4 · Vector Stores")
    print("=" * 60)

    # ── 4-A  准备文档 ──
    docs = TextLoader(
        str(KNOWLEDGE_DIR / "rag_intro.txt"), autodetect_encoding=True
    ).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200, chunk_overlap=30, add_start_index=True,
    )
    chunks = splitter.split_documents(docs)
    print(f"准备入库：{len(chunks)} 个 chunk")

    # ── 4-B  清理旧的向量库（演示用，每次重新建库）──
    if VECTOR_DB_DIR.exists():
        shutil.rmtree(VECTOR_DB_DIR)

    # ── 4-C  入库：文本 + 向量一起存入 ChromaDB ──
    embedding_model = get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=str(VECTOR_DB_DIR),  # 持久化到本地磁盘
        collection_name="naive_rag_demo",
    )
    print(f"入库完成，持久化到：{VECTOR_DB_DIR}")
    print(f"  chroma.sqlite3  —— 存文本 + 元数据")
    print(f"  *.bin           —— 存向量索引（HNSW 图结构）")

    # ── 4-D  相似度检索 ──
    print("\n--- 检索测试 ---")
    queries = [
        "RAG 解决了什么问题？",
        "什么是检索增强生成？",
        "Embedding 是什么？",
    ]
    for query in queries:
        results = vectorstore.similarity_search(query, k=2)
        print(f"\n问题：{query}")
        print(f"  最相关的 {len(results)} 个 chunk：")
        for i, doc in enumerate(results):
            print(f"  [{i}] {doc.page_content[:60]}...")

    # ── 4-E  带分数的检索（分数越小越相似，L2 距离）──
    print("\n--- 带分数的检索 ---")
    results_with_scores = vectorstore.similarity_search_with_score(
        "RAG 解决了什么问题？", k=3
    )
    for doc, score in results_with_scores:
        print(f"  score={score:.4f}  {doc.page_content[:50]}...")
    print("（score 是 L2 距离，越小越相似）")

    # ── 4-F  持久化验证：重新加载已有的向量库 ──
    print("\n--- 持久化验证 ---")
    print("重新从磁盘加载向量库（不再重新 embedding）...")
    vectorstore_reloaded = Chroma(
        persist_directory=str(VECTOR_DB_DIR),
        embedding_function=embedding_model,
        collection_name="naive_rag_demo",
    )
    results = vectorstore_reloaded.similarity_search("RAG", k=1)
    print(f"重新加载后检索结果：{results[0].page_content[:50]}...")


# =============================================================================
# Part 5 · 完整 Naive RAG Pipeline —— 把四个组件串联成完整流程
# =============================================================================
# 流程：
#   【离线建库】
#     文档 → Document Loader → Text Splitter → Embedding → Vector Store
#
#   【在线问答】
#     用户问题 → Embedding → Vector Store 检索 → 拼入 Prompt → LLM 生成答案
#
# 用 LCEL 串联：
#   retriever | prompt | llm | parser
# =============================================================================

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


def demo_full_rag_pipeline() -> None:
    print("\n" + "=" * 60)
    print("Part 5 · 完整 Naive RAG Pipeline")
    print("=" * 60)

    # ── 5-A  加载已有的向量库 ──
    embedding_model = get_embeddings()
    vectorstore = Chroma(
        persist_directory=str(VECTOR_DB_DIR),
        embedding_function=embedding_model,
        collection_name="naive_rag_demo",
    )
    # 转为 retriever（LCEL 链式调用更方便）
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # ── 5-B  构建 RAG Prompt 模板 ──
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "你是一个知识问答助手。请仅根据以下检索到的上下文回答问题。\n"
            "如果上下文中没有相关信息，请说「根据已知信息无法回答」。\n\n"
            "上下文：\n{context}",
        ),
        ("human", "{question}"),
    ])

    # ── 5-C  创建 LLM ──
    llm = ChatOpenAI(model=get_model(), temperature=0)

    # ── 5-D  用 LCEL 串联完整 RAG 链 ──
    def format_docs(docs: list[Document]) -> str:
        """把检索到的 Document 列表格式化为纯文本"""
        return "\n\n".join(
            f"[{i+1}] {doc.page_content}" for i, doc in enumerate(docs)
        )

    rag_chain = (
        {
            "context": retriever | format_docs,  # 检索 → 格式化
            "question": RunnablePassthrough(),    # 透传原始问题
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    # ── 5-E  测试 RAG 问答 ──
    questions = [
        "RAG 解决了哪些关键问题？",
        "什么是检索增强生成？",
        "RAG 和微调有什么区别？",  # 知识库中没有的内容，应该回答"无法回答"
    ]
    for q in questions:
        print(f"\n问题：{q}")
        answer = rag_chain.invoke(q)
        print(f"回答：{answer}")


# =============================================================================
# 入口
# =============================================================================

if __name__ == "__main__":
    # 逐部分运行，注释掉不需要的部分即可
    demo_document_loaders()
    demo_text_splitters()
    demo_embeddings()
    demo_vector_stores()
    demo_full_rag_pipeline()
