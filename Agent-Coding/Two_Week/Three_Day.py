"""
生产级向量数据库：Milvus / Zilliz Cloud 部署与使用

涵盖：
  Part 1 · 连接 Milvus（Docker standalone / Zilliz Cloud 两种方式）
  Part 2 · Collection 与 Schema 定义（动态字段、标量字段）
  Part 3 · 索引创建（HNSW / IVF / DiskANN 选型）
  Part 4 · 数据写入与 upsert
  Part 5 · 相似度检索 + 标量过滤（Milvus 的强项）
  Part 6 · Partition 多租户隔离
  Part 7 · 原生 Hybrid Search（稠密向量 + 稀疏向量）
  Part 8 · LangChain 集成（langchain-milvus 对比 Chroma）

运行前置条件：
  # 1. 安装依赖
  uv add pymilvus langchain-milvus

  # 2. 启动 Milvus（任选其一）
  #    方式 A：本地 Docker standalone
  #    wget https://github.com/milvus-io/milvus/releases/download/v2.4.0/milvus-standalone-docker-compose.yml -O docker-compose.yml
  #    docker-compose up -d
  #
  #    方式 B：Zilliz Cloud 免费版（推荐学习）
  #    注册 cloud.zilliz.com → 创建 Starter cluster → 拿到 endpoint 和 token

环境变量（在 RAG-Agent-Coding/.env 中配置）：
  # 方式 A：本地 Docker
  MILVUS_URI=http://localhost:19530
  MILVUS_TOKEN=

  # 方式 B：Zilliz Cloud
  # MILVUS_URI=https://in03-xxx.api.gcp-us-west1.zillizcloud.com
  # MILVUS_TOKEN=<your-zilliz-cloud-token>

整体对比：
  Chroma   = 嵌入式单机向量库（你现在用的），适合原型
  Milvus   = 分布式向量数据库，存算分离，支持十亿级向量、高可用、
             多种索引算法、标量过滤、原生混合检索、Partition 多租户
"""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv

# ── 加载环境变量 ──────────────────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_DIR / ".env")

# ── Milvus 连接配置 ──────────────────────────────────────────────────────────
MILVUS_URI = os.getenv("MILVUS_URI", "")
MILVUS_TOKEN = os.getenv("MILVUS_TOKEN", "")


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
    embedding_api_key = os.getenv("OPENAI_EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY")
    if embedding_api_key:
        kwargs["api_key"] = embedding_api_key
    return OpenAIEmbeddings(**kwargs)


# =============================================================================
# 依赖检查：pymilvus 是否安装
# =============================================================================

try:
    from pymilvus import (
        connections,
        Collection,
        CollectionSchema,
        FieldSchema,
        DataType,
        utility,
    )
    HAS_PYMILVUS = True
except ImportError:
    HAS_PYMILVUS = False


def _ensure_pymilvus() -> None:
    """如果没有安装 pymilvus，给出清晰的安装提示。"""
    if not HAS_PYMILVUS:
        raise SystemExit(
            "未安装 pymilvus，请运行：uv add pymilvus langchain-milvus\n"
            "pymilvus 是 Milvus 的官方 Python SDK，所有操作都通过它完成。"
        )


def _ensure_milvus_configured() -> None:
    """如果没有配置 MILVUS_URI，给出部署提示。"""
    if not MILVUS_URI:
        raise SystemExit(
            "未配置 MILVUS_URI，请在 .env 中设置：\n"
            "  方式 A（本地 Docker）：MILVUS_URI=http://localhost:19530\n"
            "  方式 B（Zilliz Cloud）：MILVUS_URI=https://in03-xxx.api.xxx.zillizcloud.com\n"
            "  以及 MILVUS_TOKEN=<token>（Zilliz Cloud 需要）\n\n"
            "部署方式：\n"
            "  Docker：下载 milvus-standalone-docker-compose.yml 后 docker-compose up -d\n"
            "  Zilliz Cloud：注册 cloud.zilliz.com 创建免费 Starter cluster"
        )


# =============================================================================
# Part 1 · 连接 Milvus（Docker standalone / Zilliz Cloud）
# =============================================================================
# Milvus 的连接模型：
#   - connections.connect() 建立一个全局连接（类似数据库连接池）
#   - 后续所有操作（创建 Collection、写入、查询）都复用这个连接
#   - alias 参数用于多集群场景（默认 "default"）
#
# 两种部署形态的连接差异：
#   Docker standalone: 只需要 uri（http://host:19530）
#   Zilliz Cloud:      需要 uri + token（user:password 格式）
# =============================================================================

def demo_connect_milvus() -> str:
    """连接 Milvus，返回 alias（默认 'default'）。"""
    print("\n" + "=" * 60)
    print("Part 1 · 连接 Milvus")
    print("=" * 60)

    _ensure_pymilvus()
    _ensure_milvus_configured()

    print(f"MILVUS_URI   = {MILVUS_URI}")
    print(f"MILVUS_TOKEN = {'***' + MILVUS_TOKEN[-4:] if MILVUS_TOKEN else '(空)'}")

    # ── 连接参数 ──
    connect_kwargs: dict[str, object] = {"alias": "default", "uri": MILVUS_URI}
    if MILVUS_TOKEN:
        connect_kwargs["token"] = MILVUS_TOKEN

    connections.connect(**connect_kwargs)
    print("✅ 已连接到 Milvus")

    # ── 查看服务端版本和已存在的 collection ──
    existing = utility.list_collections()
    print(f"当前 Milvus 中的 collection 列表：{existing if existing else '(空)'}")
    return "default"


# =============================================================================
# Part 2 · Collection 与 Schema 定义
# =============================================================================
# Milvus 的数据模型（对照关系型数据库理解）：
#
#   Database    → 逻辑隔离单位（类似 MySQL database）
#   Collection  → 数据容器（类似 table）
#   Field       → 字段（类似 column），分向量字段 / 标量字段 / 主键
#   Partition   → collection 内逻辑分片（加速查询、多租户）
#   Segment     → 数据实际存储单元（growing / sealed 两种状态）
#
# Schema 定义要点：
#   1. 必须有主键字段（is_primary=True）
#   2. 向量字段需要指定 dim（维度，要和你的 embedding 模型一致）
#   3. enable_dynamic_field=True 允许写入未在 schema 中定义的字段（schemaless）
# =============================================================================

# 嵌入维度：需要和你的 embedding 模型输出维度一致
# 讯飞 xop3qwen8bembedding 维度通常为 1024，OpenAI text-embedding-3-small 为 1536
# 这里用一个固定值方便演示，实际请根据你的模型调整
EMBEDDING_DIM = 1024
COLLECTION_NAME = "rag_learning_demo"


def demo_create_collection() -> Collection:
    """定义 schema 并创建 collection。"""
    print("\n" + "=" * 60)
    print("Part 2 · Collection 与 Schema 定义")
    print("=" * 60)

    _ensure_pymilvus()

    # ── 如果已存在则删除（学习场景，保证可重复运行）──
    if utility.has_collection(COLLECTION_NAME):
        utility.drop_collection(COLLECTION_NAME)
        print(f"已删除旧 collection：{COLLECTION_NAME}")

    # ── 定义 schema ──
    # 字段设计：
    #   pk        —— 主键（VARCHAR，自动生成 UUID）
    #   embedding —— 向量字段（FLOAT_VECTOR，dim=1024）
    #   text      —— 原文（VARCHAR，用于检索后展示）
    #   source    —— 来源文件（标量字段，用于过滤）
    #   page      —— 页码（标量字段，用于过滤）
    #   tenant    —— 租户标识（标量字段，用于多租户隔离）
    fields = [
        FieldSchema(name="pk", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="page", dtype=DataType.INT64),
        FieldSchema(name="tenant", dtype=DataType.VARCHAR, max_length=32),
    ]

    schema = CollectionSchema(
        fields=fields,
        description="RAG 学习演示 collection",
        enable_dynamic_field=True,  # 允许写入额外字段（如 author、tags 等）
    )

    collection = Collection(name=COLLECTION_NAME, schema=schema)
    print(f"✅ 已创建 collection：{COLLECTION_NAME}")
    print(f"   字段列表：")
    for f in fields:
        kind = "主键" if f.is_primary else ("向量字段" if f.dtype == DataType.FLOAT_VECTOR else "标量字段")
        print(f"   · {f.name:12s} {str(f.dtype):20s} {kind}")
    print(f"   动态字段：{schema.enable_dynamic_field}（可写入未定义字段）")

    return collection


# =============================================================================
# Part 3 · 索引创建（ANN 算法选型）
# =============================================================================
# 为什么需要索引？
#   暴力搜索（flat）是 O(N)，100 万向量就要比 100 万次，太慢。
#   索引把向量预处理成特殊数据结构，查询复杂度降到 O(logN) 级别。
#
# Milvus 支持的主要索引算法（选型策略）：
#   ┌──────────────┬──────────────────┬──────────────────────────────────┐
#   │ 算法          │ 适用场景          │ 特点                              │
#   ├──────────────┼──────────────────┼──────────────────────────────────┤
#   │ FLAT          │ 小数据 / 精确搜索 │ 暴力遍历，100%准确率，慢          │
#   │ IVF_FLAT      │ 中等规模          │ 倒排+聚类，速度快，精度高          │
#   │ IVF_SQ8       │ 内存敏感          │ 量化压缩，内存省 75%，精度略损     │
#   │ HNSW          │ 低延迟 / 中小规模 │ 图索引，查询极快，内存占用大       │
#   │ DiskANN       │ 超大规模 / 成本   │ 索引放磁盘，亿级向量，查询略慢     │
#   │ GPU_IVF_FLAT  │ 高 QPS + GPU     │ GPU 加速，吞吐极高                │
#   │ SPARSE_INVERTED_INDEX │ 稀疏向量 │ BM25/SPLADE 等关键词检索          │
#   └──────────────┴──────────────────┴──────────────────────────────────┘
#
# 距离度量（metric_type）：
#   COSINE  —— 余弦相似度（文本语义检索最常用）
#   L2      —— 欧氏距离（图像检索常用）
#   IP      —— 内积（点积，向量归一化后等价于余弦）
# =============================================================================

def demo_create_index(collection: Collection) -> None:
    """为向量字段创建 HNSW 索引。"""
    print("\n" + "=" * 60)
    print("Part 3 · 索引创建（HNSW）")
    print("=" * 60)

    _ensure_pymilvus()

    # ── HNSW 索引参数 ──
    # M:                每个节点的最大邻居数（16/32 常用，越大越准越耗内存）
    # efConstruction:   建索引时的搜索宽度（越大建得越慢但质量越好）
    index_params = {
        "index_type": "HNSW",
        "metric_type": "COSINE",
        "params": {"M": 16, "efConstruction": 200},
    }

    collection.create_index(field_name="embedding", index_params=index_params)
    print(f"✅ 已在字段 'embedding' 上创建 HNSW 索引")
    print(f"   index_type  = HNSW")
    print(f"   metric_type = COSINE（余弦相似度，适合文本语义检索）")
    print(f"   params      = M=16, efConstruction=200")

    # ── 查询时还需要指定 ef（搜索宽度），越大越准越慢 ──
    print(f"\n   选型对比：")
    print(f"   · 小数据（<10万）+ 低延迟  → HNSW（你现在选的）")
    print(f"   · 百万级 + 内存敏感         → IVF_SQ8")
    print(f"   · 亿级 + 成本敏感           → DiskANN")
    print(f"   · 高 QPS + 有 GPU           → GPU_IVF_FLAT")

    # ── 为标量字段也建索引（加速过滤查询）──
    collection.create_index(field_name="tenant")
    print(f"\n✅ 已在标量字段 'tenant' 上创建标量索引（加速 partition 过滤）")


# =============================================================================
# Part 4 · 数据写入与 upsert
# =============================================================================
# Milvus 写入方式：
#   collection.insert(data)             —— 插入新数据
#   collection.upsert(data)             —— 按主键覆盖（存在则更新，不存在则插入）
#
# data 格式：字典列表，每个字典是一行，键 = 字段名
#
# 重要：写入后需要 flush() 才能被查询到（Milvus 有 growing → sealed 的过程）
#       生产环境一般不手动 flush，靠后台自动 seal
# =============================================================================

def _make_demo_records(n: int = 20) -> list[dict]:
    """生成 n 条演示数据（用随机向量模拟 embedding）。"""
    import random
    random.seed(42)

    sources = ["docs/milvus_guide.pdf", "docs/rag_tutorial.md", "docs/langchain_api.html"]
    tenants = ["tenant_a", "tenant_b"]

    records = []
    for i in range(n):
        records.append({
            "pk": str(uuid.uuid4()),
            # 真实场景这里用 get_embeddings().embed_query(text) 生成
            # 演示用随机向量，重点在流程不在内容
            "embedding": [random.uniform(-1, 1) for _ in range(EMBEDDING_DIM)],
            "text": f"这是第 {i} 条演示文本，来源是 {sources[i % len(sources)]}",
            "source": sources[i % len(sources)],
            "page": i % 10 + 1,
            "tenant": tenants[i % len(tenants)],
            # 动态字段（schema 里没定义，但 enable_dynamic_field=True 时可写入）
            "author": "skyler" if i % 2 == 0 else "anonymous",
        })
    return records


def demo_insert_and_upsert(collection: Collection) -> list[dict]:
    """写入数据并演示 upsert。"""
    print("\n" + "=" * 60)
    print("Part 4 · 数据写入与 upsert")
    print("=" * 60)

    _ensure_pymilvus()

    records = _make_demo_records(20)
    collection.insert(records)
    print(f"✅ 已插入 {len(records)} 条数据")

    # ── flush：把内存中的 growing segment 落盘为 sealed segment ──
    collection.flush()
    print(f"✅ flush 完成（数据已落盘，可被查询）")

    # ── 查看统计 ──
    collection.load()  # 加载到内存才能查询
    print(f"   collection 行数：{collection.num_entities}")

    # ── 演示 upsert：按主键更新一条 ──
    pk_to_update = records[0]["pk"]
    updated_record = {
        "pk": pk_to_update,
        "embedding": records[0]["embedding"],
        "text": "这是被 upsert 更新过的文本",
        "source": records[0]["source"],
        "page": records[0]["page"],
        "tenant": records[0]["tenant"],
        "author": "skyler-updated",
    }
    collection.upsert([updated_record])
    collection.flush()
    print(f"✅ upsert 完成（主键 {pk_to_update[:8]}... 的文本已更新）")

    return records


# =============================================================================
# Part 5 · 相似度检索 + 标量过滤（Milvus 的强项）
# =============================================================================
# Milvus 检索 vs Chroma 检索的核心差异：
#
#   Chroma:  similarity_search(query, k=3, filter={"source": "xxx"})
#            过滤表达式非常弱，只支持 metadata 的等值/范围
#
#   Milvus:  search(data=[vec], anns_field="embedding", expr="source == 'x' and page > 5")
#            支持完整的标量表达式（==, >, <, in, and, or, like...）
#            可以在向量检索的同时做精细的标量过滤，性能远高于先查后过滤
#
# 查询参数（search_params）：
#   metric_type  —— 必须和索引时一致
#   params       —— 算法特定参数
#     HNSW: {"ef": 64}  搜索宽度，越大越准越慢
#     IVF:  {"nprobe": 10}  搜索的聚类桶数
# =============================================================================

def demo_search_with_filter(collection: Collection, records: list[dict]) -> None:
    """演示向量检索 + 标量过滤。"""
    print("\n" + "=" * 60)
    print("Part 5 · 相似度检索 + 标量过滤")
    print("=" * 60)

    _ensure_pymilvus()

    # 用第一条记录的向量作为查询向量（演示用，真实场景用 embedding 模型生成）
    query_vector = records[0]["embedding"]

    # ── 5-A 纯向量检索（不过滤）──
    collection.load()
    results = collection.search(
        data=[query_vector],
        anns_field="embedding",
        param={"metric_type": "COSINE", "params": {"ef": 64}},
        limit=5,
        output_fields=["text", "source", "page", "tenant"],
    )
    print("--- 5-A 纯向量检索（top 5）---")
    for hit in results[0]:
        print(f"  · distance={hit.distance:.4f}  "
              f"tenant={hit.entity.get('tenant')}  "
              f"text={hit.entity.get('text')[:40]}...")

    # ── 5-B 向量检索 + 标量过滤（只查 tenant_a 的数据）──
    results_filtered = collection.search(
        data=[query_vector],
        anns_field="embedding",
        param={"metric_type": "COSINE", "params": {"ef": 64}},
        limit=5,
        expr="tenant == 'tenant_a'",   # ← Milvus 标量过滤表达式
        output_fields=["text", "source", "page", "tenant"],
    )
    print("\n--- 5-B 向量检索 + 过滤 tenant == 'tenant_a' ---")
    for hit in results_filtered[0]:
        print(f"  · distance={hit.distance:.4f}  "
              f"tenant={hit.entity.get('tenant')}  "
              f"text={hit.entity.get('text')[:40]}...")

    # ── 5-C 更复杂的标量过滤 ──
    # 演示 and / or / in / 比较运算符的组合
    results_complex = collection.search(
        data=[query_vector],
        anns_field="embedding",
        param={"metric_type": "COSINE", "params": {"ef": 64}},
        limit=5,
        expr="tenant == 'tenant_b' and page in [1, 2, 3] and source like '%pdf%'",
        output_fields=["text", "source", "page", "tenant"],
    )
    print("\n--- 5-C 复合过滤：tenant=='tenant_b' and page in [1,2,3] and source like '%pdf%' ---")
    for hit in results_complex[0]:
        print(f"  · distance={hit.distance:.4f}  "
              f"page={hit.entity.get('page')}  "
              f"source={hit.entity.get('source')}")

    print("\n结论：Milvus 的标量过滤表达式远比 Chroma 的 metadata filter 强大，")
    print("      可以在向量检索的同时做精细过滤，性能远高于'先查后过滤'。")


# =============================================================================
# Part 6 · Partition 多租户隔离
# =============================================================================
# 为什么需要 Partition？
#
#   场景：一个 SaaS 服务有 1000 个租户，每个租户的文档要隔离。
#
#   错误做法：给每个租户建一个 collection
#     → 1000 个 collection，元数据爆炸，查询时要切换 collection，运维噩梦
#
#   正确做法：一个 collection + 每个租户一个 partition
#     → 查询时指定 partition_names=["tenant_xxx"]，只在对应分区内搜索
#     → 元数据轻量，collection 数量少，管理简单
#
# Partition 的两种模式：
#   1. 普通分区：手动 create_partition / insert(partition_name=...)
#   2. Partition Key：字段指定为 partition_key，Milvus 自动路由（生产推荐）
# =============================================================================

def demo_partition(collection: Collection, records: list[dict]) -> None:
    """演示 Partition 多租户隔离。"""
    print("\n" + "=" * 60)
    print("Part 6 · Partition 多租户隔离")
    print("=" * 60)

    _ensure_pymilvus()

    # ── 6-A 手动创建 partition ──
    if not collection.has_partition("tenant_a"):
        collection.create_partition("tenant_a")
        print("✅ 已创建 partition: tenant_a")
    if not collection.has_partition("tenant_b"):
        collection.create_partition("tenant_b")
        print("✅ 已创建 partition: tenant_b")

    print(f"   当前 collection 的 partition 列表：{collection.partitions}")

    # ── 6-B 向指定 partition 写入数据 ──
    import random
    random.seed(99)
    tenant_a_records = [
        {
            "pk": str(uuid.uuid4()),
            "embedding": [random.uniform(-1, 1) for _ in range(EMBEDDING_DIM)],
            "text": f"tenant_a 专属文档 {i}",
            "source": "tenant_a_private.md",
            "page": i,
            "tenant": "tenant_a",
        }
        for i in range(3)
    ]
    collection.insert(tenant_a_records, partition_name="tenant_a")
    collection.flush()

    # ── 6-C 只在 tenant_a partition 内搜索 ──
    collection.load(partition_names=["tenant_a"])
    query_vector = tenant_a_records[0]["embedding"]
    results = collection.search(
        data=[query_vector],
        anns_field="embedding",
        param={"metric_type": "COSINE", "params": {"ef": 64}},
        limit=5,
        partition_names=["tenant_a"],   # ← 只在 tenant_a partition 内搜索
        output_fields=["text", "tenant"],
    )
    print("\n--- 只在 tenant_a partition 内搜索 ---")
    for hit in results[0]:
        print(f"  · distance={hit.distance:.4f}  "
              f"tenant={hit.entity.get('tenant')}  "
              f"text={hit.entity.get('text')}")

    print("\n结论：Partition 让多租户隔离从'1000 个 collection'简化为'1 个 collection + 1000 个 partition'，")
    print("      查询时指定 partition_names 即可，元数据轻量、管理简单。")


# =============================================================================
# Part 7 · 原生 Hybrid Search（稠密向量 + 稀疏向量）
# =============================================================================
# 这是 Milvus 2.4+ 的杀手级特性，也是它和 Chroma 的核心差距之一。
#
# 为什么要 Hybrid Search？
#   稠密向量（dense）：语义相似度强，但对精确关键词（错误代码、产品型号）不敏感
#   稀疏向量（sparse）：类似 BM25，对精确关键词敏感，但语义理解弱
#   两者结合 = 语义 + 关键词，覆盖更全面
#
# Chroma 怎么做 Hybrid Search？
#   需要外挂 BM25Retriever + EnsembleRetriever 手动拼（你在 Two_Week/One_Day.py 做的）
#
# Milvus 怎么做 Hybrid Search？
#   一个 collection 里同时存 dense 和 sparse 字段，一次 hybrid_search 调用完成
#   用 WeightedRanker 或 RRFRanker 融合两路结果
#
# 稀疏向量怎么来？
#   方式 1：用 BM25 算法把文本转成稀疏向量（pymilvus.model 内置）
#   方式 2：用 SPLADE 等学习型稀疏模型
#   方式 3：自己实现 BM25 → 稀疏 dict 转换
# =============================================================================

def demo_hybrid_search(records: list[dict]) -> None:
    """演示 Milvus 原生 Hybrid Search（稠密 + 稀疏向量）。"""
    print("\n" + "=" * 60)
    print("Part 7 · 原生 Hybrid Search（稠密向量 + 稀疏向量）")
    print("=" * 60)

    _ensure_pymilvus()

    hybrid_collection_name = "rag_hybrid_demo"

    # ── 清理旧 collection ──
    if utility.has_collection(hybrid_collection_name):
        utility.drop_collection(hybrid_collection_name)

    # ── 定义含 dense + sparse 字段的 schema ──
    fields = [
        FieldSchema(name="pk", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
        FieldSchema(name="dense", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM),
        # SPARSE_FLOAT_VECTOR：稀疏向量，维度不固定，用 dict 表示 {index: value}
        FieldSchema(name="sparse", dtype=DataType.SPARSE_FLOAT_VECTOR),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
    ]
    schema = CollectionSchema(fields, description="Hybrid search demo")
    hybrid_collection = Collection(hybrid_collection_name, schema)

    # ── 为 dense 和 sparse 字段分别建索引 ──
    hybrid_collection.create_index(
        "dense",
        {"index_type": "HNSW", "metric_type": "COSINE", "params": {"M": 16, "efConstruction": 200}},
    )
    hybrid_collection.create_index(
        "sparse",
        {"index_type": "SPARSE_INVERTED_INDEX", "metric_type": "IP"},
    )
    print("✅ 已创建 hybrid collection（含 dense + sparse 字段）")

    # ── 准备数据 ──
    # 真实场景：dense 用 embedding 模型生成，sparse 用 BM25/SPLADE 生成
    # 这里用随机向量 + 简单稀疏字典演示流程
    import random
    random.seed(7)

    texts = [
        "Milvus 是生产级向量数据库",
        "Chroma 适合原型开发",
        "HNSW 是图索引算法",
        "BM25 是关键词检索算法",
        "Hybrid Search 结合语义和关键词",
    ]

    data = []
    for i, text in enumerate(texts):
        # 稀疏向量：{词索引: 权重}，模拟 BM25 的词频表示
        sparse_vec = {hash(word) % 10000: 1.0 for word in text}
        data.append({
            "pk": str(uuid.uuid4()),
            "dense": [random.uniform(-1, 1) for _ in range(EMBEDDING_DIM)],
            "sparse": sparse_vec,
            "text": text,
        })

    hybrid_collection.insert(data)
    hybrid_collection.flush()
    hybrid_collection.load()
    print(f"✅ 已写入 {len(data)} 条数据")

    # ── 执行 Hybrid Search ──
    from pymilvus import AnnSearchRequest, WeightedRanker, RRFRanker

    query_dense = data[0]["dense"]
    query_sparse = data[0]["sparse"]

    # 构造两路检索请求
    dense_req = AnnSearchRequest(
        data=[query_dense],
        anns_field="dense",
        param={"metric_type": "COSINE", "params": {"ef": 64}},
        limit=3,
    )
    sparse_req = AnnSearchRequest(
        data=[query_sparse],
        anns_field="sparse",
        param={"metric_type": "IP"},
        limit=3,
    )

    # ── 7-A WeightedRanker：按权重加权融合 ──
    results_weighted = hybrid_collection.hybrid_search(
        [dense_req, sparse_req],
        WeightedRanker(0.7, 0.3),   # dense 权重 0.7，sparse 权重 0.3
        limit=3,
        output_fields=["text"],
    )
    print("\n--- 7-A WeightedRanker（dense:0.7, sparse:0.3）---")
    for hit in results_weighted[0]:
        print(f"  · score={hit.distance:.4f}  text={hit.entity.get('text')}")

    # ── 7-B RRFRanker：倒数排名融合 ──
    results_rrf = hybrid_collection.hybrid_search(
        [dense_req, sparse_req],
        RRFRanker(k=60),   # RRF 的平滑参数
        limit=3,
        output_fields=["text"],
    )
    print("\n--- 7-B RRFRanker（k=60）---")
    for hit in results_rrf[0]:
        print(f"  · score={hit.distance:.4f}  text={hit.entity.get('text')}")

    print("\n结论：Milvus 原生 Hybrid Search 把'稠密+稀疏'放在一个 collection 里，")
    print("      一次 hybrid_search 调用完成融合，比 Chroma 外挂 BM25 + Ensemble 更高效、更原生。")

    # 清理 hybrid collection
    utility.drop_collection(hybrid_collection_name)


# =============================================================================
# Part 8 · LangChain 集成（langchain-milvus 对比 Chroma）
# =============================================================================
# langchain-milvus 提供了和 langchain-chroma 几乎相同的 API
# 切换成本极低：Chroma(...) → Milvus(...)，其余 retriever / from_documents 接口一致
#
# 但 LangChain 封装隐藏了底层细节（schema、索引、partition），
# 生产环境建议直接用 pymilvus 原生 API（前面 Part 1-7 演示的）
# =============================================================================

def demo_langchain_milvus() -> None:
    """演示 LangChain + Milvus 的集成方式（对照 Chroma 写法）。"""
    print("\n" + "=" * 60)
    print("Part 8 · LangChain 集成（langchain-milvus vs langchain-chroma）")
    print("=" * 60)

    try:
        from langchain_milvus import Milvus
    except ImportError:
        print("⚠️  未安装 langchain-milvus，请运行：uv add langchain-milvus")
        print("   下面只展示代码对比，不实际执行。")

    print("""
# ── Chroma 写法（你现在用的）──
from langchain_chroma import Chroma

vectorstore = Chroma(
    collection_name="rag_agent",
    embedding_function=embeddings,
    persist_directory="./.rag/chroma",       # 本地文件夹
)
vectorstore.add_texts(["文本1", "文本2"])
results = vectorstore.similarity_search("query", k=3)


# ── Milvus 等价写法 ──
from langchain_milvus import Milvus

vectorstore = Milvus(
    collection_name="rag_agent",
    embedding_function=embeddings,
    connection_args={
        "uri": "http://localhost:19530",     # 或 Zilliz Cloud endpoint
        # "token": "user:password",          # Zilliz Cloud 需要
    },
    index_params={                            # 显式指定索引
        "index_type": "HNSW",
        "metric_type": "COSINE",
        "params": {"M": 16, "efConstruction": 200},
    },
    auto_id=True,
)
vectorstore.add_texts(["文本1", "文本2"])
results = vectorstore.similarity_search("query", k=3)


# ── Milvus 独有：标量过滤表达式（Chroma 做不到）──
results = vectorstore.similarity_search(
    query="如何部署 Milvus",
    k=5,
    expr='source == "docs/milvus_guide.pdf" and page < 10',  # 标量过滤
)
""")

    print("结论：langchain-milvus 接口和 langchain-chroma 几乎一致，切换成本低；")
    print("      但生产环境推荐用 pymilvus 原生 API，能用到 schema / partition / hybrid_search 全部能力。")


# =============================================================================
# 清理：删除演示用的 collection
# =============================================================================

def cleanup() -> None:
    """删除演示 collection，保持 Milvus 干净。"""
    if not HAS_PYMILVUS:
        return
    if utility.has_collection(COLLECTION_NAME):
        utility.drop_collection(COLLECTION_NAME)
        print(f"\n🧹 已清理 collection：{COLLECTION_NAME}")
    try:
        connections.disconnect("default")
        print("🧹 已断开 Milvus 连接")
    except Exception:
        pass


# =============================================================================
# 入口
# =============================================================================
# 运行顺序：
#   Part 1 连接 → Part 2 建表 → Part 3 建索引 → Part 4 写入
#   → Part 5 检索+过滤 → Part 6 Partition → Part 7 Hybrid Search → Part 8 LangChain
#
# 如果没有 Milvus 环境，Part 1-7 会提示如何部署；
# Part 8 只展示代码对比，不需要连接也能看。
# =============================================================================

if __name__ == "__main__":
    # ── 始终展示 Part 8 的代码对比（不需要 Milvus 连接）──
    demo_langchain_milvus()

    # ── 以下需要 Milvus / Zilliz Cloud 环境 ──
    if not MILVUS_URI:
        print("\n" + "!" * 60)
        print("未配置 MILVUS_URI，Part 1-7 跳过。")
        print("请按文件顶部说明部署 Milvus（Docker 或 Zilliz Cloud），")
        print("并在 .env 中配置 MILVUS_URI 和 MILVUS_TOKEN 后重新运行。")
        print("!" * 60)
    else:
        try:
            demo_connect_milvus()
            collection = demo_create_collection()
            demo_create_index(collection)
            records = demo_insert_and_upsert(collection)
            demo_search_with_filter(collection, records)
            demo_partition(collection, records)
            demo_hybrid_search(records)
        finally:
            cleanup()
