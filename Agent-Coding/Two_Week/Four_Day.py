"""
数据处理：Unstructured.io 解析复杂文档

涵盖：
  Part 1 · Unstructured 基础：partition 函数与元素类型
  Part 2 · 策略对比：fast vs hi_res（速度与精度的权衡）
  Part 3 · 表格结构化保留（Table 元素 → Markdown 表格）
  Part 4 · 图片提取与 OCR（扫描件、图片型 PDF）
  Part 5 · 多格式统一处理（PDF / Word / HTML / 邮件）
  Part 6 · 按标题语义切分（chunk_by_title，对比 RecursiveCharacterTextSplitter）
  Part 7 · LangChain 集成（UnstructuredLoader vs PyPDFLoader）
  Part 8 · 生产级数据流水线（混合 Loader 策略 + 元数据增强）

运行前置条件：
  uv add "unstructured[all-docs]"
  # all-docs 会装上 PDF / Word / Excel / PPT / HTML 等全部解析依赖
  # 注意：hi_res 模式需要 detectron2 等模型权重，首次运行会下载约 1GB

环境变量（在 RAG-Agent-Coding/.env 文件中配置）：
  OPENAI_API_KEY=...
  OPENAI_BASE_URL=https://...
  OPENAI_EMBEDDING_API_BASE=https://...
  RAG_AGENT_MODEL=...
  RAG_AGENT_EMBEDDING_MODEL=...
  # 可选：使用 Unstructured Serverless API（免本地依赖）
  # UNSTRUCTURED_API_KEY=...
  # UNSTRUCTURED_API_URL=https://api.unstructured.io

整体对比：
  PyPDFLoader / TextLoader（你现在用的）
    → 提取"一坨字符串"，丢失结构，表格错乱，多栏交叉，无 OCR

  Unstructured.io
    → 返回"带类型的元素列表"（Title / NarrativeText / Table / Image / ListItem）
    → 保留表格结构、支持 OCR、多栏正确顺序、25+ 文件格式统一接口
    → 让 RAG 切分能按语义边界（标题）而非字符数硬切

核心概念：Document Elements
  ┌──────────────────────┬──────────────────────────────────────┐
  │ 元素类型 (category)    │ 含义                                  │
  ├──────────────────────┼──────────────────────────────────────┤
  │ Title                │ 标题（章节、小节）                      │
  │ NarrativeText        │ 正文段落                              │
  │ ListItem             │ 列表项                                │
  │ Table                │ 表格（保留行列结构，输出 HTML）          │
  │ Header / Footer      │ 页眉页脚                              │
  │ Image                │ 图片                                  │
  │ Caption              │ 图表说明                              │
  │ UncategorizedText    │ 未分类文本                            │
  └──────────────────────┴──────────────────────────────────────┘
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from dotenv import load_dotenv

# ── 加载环境变量 ──────────────────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_DIR / ".env")

# ── 工作目录 ──────────────────────────────────────────────────────────────────
KNOWLEDGE_DIR = PROJECT_DIR / "knowledge"
SAMPLE_DIR = KNOWLEDGE_DIR / "unstructured_samples"
OUTPUT_DIR = PROJECT_DIR / ".rag" / "unstructured_output"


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
# 依赖检查：unstructured 是否安装
# =============================================================================

try:
    from unstructured.partition.auto import partition
    from unstructured.chunking.title import chunk_by_title
    HAS_UNSTRUCTURED = True
except ImportError:
    HAS_UNSTRUCTURED = False


def _ensure_unstructured() -> None:
    """如果没有安装 unstructured，给出清晰的安装提示。"""
    if not HAS_UNSTRUCTURED:
        raise SystemExit(
            "未安装 unstructured，请运行：\n"
            '  uv add "unstructured[all-docs]"\n\n'
            "unstructured 是非结构化文档解析库，支持 PDF/Word/Excel/PPT/HTML 等 25+ 格式。\n"
            "all-docs 会安装全部格式的解析依赖（pypdf, python-docx, python-pptx 等）。"
        )


# =============================================================================
# 准备工作：创建演示用文档样本
# =============================================================================
# Unstructured 的能力需要"复杂文档"来体现
# 这里创建一个含标题、段落、表格、列表的模拟文档
# =============================================================================

def build_sample_documents() -> dict[str, Path]:
    """创建演示用的文档样本（Markdown / 纯文本 / HTML）。"""
    print("\n" + "=" * 60)
    print("准备工作：创建演示用文档样本")
    print("=" * 60)

    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    samples: dict[str, Path] = {}

    # ── 样本 1：结构化 Markdown（含标题、段落、表格、列表）──
    md_path = SAMPLE_DIR / "report.md"
    md_path.write_text(
        "# RAG 系统架构报告\n\n"
        "## 一、概述\n\n"
        "检索增强生成（RAG）是一种结合检索和生成的技术。"
        "它通过从外部知识库检索相关文档，增强 LLM 的回答质量。\n\n"
        "## 二、核心组件\n\n"
        "RAG 系统包含以下核心组件：\n\n"
        "- 文档加载器：负责解析 PDF、Word 等多种格式\n"
        "- 文本切分器：将长文档切分为语义连贯的 chunk\n"
        "- 向量数据库：存储文档向量，支持相似度检索\n"
        "- 检索器：根据查询检索最相关的文档片段\n"
        "- 生成器：基于检索结果生成最终回答\n\n"
        "## 三、性能对比\n\n"
        "| 方案 | 准确率 | 延迟 | 成本 |\n"
        "|------|--------|------|------|\n"
        "| Naive RAG | 65% | 低 | 低 |\n"
        "| Advanced RAG | 82% | 中 | 中 |\n"
        "| Modular RAG | 90% | 高 | 高 |\n\n"
        "## 四、总结\n\n"
        "选择 RAG 方案时需权衡准确率、延迟和成本三个维度。\n",
        encoding="utf-8",
    )
    samples["markdown"] = md_path

    # ── 样本 2：HTML（含表格和结构化标签）──
    html_path = SAMPLE_DIR / "article.html"
    html_path.write_text(
        "<html><body>"
        "<h1>向量数据库选型指南</h1>"
        "<h2>主流方案对比</h2>"
        "<p>选择向量数据库时，需要考虑数据规模、查询延迟、成本等因素。</p>"
        "<table><tr><th>数据库</th><th>类型</th><th>适用规模</th></tr>"
        "<tr><td>Chroma</td><td>嵌入式</td><td>原型</td></tr>"
        "<tr><td>Milvus</td><td>分布式</td><td>生产</td></tr>"
        "<tr><td>Pinecone</td><td>托管云</td><td>中小规模</td></tr>"
        "</table>"
        "<h2>选型建议</h2>"
        "<ul><li>学习阶段：Chroma</li>"
        "<li>生产环境：Milvus</li>"
        "<li>快速上线：Pinecone</li></ul>"
        "</body></html>",
        encoding="utf-8",
    )
    samples["html"] = html_path

    # ── 样本 3：纯文本（模拟简单文档）──
    txt_path = SAMPLE_DIR / "notes.txt"
    txt_path.write_text(
        "LangChain 开发笔记\n\n"
        "LangChain 是一个用于构建 LLM 应用的框架。\n"
        "核心概念包括：Chain、Agent、Memory、Tool。\n\n"
        "Chain 是将多个组件串联的管道。\n"
        "Agent 是能自主决策调用工具的智能体。\n"
        "Memory 用于维护对话历史。\n"
        "Tool 是 Agent 可以调用的外部能力。\n",
        encoding="utf-8",
    )
    samples["text"] = txt_path

    print(f"✅ 已创建 {len(samples)} 个演示文档：")
    for name, path in samples.items():
        print(f"   · {name:10s} → {path.relative_to(PROJECT_DIR)}")

    return samples


# =============================================================================
# Part 1 · Unstructured 基础：partition 函数与元素类型
# =============================================================================
# partition 是 unstructured 的核心 API：
#   from unstructured.partition.auto import partition
#   elements = partition("document.pdf")
#
# 它会根据文件扩展名自动路由到对应的解析器（partition_pdf / partition_docx / ...）
# 返回的是 Element 列表，每个 Element 有：
#   .category  —— 元素类型（Title / NarrativeText / Table / ListItem ...）
#   .text      —— 文本内容
#   .metadata  —— 元数据（页码、文件名、坐标等）
#
# 对比 PyPDFLoader：
#   PyPDFLoader.load() 返回 list[Document]，每个 Document 是"一页的纯文本"
#   → 丢失标题/段落/表格等结构信息
# =============================================================================

def demo_partition_basics(samples: dict[str, Path]) -> None:
    """演示 partition 函数的基本用法和元素类型。"""
    print("\n" + "=" * 60)
    print("Part 1 · partition 基础与元素类型")
    print("=" * 60)

    _ensure_unstructured()

    md_path = samples["markdown"]

    # ── 用 partition 解析 Markdown ──
    elements = partition(str(md_path))

    print(f"文件：{md_path.name}")
    print(f"解析出 {len(elements)} 个元素\n")

    # ── 逐个展示元素类型和内容 ──
    print("元素列表：")
    for i, el in enumerate(elements):
        text_preview = el.text[:60].replace("\n", " ") + ("..." if len(el.text) > 60 else "")
        print(f"  [{i:2d}] {el.category:20s} │ {text_preview}")

    # ── 统计各类型元素数量 ──
    from collections import Counter
    category_counts = Counter(el.category for el in elements)
    print(f"\n元素类型统计：")
    for category, count in category_counts.most_common():
        print(f"   · {category:20s} × {count}")

    # ── 对比 PyPDFLoader 的输出 ──
    print(f"\n--- 对比 PyPDFLoader（你现在用的方式）---")
    from langchain_community.document_loaders import TextLoader
    docs = TextLoader(str(md_path), autodetect_encoding=True).load()
    print(f"TextLoader 返回 {len(docs)} 个 Document，page_content 前 200 字：")
    print(f"  {docs[0].page_content[:200]}...")
    print(f"\n结论：TextLoader 返回'一坨字符串'，丢失了标题/表格/列表等结构信息；")
    print(f"      Unstructured 返回带类型的元素列表，保留了文档结构。")


# =============================================================================
# Part 2 · 策略对比：fast vs hi_res
# =============================================================================
# partition 的 strategy 参数决定了解析的精度和速度：
#
#   fast    —— 纯文本提取，速度快，但丢失结构（接近 PyPDF 的效果）
#   hi_res  —— 用布局分析模型（detectron2）识别文档布局，准确但慢
#
# 选型建议：
#   纯文本 / Markdown        → fast（甚至不需要 unstructured，TextLoader 足矣）
#   PDF 含表格 / 多栏 / 图片  → hi_res（必须用，否则结构会错乱）
#   扫描件 / 图片型 PDF      → hi_res + OCR（必须用 hi_res 才能触发 OCR）
#
# hi_res 的代价：
#   1. 首次运行需下载模型权重（约 1GB）
#   2. 推理速度慢（依赖 torch + detectron2）
#   3. Apple Silicon / Windows 上安装可能有问题
# =============================================================================

def demo_strategy_comparison(samples: dict[str, Path]) -> None:
    """对比 fast 和 hi_res 两种解析策略。"""
    print("\n" + "=" * 60)
    print("Part 2 · 策略对比：fast vs hi_res")
    print("=" * 60)

    _ensure_unstructured()

    md_path = samples["html"]  # 用 HTML 演示，因为 HTML 有明确结构

    # ── fast 模式 ──
    print("--- fast 模式（纯文本提取，速度快）---")
    elements_fast = partition(str(md_path), strategy="fast")
    for el in elements_fast[:8]:
        print(f"  · [{el.category:20s}] {el.text[:50]}")

    # ── hi_res 模式 ──
    # 注意：hi_res 需要额外依赖，如果环境不支持会自动降级
    print("\n--- hi_res 模式（布局分析，精度高）---")
    try:
        elements_hires = partition(
            str(md_path),
            strategy="hi_res",
            infer_table_structure=True,  # 保留表格结构
        )
        for el in elements_hires[:8]:
            print(f"  · [{el.category:20s}] {el.text[:50]}")
    except Exception as e:
        print(f"  ⚠️ hi_res 模式运行失败：{e}")
        print(f"  这通常是因为 detectron2 等模型依赖未安装或环境不支持。")
        print(f"  生产环境推荐使用 Unstructured Serverless API（见 Part 8）。")

    print(f"\n选型建议：")
    print(f"  · 纯文本 / Markdown    → fast（甚至 TextLoader 就够了）")
    print(f"  · PDF 含表格 / 多栏     → hi_res（必须用，否则结构错乱）")
    print(f"  · 扫描件 / 图片型 PDF  → hi_res + OCR")


# =============================================================================
# Part 3 · 表格结构化保留
# =============================================================================
# 这是 Unstructured 最有价值的能力之一。
#
# PyPDFLoader 遇到表格：
#   → 表格变成一堆换行文本，行列关系完全丢失
#   → LLM 拿到的是 "方案 准确率 延迟 成本 Naive RAG 65% 低 低 Advanced RAG..."
#
# Unstructured 遇到表格：
#   → 识别为 Table 元素，text 字段是 HTML <table> 字符串
#   → 可以转成 Markdown 表格嵌入向量库，LLM 能正确理解行列关系
# =============================================================================

def demo_table_extraction(samples: dict[str, Path]) -> None:
    """演示表格的结构化提取。"""
    print("\n" + "=" * 60)
    print("Part 3 · 表格结构化保留")
    print("=" * 60)

    _ensure_unstructured()

    html_path = samples["html"]
    elements = partition(str(html_path))

    # ── 找出所有 Table 元素 ──
    tables = [el for el in elements if el.category == "Table"]

    if not tables:
        print("未找到表格元素（可能需要 hi_res 模式才能识别 HTML 中的表格）")
        print("下面展示 Markdown 文件中的表格解析：")
        md_elements = partition(str(samples["markdown"]))
        tables = [el for el in md_elements if el.category == "Table"]

    print(f"找到 {len(tables)} 个表格元素\n")

    for i, table_el in enumerate(tables):
        print(f"--- 表格 {i + 1} 原始 HTML ---")
        print(table_el.text[:500])
        print()

        # ── 将 HTML 表格转为 Markdown 格式（方便嵌入向量库）──
        try:
            import html2text
            converter = html2text.HTML2Text()
            converter.body_width = 0  # 不自动换行
            markdown_table = converter.handle(table_el.text).strip()
            print(f"--- 表格 {i + 1} 转为 Markdown ---")
            print(markdown_table)
        except ImportError:
            print(f"  （安装 html2text 可查看 Markdown 转换：uv add html2text）")

    print(f"\n结论：Unstructured 把表格识别为独立的 Table 元素，保留行列结构；")
    print(f"      PyPDFLoader 只能拿到一堆换行文本，行列关系完全丢失。")


# =============================================================================
# Part 4 · 图片提取与 OCR
# =============================================================================
# Unstructured 支持：
#   1. extract_images_in_pdf=True  → 提取 PDF 中的图片为单独文件
#   2. OCR                         → 对扫描件 / 图片型 PDF 做文字识别
#
# OCR 依赖 Tesseract（系统级安装 + 语言包）
#   brew install tesseract          # macOS
#   brew install tesseract-lang     # 语言包（含中文）
#
# 参数：
#   ocr_languages="chi_sim+eng"    → 中文+英文 OCR
#
# 适用场景：
#   扫描的合同 / 发票 / 手写笔记 / 图片型 PDF
# =============================================================================

def demo_ocr_and_images() -> None:
    """演示 OCR 和图片提取的配置方式（概念演示，需要扫描件样本）。"""
    print("\n" + "=" * 60)
    print("Part 4 · 图片提取与 OCR")
    print("=" * 60)

    _ensure_unstructured()

    # ── 创建一个模拟的"需要 OCR 的场景"说明 ──
    print("OCR 适用场景：")
    print("  · 扫描的合同 / 发票 / 手写笔记")
    print("  · 图片型 PDF（非文字版 PDF）")
    print("  · 截图中的文字提取")
    print()

    # ── 展示 OCR 配置代码（不实际运行，因为需要扫描件样本）──
    print("--- OCR 配置示例代码 ---")
    print("""
# 前置条件：安装 Tesseract
#   macOS:  brew install tesseract tesseract-lang
#   Ubuntu: sudo apt install tesseract-ocr tesseract-ocr-chi-sim

from unstructured.partition.auto import partition

# 对扫描件 PDF 做 OCR
elements = partition(
    "scanned_contract.pdf",
    strategy="hi_res",              # OCR 必须用 hi_res
    ocr_languages="chi_sim+eng",    # 中文 + 英文
    extract_images_in_pdf=True,     # 同时提取图片
)

# Image 元素会包含图片的 base64 或路径
for el in elements:
    if el.category == "Image":
        print(f"图片元素，metadata: {el.metadata}")
    elif el.category == "NarrativeText":
        print(f"OCR 识别的文字: {el.text}")
""")

    # ── 检查 Tesseract 是否可用 ──
    import shutil as shutil_mod
    tesseract = shutil_mod.which("tesseract")
    if tesseract:
        print(f"✅ 检测到 Tesseract：{tesseract}")
        print("   可以运行 OCR 相关代码")
    else:
        print("⚠️  未检测到 Tesseract")
        print("   macOS 安装：brew install tesseract tesseract-lang")

    print(f"\n结论：OCR 是 Unstructured 对 PyPDF 的降维打击能力——")
    print(f"      PyPDF 完全无法处理扫描件，Unstructured + Tesseract 可以。")


# =============================================================================
# Part 5 · 多格式统一处理
# =============================================================================
# Unstructured 的 partition 函数通过 partition.auto 自动路由：
#
#   partition("file.pdf")  → partition_pdf
#   partition("file.docx") → partition_docx
#   partition("file.xlsx") → partition_xlsx
#   partition("file.pptx") → partition_pptx
#   partition("file.html") → partition_html
#   partition("file.eml")  → partition_email
#   partition("file.png")  → partition_image（OCR）
#   ... 25+ 种格式
#
# 这意味着你的 RAG 系统不需要为每种格式写不同的 Loader
# 一个 partition 函数搞定所有格式——这是生产环境的巨大优势
# =============================================================================

def demo_multi_format(samples: dict[str, Path]) -> None:
    """演示多格式统一处理。"""
    print("\n" + "=" * 60)
    print("Part 5 · 多格式统一处理")
    print("=" * 60)

    _ensure_unstructured()

    all_elements_by_format: dict[str, list] = {}

    for name, path in samples.items():
        print(f"\n--- 解析 {name} 文件：{path.name} ---")
        elements = partition(str(path))
        all_elements_by_format[name] = elements

        from collections import Counter
        category_counts = Counter(el.category for el in elements)
        print(f"  元素数：{len(elements)}，类型分布：{dict(category_counts)}")

    # ── 对比 LangChain 需要 N 个 Loader ──
    print(f"\n--- 对比：LangChain 的传统方式需要 N 个 Loader ---")
    print("""
# 传统方式：每种格式一个 Loader，代码冗余
from langchain_community.document_loaders import (
    PyPDFLoader,        # PDF
    TextLoader,         # .txt / .md
    UnstructuredHTMLLoader,  # HTML
    Docx2txtLoader,     # Word
    ...                 # 每种格式都要找对应的 Loader
)

loaders = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".html": UnstructuredHTMLLoader,
    ".docx": Docx2txtLoader,
}
# 还要处理各 Loader 返回格式不一致的问题……

# Unstructured 方式：一个 partition 搞定所有
from unstructured.partition.auto import partition
elements = partition("任意格式文件")  # 自动路由
""")

    print("结论：Unstructured 的 partition.auto 统一了 25+ 种格式的解析接口，")
    print("      生产环境不需要为每种格式维护单独的 Loader。")


# =============================================================================
# Part 6 · 按标题语义切分（chunk_by_title）
# =============================================================================
# 这是 Unstructured 对 RAG 质量提升最大的功能。
#
# 你现在用的 RecursiveCharacterTextSplitter：
#   按字符数硬切（chunk_size=120, chunk_overlap=20）
#   问题：可能把"第三章 营收分析"从中间截断，语义断裂
#
# Unstructured 的 chunk_by_title：
#   遇到新的 Title 元素就开新 chunk
#   每个 chunk 是一个完整的"小节"，语义完整
#   太短的章节自动合并（combine_text_under_n_chars）
#
# 效果对比：
#   字符硬切 → chunk 可能包含"第二章末尾 + 第三章标题 + 第三章开头"，语义混乱
#   标题切分 → chunk 就是完整的"第三章"，LLM 拿到的上下文是完整的
# =============================================================================

def demo_chunk_by_title(samples: dict[str, Path]) -> None:
    """对比 RecursiveCharacterTextSplitter 和 chunk_by_title 的切分效果。"""
    print("\n" + "=" * 60)
    print("Part 6 · 按标题语义切分（chunk_by_title）")
    print("=" * 60)

    _ensure_unstructured()

    md_path = samples["markdown"]
    elements = partition(str(md_path))

    # ── 6-A 传统方式：RecursiveCharacterTextSplitter 按字符数硬切 ──
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_core.documents import Document

    full_text = "\n\n".join(el.text for el in elements)
    traditional_splitter = RecursiveCharacterTextSplitter(
        chunk_size=150, chunk_overlap=20
    )
    traditional_chunks = traditional_splitter.split_text(full_text)

    print("--- 6-A 传统切分：RecursiveCharacterTextSplitter（chunk_size=150）---")
    print(f"  切出 {len(traditional_chunks)} 个 chunk：")
    for i, chunk in enumerate(traditional_chunks):
        preview = chunk[:80].replace("\n", " ")
        print(f"  [{i}] {preview}...")

    # ── 6-B Unstructured 方式：chunk_by_title 按标题语义切分 ──
    semantic_chunks = chunk_by_title(
        elements,
        max_characters=150,
        new_after_n_chars=120,
        combine_text_under_n_chars=50,  # 太短的章节合并到上一个
    )

    print(f"\n--- 6-B 语义切分：chunk_by_title ---")
    print(f"  切出 {len(semantic_chunks)} 个 chunk：")
    for i, chunk in enumerate(semantic_chunks):
        # 每个 chunk 可能包含多个元素
        categories = [el.category for el in chunk.elements]
        preview = chunk.text[:80].replace("\n", " ")
        print(f"  [{i}] (类型: {categories}) {preview}...")

    # ── 转为 LangChain Document 格式 ──
    print(f"\n--- 6-C 转为 LangChain Document ---")
    docs = []
    for chunk in semantic_chunks:
        doc = Document(
            page_content=chunk.text,
            metadata={
                "source": md_path.name,
                "categories": [el.category for el in chunk.elements],
                "page_number": getattr(chunk.metadata, "page_number", None),
            },
        )
        docs.append(doc)
    print(f"  转换出 {len(docs)} 个 LangChain Document")
    for i, doc in enumerate(docs):
        print(f"  [{i}] metadata.categories={doc.metadata['categories']}")

    print(f"\n结论：chunk_by_title 以标题为边界切分，每个 chunk 是完整小节；")
    print(f"      RecursiveCharacterTextSplitter 按字符数硬切，可能截断语义。")
    print(f"      生产级 RAG 推荐用 chunk_by_title 提升检索质量。")


# =============================================================================
# Part 7 · LangChain 集成（UnstructuredLoader vs PyPDFLoader）
# =============================================================================
# LangChain 提供了 UnstructuredLoader，封装了 unstructured 库
# 可以无缝替换 PyPDFLoader / TextLoader
#
# 好处：返回 LangChain Document 格式，和现有 RAG 管道兼容
# 代价：隐藏了底层 Element 的类型信息（被塞到 metadata 里）
#       生产环境如果需要精细控制，建议直接用 unstructured 原生 API
# =============================================================================

def demo_langchain_integration(samples: dict[str, Path]) -> None:
    """演示 LangChain + UnstructuredLoader 的集成方式。"""
    print("\n" + "=" * 60)
    print("Part 7 · LangChain 集成（UnstructuredLoader）")
    print("=" * 60)

    try:
        from langchain_community.document_loaders import UnstructuredLoader
    except ImportError:
        print("⚠️  无法导入 UnstructuredLoader，展示代码对比：")
        UnstructuredLoader = None

    md_path = samples["markdown"]

    if UnstructuredLoader:
        # ── 用 UnstructuredLoader 加载文档 ──
        loader = UnstructuredLoader(
            str(md_path),
            strategy="fast",            # 或 "hi_res"
            # infer_table_structure=True,  # 保留表格结构（hi_res 模式）
        )
        docs = loader.load()

        print(f"文件：{md_path.name}")
        print(f"UnstructuredLoader 返回 {len(docs)} 个 Document：")
        for i, doc in enumerate(docs[:8]):
            category = doc.metadata.get("category", "N/A")
            preview = doc.page_content[:60].replace("\n", " ")
            print(f"  [{i}] category={category:20s} │ {preview}...")

    # ── 代码对比：PyPDFLoader vs UnstructuredLoader ──
    print(f"\n--- 代码对比 ---")
    print("""
# PyPDFLoader（你现在用的，只支持 PDF，丢失结构）
from langchain_community.document_loaders import PyPDFLoader
loader = PyPDFLoader("document.pdf")
docs = loader.load()  # 每个 Document 是"一页的纯文本"，表格/标题全丢

# UnstructuredLoader（支持 25+ 格式，保留结构）
from langchain_community.document_loaders import UnstructuredLoader
loader = UnstructuredLoader(
    "document.pdf",           # 或 .docx / .html / .eml / ...
    strategy="hi_res",        # 高精度模式
    infer_table_structure=True,
)
docs = loader.load()  # 每个 Document 带有 metadata.category（Title/Table/...）
""")

    print("结论：UnstructuredLoader 接口和 PyPDFLoader 一致，但保留了元素类型；")
    print("      生产环境建议直接用 unstructured 原生 API（前面 Part 1-6 演示的），")
    print("      能用到 chunk_by_title 等高级功能。")


# =============================================================================
# Part 8 · 生产级数据流水线
# =============================================================================
# 一个完整的、生产级 RAG 数据处理流水线：
#
#   原始文档（多格式）
#     ↓
#   [partition] 解析为 Elements（保留标题/表格/列表结构）
#     ↓
#   [chunk_by_title] 按标题语义切分为 chunks
#     ↓
#   [元数据增强] 给每个 chunk 打上 source / page / categories / content_hash
#     ↓
#   [表格特殊处理] Table 元素 → 转 Markdown 单独成 chunk
#     ↓
#   [写入向量库] embedding + 写入 Milvus / Chroma
#
# 混合 Loader 策略（生产推荐）：
#   .md / .txt → TextLoader（快，这些格式不需要结构化解析）
#   .pdf / .docx / .pptx → Unstructured hi_res（需要结构化解析）
#   扫描件 → Unstructured hi_res + OCR
# =============================================================================

def demo_production_pipeline(samples: dict[str, Path]) -> None:
    """演示生产级数据处理流水线。"""
    print("\n" + "=" * 60)
    print("Part 8 · 生产级数据流水线")
    print("=" * 60)

    _ensure_unstructured()

    from langchain_core.documents import Document
    import hashlib

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_chunks: list[Document] = []

    # ── 混合 Loader 策略：根据文件类型选择解析方式 ──
    SIMPLE_EXTENSIONS = {".md", ".txt", ".rst", ".log"}
    COMPLEX_EXTENSIONS = {".pdf", ".docx", ".doc", ".pptx", ".html", ".htm"}

    for name, path in samples.items():
        ext = path.suffix.lower()
        print(f"\n处理 {path.name}（扩展名 {ext}）...")

        if ext in SIMPLE_EXTENSIONS:
            # 简单格式用 TextLoader（快）
            from langchain_community.document_loaders import TextLoader
            docs = TextLoader(str(path), autodetect_encoding=True).load()
            print(f"  → TextLoader 加载，{len(docs)} 个 Document")

            # 即使是简单格式，也可以用 unstructured 解析以获取元素类型
            elements = partition(str(path))
            chunks = chunk_by_title(elements, max_characters=300, combine_text_under_n_chars=100)

            for chunk in chunks:
                content_hash = hashlib.sha1(chunk.text.encode()).hexdigest()[:12]
                doc = Document(
                    page_content=chunk.text,
                    metadata={
                        "source": path.name,
                        "extension": ext,
                        "categories": [el.category for el in chunk.elements],
                        "content_hash": content_hash,  # 用于增量更新
                    },
                )
                all_chunks.append(doc)

        elif ext in COMPLEX_EXTENSIONS:
            # 复杂格式用 Unstructured（保留结构）
            elements = partition(
                str(path),
                strategy="fast",  # 生产用 "hi_res"
                infer_table_structure=True,
            )
            print(f"  → Unstructured 解析，{len(elements)} 个元素")

            chunks = chunk_by_title(elements, max_characters=300, combine_text_under_n_chars=100)

            for chunk in chunks:
                content_hash = hashlib.sha1(chunk.text.encode()).hexdigest()[:12]
                categories = [el.category for el in chunk.elements]

                # 表格特殊处理：Table 元素单独成 chunk
                doc = Document(
                    page_content=chunk.text,
                    metadata={
                        "source": path.name,
                        "extension": ext,
                        "categories": categories,
                        "content_hash": content_hash,
                        "is_table": "Table" in categories,  # 标记表格 chunk
                    },
                )
                all_chunks.append(doc)
        else:
            print(f"  ⚠️ 不支持的格式：{ext}，跳过")

    # ── 流水线产出统计 ──
    print(f"\n{'=' * 60}")
    print(f"流水线产出统计：")
    print(f"  总 chunk 数：{len(all_chunks)}")
    table_chunks = [d for d in all_chunks if d.metadata.get("is_table")]
    print(f"  表格 chunk 数：{len(table_chunks)}")
    sources = set(d.metadata["source"] for d in all_chunks)
    print(f"  来源文件数：{len(sources)}")

    # ── 展示前几个 chunk ──
    print(f"\n前 5 个 chunk 预览：")
    for i, doc in enumerate(all_chunks[:5]):
        preview = doc.page_content[:80].replace("\n", " ")
        print(f"  [{i}] source={doc.metadata['source']:20s} "
              f"categories={doc.metadata['categories']}")

    # ── 下一站：写入向量库 ──
    print(f"\n下一步：将这些 chunk 写入向量库（Chroma 或 Milvus）")
    print(f"  · Chroma：vectorstore = Chroma.from_documents(all_chunks, embeddings)")
    print(f"  · Milvus：见 Three_Day.py 的 LangChain 集成部分")

    # ── 保存处理结果供后续使用 ──
    import json
    output_file = OUTPUT_DIR / "chunks_preview.json"
    serializable = [
        {
            "page_content": d.page_content[:200],
            "metadata": {k: v for k, v in d.metadata.items() if k != "categories"},
            "categories": d.metadata.get("categories", []),
        }
        for d in all_chunks
    ]
    output_file.write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✅ chunk 预览已保存到 {output_file.relative_to(PROJECT_DIR)}")

    print(f"\n结论：生产级数据处理流水线 = partition（解析）+ chunk_by_title（切分）")
    print(f"      + 元数据增强（source/hash/categories）+ 表格特殊处理")
    print(f"      + 混合 Loader 策略（简单格式用 TextLoader，复杂格式用 Unstructured）")


# =============================================================================
# 清理：删除演示文件（可选，默认保留方便重看）
# =============================================================================

def cleanup() -> None:
    """清理演示文件。"""
    # 默认不清理，保留样本文件方便重复学习
    # 如需清理，取消下面的注释
    # if SAMPLE_DIR.exists():
    #     shutil.rmtree(SAMPLE_DIR)
    # if OUTPUT_DIR.exists():
    #     shutil.rmtree(OUTPUT_DIR)
    pass


# =============================================================================
# 入口
# =============================================================================
# 运行顺序：
#   准备样本 → Part 1 基础 → Part 2 策略对比 → Part 3 表格
#   → Part 4 OCR → Part 5 多格式 → Part 6 语义切分
#   → Part 7 LangChain 集成 → Part 8 生产流水线
# =============================================================================

if __name__ == "__main__":
    samples = build_sample_documents()

    if not HAS_UNSTRUCTURED:
        print("\n" + "!" * 60)
        print('未安装 unstructured，请运行：uv add "unstructured[all-docs]"')
        print("安装后重新运行，即可体验 Part 1-8 的全部功能。")
        print("!" * 60)
        print("\n下面展示 Part 7 的代码对比（不需要 unstructured）：")
        demo_langchain_integration(samples)
    else:
        try:
            demo_partition_basics(samples)
            demo_strategy_comparison(samples)
            demo_table_extraction(samples)
            demo_ocr_and_images()
            demo_multi_format(samples)
            demo_chunk_by_title(samples)
            demo_langchain_integration(samples)
            demo_production_pipeline(samples)
        finally:
            cleanup()
