# RAG-Agent

一个基于 Python + LangChain 构建的本地 RAG Agent 项目，面向工程实践，提供以下能力：

- 本地知识库加载与索引
- 基于 Chroma 的持久化向量检索
- 基于 LangChain `create_agent()` 的 Agent 问答
- 基于 SQLite Checkpointer 的线程级会话记忆
- 命令行索引、单轮问答、交互式对话

## 项目目标

这个项目的目标不是只做一个最小化 Demo，而是先搭出一个可持续演进的 RAG Agent 基础骨架，方便后续继续补充：

- 混合检索
- Rerank
- 元数据过滤
- 长期记忆
- API 服务化
- 在线评测与观测

## 技术栈

- Python 3.10+
- LangChain 1.0+
- LangGraph Checkpointer
- Chroma
- OpenAI / LangChain OpenAI
- Pydantic
- python-dotenv

## 项目结构设计

```text
RAG-Agent/
├── .env.example                  # 环境变量模板
├── .gitignore                    # 忽略运行产物
├── README.md                     # 项目说明文档
├── pyproject.toml                # 项目依赖与打包配置
├── knowledge/                    # 本地知识库目录
│   └── .gitkeep
└── src/
    └── rag_agent/
        ├── __init__.py
        ├── __main__.py           # 支持 python -m rag_agent 启动
        ├── agent.py              # RAG Agent 运行时与 Tool 封装
        ├── cli.py                # 命令行入口：index / ask / chat
        ├── config.py             # 配置加载、路径解析、参数校验
        ├── ingestion.py          # 文档发现、加载、切分
        └── store.py              # 向量库管理、索引构建、增量跳过
```

## 核心架构说明

### 1. 配置层

`config.py` 负责：

- 从 `.env` 读取运行配置
- 统一解析知识库目录、向量库存储路径、checkpoint 路径
- 校验 chunk、retrieval 等关键参数

当前默认配置包括：

- 模型：`openai:gpt-4.1-mini`
- Embedding：`text-embedding-3-small`
- Chunk Size：`1000`
- Chunk Overlap：`200`
- Retrieval K：`4`
- Retrieval Fetch K：`12`

### 2. 数据摄取层

`ingestion.py` 负责知识库文档处理：

- 扫描 `knowledge/` 目录
- 支持加载以下文件类型：
  - `.md`
  - `.txt`
  - `.rst`
  - `.log`
  - `.pdf`
- 使用 `RecursiveCharacterTextSplitter` 做切分
- 为每个 chunk 补充元数据：
  - `source`
  - `file_name`
  - `extension`
  - `start_index`
  - `chunk_id`

这一层采用的是比较稳妥的通用 RAG 实践：

- 结构友好的递归切分
- 合理的 chunk overlap
- chunk 元数据可追踪

### 3. 存储与索引层

`store.py` 负责：

- 初始化本地 Chroma 向量库
- 通过 `OpenAIEmbeddings` 生成向量
- 将切分后的文档写入 Chroma
- 将索引目录持久化到 `.rag/chroma`
- 将知识库快照持久化到 `.rag/index_manifest.json`

当前实现了一个轻量的“增量跳过”机制：

- 读取 `knowledge/` 下文件内容 hash
- 如果文件集合和内容都没有变化，则跳过重复索引
- 如果执行 `--rebuild`，则强制重建索引

### 4. 检索与 Agent 层

`agent.py` 负责：

- 基于 LangChain `create_agent()` 创建 Agent
- 将知识检索封装为 `search_knowledge_base` tool
- 使用 Chroma `as_retriever()` 创建 Retriever
- 使用 `MMR` 检索策略，尽量减少重复片段
- 要求 Agent 优先基于检索结果回答
- 通过中间件做基础 tool error handling

当前 Agent 的系统约束是：

- 回答事实类问题前优先调用知识检索工具
- 仅根据检索上下文回答
- 上下文不足时明确说明不知道
- 使用 `[source: <file_name>]` 形式进行来源引用

### 5. 会话记忆层

项目当前使用 SQLite Checkpointer 保存线程级短期记忆：

- 存储位置：`.rag/checkpoints.sqlite`
- 依赖 `thread_id` 区分不同会话线程
- 适合多轮对话中的上下文延续

这属于短期记忆，不等同于长期用户记忆。后续如果需要做长期记忆，建议新增独立的 Memory Store，而不是把所有对话直接混入知识库向量索引。

## 开发指南

### 环境要求

- Python 3.10 或更高版本
- 可用的 OpenAI API Key

### 1. 创建虚拟环境

```bash
cd /Users/skyler/Documents/personal/agent-learn/RAG-Agent
python3 -m venv .venv
source .venv/bin/activate
```

### 2. 安装依赖

```bash
pip install -e .
```

如果只是想用普通方式安装，也可以：

```bash
pip install .
```

### 3. 配置环境变量

复制模板：

```bash
cp .env.example .env
```

然后至少配置：

```bash
OPENAI_API_KEY=your_api_key
```

如果你要开启 LangSmith tracing，也可以补充：

```bash
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_TRACING=true
```

## 环境变量说明

| 变量名 | 说明 | 默认值 |
|---|---|---|
| `OPENAI_API_KEY` | OpenAI API Key | 无 |
| `LANGSMITH_API_KEY` | LangSmith API Key | 无 |
| `LANGSMITH_TRACING` | 是否开启 LangSmith tracing | `false` |
| `RAG_AGENT_MODEL` | Agent 使用的模型 | `openai:gpt-4.1-mini` |
| `RAG_AGENT_EMBEDDING_MODEL` | Embedding 模型 | `text-embedding-3-small` |
| `RAG_AGENT_COLLECTION_NAME` | Chroma collection 名称 | `rag-agent-knowledge` |
| `RAG_AGENT_KNOWLEDGE_DIR` | 知识库目录 | `knowledge` |
| `RAG_AGENT_VECTOR_DB_DIR` | 向量库存储目录 | `.rag/chroma` |
| `RAG_AGENT_CHECKPOINTS_PATH` | SQLite checkpoint 路径 | `.rag/checkpoints.sqlite` |
| `RAG_AGENT_CHUNK_SIZE` | 文档切分大小 | `1000` |
| `RAG_AGENT_CHUNK_OVERLAP` | chunk 重叠大小 | `200` |
| `RAG_AGENT_RETRIEVAL_K` | 最终返回 chunk 数 | `4` |
| `RAG_AGENT_RETRIEVAL_FETCH_K` | MMR 初始候选数 | `12` |

## 知识库使用说明

将需要检索的知识文件放到 `knowledge/` 目录下。

支持示例：

```text
knowledge/
├── docs/
│   ├── intro.md
│   └── faq.txt
├── specs/
│   └── product.pdf
└── notes/
    └── design.rst
```

建议优先使用：

- Markdown 文档
- 结构清晰的文本文件
- 可提取文本的 PDF

不建议直接放入：

- 扫描版且无 OCR 的 PDF
- 大量格式混乱的日志
- 非 UTF-8 且内容异常的文本文件

## 运行指南

### 1. 构建知识索引

```bash
rag-agent index
```

强制全量重建：

```bash
rag-agent index --rebuild
```

输出示例：

```text
知识库索引完成。
files_indexed=3
chunks_indexed=28
skipped=False
```

### 2. 单轮提问

```bash
rag-agent ask "请总结知识库中的重点内容"
```

指定对话线程：

```bash
rag-agent ask "这个方案有哪些限制？" --thread-id demo
```

提问前强制重建索引：

```bash
rag-agent ask "什么是 RAG？" --rebuild-index
```

### 3. 交互式对话

```bash
rag-agent chat --thread-id demo
```

启动后可持续多轮对话，输入以下命令退出：

```text
exit
```

或：

```text
quit
```

### 4. 直接通过模块运行

如果你希望不依赖安装后的脚本入口，也可以这样运行：

```bash
PYTHONPATH=src python3 -m rag_agent.cli index
PYTHONPATH=src python3 -m rag_agent.cli ask "请介绍这个项目"
PYTHONPATH=src python3 -m rag_agent.cli chat --thread-id demo
```

## 推荐开发流程

建议按以下顺序开发和验证：

### 第一步：准备知识数据

- 将知识文档放到 `knowledge/`
- 尽量按主题分目录管理
- 使用更稳定的文件名，方便来源引用

### 第二步：构建索引

```bash
rag-agent index
```

### 第三步：做单轮验证

```bash
rag-agent ask "请基于知识库回答：项目支持哪些文件类型？"
```

### 第四步：做多轮验证

```bash
rag-agent chat --thread-id dev-test
```

重点观察：

- 是否能正确引用来源
- 是否确实使用知识库内容回答
- 多轮对话是否保留上下文
- 知识库更新后是否正确重建索引

## 当前工程实践亮点

这个版本已经落地了几项比较关键的 RAG 工程实践：

- **持久化向量库**：使用 Chroma 本地持久化，避免每次启动都重新嵌入
- **合理切分参数**：默认 `1000/200`，适合通用文本场景
- **统一 embedding 模型**：索引和查询使用同一个 embedding 模型
- **MMR 检索**：平衡相关性与多样性，降低重复 chunk
- **来源可追溯**：返回内容带 `source` 信息
- **会话级短期记忆**：基于 SQLite + `thread_id`
- **索引跳过机制**：知识库未变化时跳过重复构建

## 当前已知边界

这个版本是一个基础骨架，当前还没有实现以下能力：

- BM25 / Hybrid Retrieval
- Reranker 重排
- 元数据过滤检索
- 长期用户记忆
- Web API / FastAPI 服务封装
- 文档上传接口
- 自动化评测集与离线评估
- 更细粒度的权限控制

## 后续演进建议

如果要把这个项目继续做成更完整的工程版本，建议优先按以下顺序扩展：

1. 增加 Hybrid Retrieval
2. 增加 Rerank
3. 引入 FastAPI 暴露 HTTP 接口
4. 接入 LangSmith tracing 与评测
5. 增加长期记忆模块
6. 支持文档上传与增量更新接口

## 常见问题

### 1. 为什么运行时报 `ModuleNotFoundError`？

通常是因为依赖还没有安装。先执行：

```bash
pip install -e .
```

### 2. 为什么提问时提示知识库没有索引？

说明还没执行索引构建。先运行：

```bash
rag-agent index
```

### 3. 为什么回答质量不稳定？

可以优先从以下几个方向排查：

- 知识文档质量是否足够高
- chunk size / overlap 是否合适
- embedding 模型是否适合当前内容
- 检索返回的 chunk 是否真正相关
- 当前是否需要加入 rerank 或 hybrid retrieval

### 4. 为什么 `.rag/` 目录没有提交到仓库？

因为 `.rag/` 下是本地运行产物，包括：

- 向量库数据
- checkpoint 数据
- 索引快照

这些内容通常不应该直接提交到 Git。

## License

当前仓库未单独声明 License。如需开源或对外分发，请补充对应 License 文件。
