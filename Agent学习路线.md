# Agent 开发学习路线（前端方向）

> 目标岗位：AI Agent 前端工程师 / LLM 应用工程师（偏前端）
> 技术语言：**TypeScript（优先）**，与你现有前端技能无缝衔接
> 总预计周期：**4~5 个月**（每天 1~2 小时）

---

## 学习框架全景

```
┌─────────────────────────────────────────────┐
│              Phase 4：项目实战               │  ← 简历三大项目
│         (RAG / Agent / LangGraph 综合)       │
├─────────────────────────────────────────────┤
│         Phase 3：LangGraph 状态编排          │  ← 有状态 Agent、HITL
│     (StateGraph / 流程控制 / 持久化)         │
├─────────────────────────────────────────────┤
│         Phase 2：LangChain 核心能力          │  ← Tool / RAG / Streaming
│       (Agent / Tool / Chain / RAG)           │
├─────────────────────────────────────────────┤
│          Phase 1：LLM 基础认知               │  ← 必须打牢的地基
│    (Prompt / API / 基础概念 / 环境搭建)      │
└─────────────────────────────────────────────┘
```

---

## Phase 1：LLM 基础认知（2 周）

> 目标：理解 LLM 工作原理，能独立调用 API，掌握 Prompt Engineering 核心技巧

### 1.1 概念入门

- [ ] **LLM 工作原理**：Token、Temperature、上下文窗口、幻觉问题
- [ ] **对话模型 vs 补全模型** 的区别
- [ ] **System Prompt / User Prompt / Assistant** 角色理解
- [ ] **Function Calling（Tool Use）** 是什么，解决什么问题

📖 推荐资源：
- [OpenAI 官方文档](https://platform.openai.com/docs) — Chat Completions API 部分
- 吴恩达《ChatGPT Prompt Engineering for Developers》（1天可看完）

### 1.2 环境搭建

```bash
# Node.js 20+（必须）
node --version  # 需要 >= 20.x

# 新建项目
mkdir agent-learn && cd agent-learn
npm init -y

# 核心依赖
npm install langchain @langchain/core @langchain/openai langsmith
npm install @langchain/langgraph
npm install zod  # TypeScript 结构化数据验证，Agent 开发必备
npm install -D typescript tsx @types/node
```

`.env` 配置：
```bash
OPENAI_API_KEY=sk-xxx
LANGSMITH_API_KEY=lsv2_xxx       # 免费注册 smith.langchain.com
LANGSMITH_PROJECT=agent-learn
```

### 1.3 Prompt Engineering 核心技巧

| 技巧 | 说明 | 优先级 |
|------|------|--------|
| Zero-Shot | 直接提问 | ⭐ 必学 |
| Few-Shot | 给示例让模型模仿 | ⭐ 必学 |
| Chain-of-Thought (CoT) | 让模型"一步步思考" | ⭐ 必学 |
| System Prompt 设计 | 设定角色、约束、输出格式 | ⭐ 必学 |
| HyDE | 先生成假设答案再检索 | ⭐ RAG 优化用 |
| ReAct | Reasoning + Acting 交替 | ⭐ Agent 核心模式 |

### 1.4 第一个 API 调用

```typescript
// src/hello-llm.ts
import { ChatOpenAI } from "@langchain/openai";
import { HumanMessage, SystemMessage } from "@langchain/core/messages";

const model = new ChatOpenAI({ model: "gpt-4o-mini", temperature: 0 });

const response = await model.invoke([
  new SystemMessage("你是一个代码助手，请用简洁的中文回答"),
  new HumanMessage("什么是 RAG？"),
]);

console.log(response.content);
```

---

## Phase 2：LangChain 核心能力（4 周）

> 目标：掌握 LangChain 四大核心模块，能独立构建 Tool Agent 和 RAG 管线

### 2.1 LangChain 四大模块

```
LangChain 核心
├── Models      — 调用各种 LLM（OpenAI / Claude / Ollama）
├── Prompts     — 提示词模板管理
├── Chains      — 串联多个步骤（LCEL 语法）
└── Tools       — 给 Agent 调用的能力函数
```

### 2.2 Week 1：Models + Prompts + LCEL

**LCEL（LangChain Expression Language）** 是 LangChain 的核心管道语法：

```typescript
// src/lcel-basic.ts
import { ChatOpenAI } from "@langchain/openai";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";

const model = new ChatOpenAI({ model: "gpt-4o-mini" });
const prompt = ChatPromptTemplate.fromTemplate(
  "用一句话解释 {concept}，面向零基础用户"
);
const parser = new StringOutputParser();

// 管道：prompt → model → parser
const chain = prompt.pipe(model).pipe(parser);

const result = await chain.invoke({ concept: "向量数据库" });
console.log(result);  // "向量数据库是一种专门存储和检索数字特征的数据库..."
```

**学习要点：**
- [ ] `ChatPromptTemplate.fromTemplate()` / `fromMessages()`
- [ ] `StringOutputParser` / `JsonOutputParser`
- [ ] Structured Output（用 Zod schema 约束输出格式）
- [ ] Streaming 流式输出：`.stream()` 方法

```typescript
// 流式输出示例（你在工作中就用到了这个）
const stream = await chain.stream({ concept: "Agent" });
for await (const chunk of stream) {
  process.stdout.write(chunk);  // 逐字输出
}
```

### 2.3 Week 2：Tools + create_agent

**Tool 定义：**

```typescript
// src/tools/chart-analyzer.ts
import { tool } from "@langchain/core/tools";
import { z } from "zod";

const analyzeChart = tool(
  async ({ chartData, question }) => {
    // 实际项目中这里是调用你的图表数据接口
    return `图表分析：${chartData} 中，${question} 的答案是...`;
  },
  {
    name: "analyze_chart",
    description: "分析仪表板图表数据，回答用户关于图表的问题。当用户询问图表趋势、异常、数据含义时调用。",
    schema: z.object({
      chartData: z.string().describe("图表的数据描述或 JSON 字符串"),
      question: z.string().describe("用户的具体问题"),
    }),
  }
);
```

**create_agent（推荐方式）：**

```typescript
// src/my-first-agent.ts
import { createAgent } from "langchain";
import { MemorySaver } from "@langchain/langgraph";

const agent = createAgent({
  model: "openai:gpt-4o-mini",
  tools: [analyzeChart, searchTool],
  systemPrompt: "你是一个仪表板数据助手，帮助用户理解图表数据。",
  checkpointer: new MemorySaver(),  // 开启多轮对话记忆
});

const config = { configurable: { thread_id: "user-session-1" } };
const result = await agent.invoke(
  { messages: [{ role: "user", content: "最近7天的访问量趋势怎么样？" }] },
  config
);
console.log(result.messages.at(-1)?.content);
```

**学习要点：**
- [ ] `tool()` 函数定义工具（name / description / schema 三要素）
- [ ] `createAgent()` 创建 Agent
- [ ] `MemorySaver` checkpointer 实现多轮记忆
- [ ] `thread_id` 会话隔离
- [ ] `recursionLimit` 防止无限循环

### 2.4 Week 3-4：RAG 检索增强生成

**RAG 全流程：**

```
文档输入
   ↓
[1] 文档加载 (Loader)       — PDF/MD/HTML → Document 对象
   ↓
[2] 文本分块 (Splitter)     — RecursiveCharacterTextSplitter
   ↓
[3] 向量化 (Embeddings)     — OpenAI text-embedding-3-small
   ↓
[4] 存储 (VectorStore)      — Chroma（本地开发用）/ Pinecone（生产）
   ↓
[5] 检索 (Retriever)        — 语义相似度检索
   ↓
[6] 生成 (LLM + Prompt)     — 结合检索结果生成回答
```

**核心代码：**

```typescript
// src/rag/build-knowledge-base.ts
import { RecursiveCharacterTextSplitter } from "langchain/text_splitter";
import { OpenAIEmbeddings } from "@langchain/openai";
import { Chroma } from "@langchain/chroma";
import { TextLoader } from "langchain/document_loaders/fs/text";

// 1. 加载文档
const loader = new TextLoader("./docs/component-guide.md");
const docs = await loader.load();

// 2. 分块（关键参数：chunkSize 和 chunkOverlap）
const splitter = new RecursiveCharacterTextSplitter({
  chunkSize: 1000,       // 每块最大 token 数
  chunkOverlap: 200,     // 相邻块重叠，保证上下文连续
});
const chunks = await splitter.splitDocuments(docs);

// 3. 向量化 + 存储
const embeddings = new OpenAIEmbeddings({ model: "text-embedding-3-small" });
const vectorStore = await Chroma.fromDocuments(chunks, embeddings, {
  collectionName: "component-docs",
});

console.log(`已存储 ${chunks.length} 个文档块`);
```

```typescript
// src/rag/query-knowledge-base.ts
import { createStuffDocumentsChain } from "langchain/chains/combine_documents";
import { createRetrievalChain } from "langchain/chains/retrieval";

const retriever = vectorStore.asRetriever({ k: 5 });  // 取最相似的 5 个块

const chain = await createRetrievalChain({
  combineDocsChain: await createStuffDocumentsChain({ llm: model, prompt }),
  retriever,
});

const result = await chain.invoke({ input: "如何使用 Table 组件？" });
console.log(result.answer);
```

**学习要点：**
- [ ] 文档加载器（TextLoader / PDFLoader / WebBaseLoader）
- [ ] `RecursiveCharacterTextSplitter` 参数调优
- [ ] OpenAI Embeddings 向量化
- [ ] Chroma 本地向量库的增删改查
- [ ] 多路召回（向量 + BM25 关键词）
- [ ] 父文档检索（ParentDocumentRetriever）

---

## Phase 3：LangGraph 状态编排（3 周）

> 目标：掌握有状态多步 Agent 设计，理解循环/分支/人工干预等高级控制流

### 3.1 为什么需要 LangGraph？

| 场景 | LangChain `createAgent` | LangGraph |
|------|------------------------|-----------|
| 简单问答 | ✅ 够用 | 杀鸡用牛刀 |
| 多步编排（先检索再分析再汇总） | ❌ 难以控制 | ✅ 专为此设计 |
| 条件分支（根据结果走不同路径） | ❌ | ✅ |
| 人工审核节点 | ❌ | ✅ interrupt() |
| 会话跨轮持久化 | 需要 checkpointer | ✅ 内置 |

### 3.2 Week 1：StateGraph 基础

**核心概念：**

```
StateGraph（状态图）
├── State     — 贯穿整个图的共享状态（TypeScript interface）
├── Node      — 处理节点（函数），读取/修改 State
├── Edge      — 节点间的连接（普通边 / 条件边）
└── Compile   — 编译成可执行的 Runnable
```

**最简示例：**

```typescript
// src/langgraph/simple-graph.ts
import { StateGraph, START, END } from "@langchain/langgraph";
import { Annotation } from "@langchain/langgraph";

// 1. 定义状态
const GraphState = Annotation.Root({
  userInput: Annotation<string>(),
  analysisResult: Annotation<string>(),
  finalReport: Annotation<string>(),
});

// 2. 定义节点
async function analyzeNode(state: typeof GraphState.State) {
  const result = await model.invoke(`分析以下数据：${state.userInput}`);
  return { analysisResult: result.content as string };
}

async function generateReportNode(state: typeof GraphState.State) {
  const report = await model.invoke(`基于分析结果生成报告：${state.analysisResult}`);
  return { finalReport: report.content as string };
}

// 3. 构建图
const graph = new StateGraph(GraphState)
  .addNode("analyze", analyzeNode)
  .addNode("generate_report", generateReportNode)
  .addEdge(START, "analyze")
  .addEdge("analyze", "generate_report")
  .addEdge("generate_report", END)
  .compile();

// 4. 执行
const result = await graph.invoke({ userInput: "过去30天销售额下降15%" });
console.log(result.finalReport);
```

**学习要点：**
- [ ] `Annotation.Root()` 定义状态 Schema
- [ ] `addNode()` / `addEdge()` / `addConditionalEdges()`
- [ ] `START` / `END` 特殊节点
- [ ] `compile()` 编译图
- [ ] `invoke()` / `stream()` 执行图

### 3.3 Week 2：条件分支 + 循环 + 子图

**条件分支（Router 模式）：**

```typescript
// 根据用户意图路由到不同处理节点
function routeByIntent(state: typeof GraphState.State): string {
  const intent = state.detectedIntent;
  if (intent === "chart_query") return "analyze_chart";
  if (intent === "data_export") return "export_data";
  return "general_answer";  // 默认路径
}

graph.addConditionalEdges("detect_intent", routeByIntent, {
  analyze_chart: "analyze_chart",
  export_data: "export_data",
  general_answer: "general_answer",
});
```

**循环（自我纠错模式）：**

```typescript
// 生成 → 验证 → 不通过则重新生成（最多3次）
function shouldRetry(state: typeof GraphState.State): string {
  if (state.validationPassed || state.retryCount >= 3) return "finalize";
  return "generate";  // 回到生成节点
}
```

**学习要点：**
- [ ] `addConditionalEdges()` 动态路由
- [ ] 循环图（Cycle）设计与 `recursionLimit` 保护
- [ ] `Send` API 并行节点（map-reduce 模式）
- [ ] 子图（Subgraph）封装复用

### 3.4 Week 3：Human-in-the-Loop + 持久化

**interrupt() 人工审核节点（这是你工作中 AI 配置提效的核心模式）：**

```typescript
// src/langgraph/hitl-agent.ts
import { interrupt } from "@langchain/langgraph";

async function reviewConfigNode(state: typeof GraphState.State) {
  // AI 生成了配置，暂停等待人工审核
  const humanDecision = interrupt({
    message: "AI 已生成以下仪表板配置，请确认或修改",
    generatedConfig: state.generatedConfig,
  });

  // 人工确认后，resume 继续执行
  return {
    finalConfig: humanDecision.approved
      ? state.generatedConfig
      : humanDecision.modifiedConfig,
  };
}
```

**持久化 checkpointer（会话记忆）：**

```typescript
import { MemorySaver } from "@langchain/langgraph";
// 生产环境用 PostgresSaver 或 RedisSaver

const checkpointer = new MemorySaver();
const compiledGraph = graph.compile({ checkpointer });

// 同一 thread_id = 同一会话，状态自动恢复
const config = { configurable: { thread_id: "user-123-session-456" } };
await compiledGraph.invoke(input, config);
```

**学习要点：**
- [ ] `interrupt()` 暂停图执行
- [ ] `Command(resume=...)` 恢复执行
- [ ] `MemorySaver` checkpointer
- [ ] 时间旅行（Time Travel）：回到历史某个检查点
- [ ] `thread_id` 管理多用户会话隔离

---

## Phase 4：项目实战（6 周）

> 目标：完成简历三大项目，每个项目都有可演示的成果

### 项目一：RAG 知识问答系统（2 周）

对应简历项目三，是后续两个项目的基础。

**里程碑：**
- Week 1：完成文档处理管线（加载 → 分块 → 向量化 → 存储）
- Week 2：完成检索问答 UI（React + 流式输出 + 来源引用展示）

**技术检查点：**
- [ ] 支持 Markdown / PDF 文档上传
- [ ] 双路召回（向量 + BM25）+ Cohere Rerank 重排
- [ ] HyDE 策略提升稀疏查询准确率
- [ ] React 对话 UI，支持流式回答
- [ ] 答案来源高亮展示（引用原文片段）
- [ ] LangSmith 追踪，可视化召回 & 生成过程

---

### 项目二：AI 配置生成器（2 周）

对应简历项目二，结合你仪表板 AI 配置提效的工作经验。

**里程碑：**
- Week 1：自然语言 → 组件 Schema 生成（Structured Output）
- Week 2：BFF 层封装 + 配置历史快照 + HITL 确认节点

**技术检查点：**
- [ ] Zod schema 定义各类组件配置结构（折线图 / 柱状图 / 表格）
- [ ] Few-Shot Prompt 模板，覆盖主流图表类型
- [ ] Node.js BFF：OpenAI API 代理 + JWT 鉴权 + SSE 流式转发
- [ ] 配置版本快照（localStorage + 简单云端备份）
- [ ] LangGraph `interrupt()` 实现人工确认节点
- [ ] 配置可用率统计：LangSmith Evaluation

---

### 项目三：数据看板 Copilot（2 周）

对应简历项目一，是三个项目中最综合、最贴近你工作的。

**里程碑：**
- Week 1：LangGraph 多步 Agent + 工具集
- Week 2：React Copilot UI + Plugin 插件架构

**技术检查点：**
- [ ] LangGraph `StateGraph` 构建完整对话 Agent
- [ ] 工具集：图表数据查询 / 趋势分析 / 异常检测 / 报告生成
- [ ] `useStreamingChat` Hook：SSE 流式消息接收 + 渐进式渲染
- [ ] `<CopilotProvider>` Plugin 封装，任意 React 应用可注入
- [ ] 多轮对话状态管理（消息历史 + 图表上下文引用）
- [ ] LangSmith 全链路追踪，调优 Prompt

---

## 核心技能检查清单

完成学习后，能流畅回答以下问题即为合格：

### LLM 基础
- [ ] Token 是什么？Temperature 如何影响输出？
- [ ] Function Calling（Tool Calling）的工作原理？
- [ ] Prompt Engineering 中 CoT 和 Few-Shot 分别解决什么问题？

### LangChain
- [ ] LCEL 管道语法 `pipe()` 如何串联组件？
- [ ] 如何定义一个 Tool（三要素是什么）？
- [ ] Structured Output 如何用 Zod 约束 LLM 输出格式？
- [ ] 流式输出（Streaming）在前端如何实现？

### RAG
- [ ] RAG 的完整流程（6步）是什么？
- [ ] `chunkSize` 和 `chunkOverlap` 如何影响检索质量？
- [ ] 多路召回（向量 + BM25）相比单一向量检索的优势？
- [ ] HyDE 的原理和适用场景？

### LangGraph
- [ ] LangGraph 的 State / Node / Edge 分别是什么？
- [ ] 如何实现条件分支（Router）？
- [ ] `interrupt()` 的工作原理，如何实现人工审核节点？
- [ ] `thread_id` 如何隔离不同用户的会话状态？

### Agent 架构
- [ ] ReAct（Reasoning + Acting）模式是什么？
- [ ] 如何通过 LangSmith 分析 Agent 的推理过程？
- [ ] Plugin 插件架构如何做到 AI 能力与业务解耦？
- [ ] SSE 流式输出在 React 中的最佳实践是什么？

---

## 推荐学习资源

### 官方文档（最权威）
- [LangChain JS 文档](https://js.langchain.com/docs) — 优先看 TypeScript 版本
- [LangGraph JS 文档](https://langchain-ai.github.io/langgraphjs/)
- [LangSmith 文档](https://docs.smith.langchain.com/)

### 视频课程
- LangChain 官方 YouTube 频道（英文，有字幕）
- 吴恩达 × DeepLearning.AI：《LangChain for LLM Application Development》（免费）

### 实践平台
- [LangSmith](https://smith.langchain.com) — 免费注册，追踪你每一个 Agent 的运行
- [Groq](https://console.groq.com) — 免费 API，速度极快，适合调试

### 参考项目
- [LangGraph Examples](https://github.com/langchain-ai/langgraphjs/tree/main/examples)
- [LangChain Cookbook](https://github.com/langchain-ai/langchain/tree/master/cookbook)

---

## 学习节奏建议

| 阶段 | 时长 | 每日任务 | 产出 |
|------|------|----------|------|
| Phase 1 | 2 周 | 看文档 + 跑示例代码 | 能独立调用 LLM API，理解 Prompt |
| Phase 2 | 4 周 | 每周完成 1 个小 Demo | Tool Agent + RAG 管线 |
| Phase 3 | 3 周 | 从简单图开始，逐步增加复杂度 | LangGraph 状态 Agent |
| Phase 4 | 6 周 | 每 2 周完成 1 个项目 | 简历三大项目 |

> 💡 **关键原则**：每个阶段优先**跑通代码**，不要纠结于细节。遇到不理解的概念先跳过，随着项目推进会自然理解。
