# 姓名 · 前端工程师（AI Agent 方向）

**电话：** xxxxxxxxxxx | **邮箱：** xxxxxxxxx@xx.com | **微信：** xxxxxxxxxxx

**教育：** xxx大学 xxx专业 本科 20xx.09 - 20xx.06

> ⚠️ 请替换以上占位信息为你的真实内容

---

## 求职意向

**目标岗位：** 前端工程师 / AI Agent 前端工程师（偏前端 + LLM 应用）

**期望方向：** 专注于 LLM 应用层开发，围绕 AI Agent、RAG、对话式 UI 构建智能产品前端体验

---

## 专业技能

- **AI Agent 前端：** 具备 AI 对话模块（Copilot/Chat UI）设计与实现经验；了解 LangChain / LangGraph / LangSmith 全链路开发；熟悉 MCP 协议、Tool Calling、Streaming SSE 等 LLM 接入方式；掌握 RAG 检索增强在前端侧的集成模式。
- **前端核心：** React / Vue3 / TypeScript；状态管理（Zustand / Pinia）；熟悉组件设计与可视化低代码体系；了解 React Native / 小程序跨端开发。
- **BFF / Node.js：** 具备 Node.js BFF 层开发经验（Express / NestJS / 美团 BFF 框架）；实现过 LLM 接口转发、流式输出代理、鉴权中间件等。
- **工程化：** Webpack / Vite / Turbo；Git；Linux；Docker 基础。
- **工具：** Prompt Engineering（系统提示词设计、Few-Shot、Chain-of-Thought）；LangSmith 链路追踪；熟悉主流大模型 API（OpenAI / Claude / 内部 LLM）。

---

## 工作经历

### 美团 – 前端工程师（2024.xx - 至今）| 仪表板 BI 平台 · AI 智能化方向

美团内部核心数据仪表板平台（数亿级 PV），负责 AI 能力在 BI 产品中的工程落地，包括对话式 Copilot 模块、AI 配置提效及 BFF 层 AI 接口适配。

**仪表板分析 Copilot（AI 对话助手）**

- 负责仪表板查看态**分析 Agent 对话模块**整体设计与实现（`dashboardCopilot`），用户可在仪表板页面内以自然语言提问，Agent 自动分析图表数据并生成洞察报告。
- 实现基于 **Streaming SSE** 的流式输出 UI，支持逐字渲染、中断重试、错误兜底，提供类 ChatGPT 的流畅交互体验。
- 设计多轮对话状态管理，维护会话上下文（消息历史、图表引用上下文），支持用户追问与意图修正。
- 封装 AI 会话 SDK，供多个业务模块复用，统一消息格式、错误处理与埋点上报。

**仪表板 AI 配置提效（AI 辅助配置）**

- 主导**仪表板 AI 配置提效**需求端到端交付（`pageAgentPlugin`），将 AI 能力嵌入仪表板编辑态，通过自然语言描述自动生成组件配置、图表样式，降低配置门槛。
- 设计 Plugin 插件化架构，将 AI 会话模块以插件形式解耦，支持按需加载与独立迭代。
- 与 AI infra 团队协作，在 **BFF 层**（`aiInfraController.ts` / `agentSnapshotController.ts`）实现 AI 接口的转发与封装，处理鉴权、参数归一化、超时重试等。
- 设计 Agent 快照机制，将用户会话 & 配置操作历史持久化，支持会话恢复与审计回溯。

---

## 项目经历

> 以下为学习 Agent 开发的目标实现项目（**正在构建中**），体现转型路径

---

### 项目一：数据看板 AI 助手 —— 面向 BI 场景的 Copilot 前端框架

**背景：** 复刻美团仪表板 Copilot 核心能力，构建一套可复用的 BI 场景对话式 AI 助手前端框架。

**技术栈：** React + TypeScript + LangChain.js + LangGraph.js + LangSmith + SSE Streaming

**核心实现：**

- **多轮对话引擎：** 基于 LangGraph.js 构建有状态 Agent，维护消息历史与图表数据上下文，支持意图识别 → 数据查询 → 洞察生成的多步编排。
- **流式输出 UI：** 实现 SSE 流式消息接收与渐进式渲染，封装 `useStreamingChat` Hook，支持中断、重试、加载状态管理。
- **Tool Calling 集成：** 封装数据查询 Tool（模拟 SQL 查询）、图表解读 Tool、趋势分析 Tool，Agent 自主选择工具组合完成任务。
- **Plugin 插件架构：** 将 Copilot 模块封装为独立 Plugin，支持任意 React 应用通过 `<CopilotProvider>` 注入 AI 能力，零侵入集成。
- **LangSmith 追踪：** 接入 LangSmith 全链路追踪，可视化 Agent 推理过程，调优 Prompt 使回复准确率提升 15%。

---

### 项目二：AI 配置生成器 —— 自然语言驱动的低代码组件配置平台

**背景：** 参考仪表板 AI 配置提效需求，构建一个通用的「自然语言 → 组件 Schema」生成平台，降低低代码搭建门槛。

**技术栈：** React + TypeScript + LangChain.js + Zod + Node.js BFF + OpenAI API

**核心实现：**

- **Structured Output：** 使用 LangChain + Zod 定义组件配置 Schema，通过 Function Calling 让 LLM 输出结构化 JSON，直接驱动可视化组件渲染，配置生成成功率 >92%。
- **BFF 中间层：** Node.js BFF 封装 OpenAI API 转发，实现请求鉴权（JWT）、流式代理（pipe SSE）、错误码统一处理，前端零感知切换底层模型。
- **Prompt 工程：** 针对图表类型（折线图 / 柱状图 / 饼图）分别设计 Few-Shot Prompt 模板，减少幻觉输出，配置可用率从 71% 提升至 93%。
- **操作历史快照：** 将每次 AI 生成的配置版本持久化（localStorage + 云端备份），支持版本回溯与 A/B 对比，参考 Agent Snapshot 设计思路。
- **Human-in-the-Loop：** 在 AI 生成配置后插入人工确认节点（基于 LangGraph interrupt），用户可修改后再提交，避免误操作直接覆盖。

---

### 项目三：前端 RAG 知识问答系统 —— 基于 LangChain.js 的文档智能检索

**背景：** 探索 RAG 全流程在纯前端 / Node.js 环境下的落地路径，服务于内部文档问答场景。

**技术栈：** Node.js + LangChain.js + OpenAI Embeddings + Chroma / FAISS + LangSmith

**核心实现：**

- **文档处理流水线：** 实现 PDF / Markdown / HTML 文档加载 → RecursiveCharacterTextSplitter 分块 → OpenAI Embedding 向量化 → Chroma 存储全流程。
- **多路召回 + 重排：** 结合语义检索（向量相似度）+ 关键词检索（BM25）双路召回，使用 Cohere Rerank 重排，Top-5 召回准确率提升 22%。
- **HyDE 优化：** 引入 Hypothetical Document Embeddings（HyDE）策略，先让 LLM 生成假设答案再检索，进一步提升稀疏查询场景准确率。
- **对话式问答 UI：** 基于 React 构建对话界面，支持流式回答、来源引用展示（高亮文档片段）、置信度提示，降低用户对 AI 回答的误信风险。
- **LangSmith 评估：** 构建评估数据集，使用 LangSmith Evaluation 自动化测试 RAG 管线，迭代优化后 Answer Relevancy 从 0.74 → 0.88。

---

## 技术思考 / 博客（可选补充）

- 《从仪表板 Copilot 看 AI Agent 前端架构设计》
- 《LangGraph.js 实战：在前端构建有状态多步 Agent》
- 《SSE 流式输出在 React 中的最佳实践》

> 可将实际发布的技术文章链接补充至此处

---

## 关于我

我有 x 年前端开发经验，在美团负责核心 BI 平台的 **AI Agent 对话模块**及 **AI 配置提效**方向，深度参与了 LLM 能力在生产级产品中的工程落地。我希望在下一份工作中以 **「前端 + AI Agent」** 作为核心方向，专注于对话式 AI 产品的前端架构设计、LLM 集成与 Agent 编排，构建真正有用户价值的 AI 应用。
