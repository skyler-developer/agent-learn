# RAGAs —— RAG 系统离线批评估框架

## 📌 概念概述

**RAGAs（Retrieval-Augmented Generation Assessment）** 是专门为评估 RAG（检索增强生成）系统而设计的**离线批量评估框架**。它通过四个核心指标，从不同维度量化 RAG 管道的质量，帮助开发者发现系统瓶颈。

> 💡 "离线批评估"意味着：不依赖实时用户反馈，而是通过预先准备的测试集，批量自动化地对系统输出进行打分。

---

## 🔍 四大核心指标详解

### 1️⃣ Faithfulness（忠实度）

| 维度 | 说明 |
|------|------|
| **评估对象** | 生成答案 vs 检索到的上下文 |
| **核心问题** | 答案中的每个陈述，是否都能从检索内容中得到支撑？ |
| **防止问题** | 模型"幻觉"（Hallucination） |

**计算逻辑：**
```
Faithfulness = 能被上下文支撑的陈述数 / 答案中的总陈述数
```

**示例：**
- 上下文：*"爱因斯坦1879年出生于德国"*
- 答案：*"爱因斯坦出生于德国，并发明了电话"*
- 评分：1/2 = **0.5**（"发明电话"无法被上下文支撑）

---

### 2️⃣ Answer Relevancy（答案相关性）

| 维度 | 说明 |
|------|------|
| **评估对象** | 生成答案 vs 用户问题 |
| **核心问题** | 答案是否切题、是否完整回答了问题？ |
| **防止问题** | 答案跑题、冗余、不完整 |

**计算逻辑（独特的反向生成法）：**
```
1. 让 LLM 根据答案反向生成若干"可能的问题"
2. 计算这些反向问题与原始问题的语义相似度
3. 取平均值作为最终得分
```

**示例：**
- 问题：*"如何申请退款？"*
- 答案：*"我们的产品质量非常好，客服团队随时待命……"*（未直接回答）
- 评分：**较低**（反向生成的问题与原问题偏差大）

---

### 3️⃣ Context Precision（上下文精确率）

| 维度 | 说明 |
|------|------|
| **评估对象** | 检索到的上下文 vs Ground Truth（标准答案） |
| **核心问题** | 检索回来的内容中，有多少是真正有用的？ |
| **防止问题** | 检索噪声过多（召回了大量无关内容） |

**计算逻辑：**
```
Context Precision = 相关上下文块的加权精确率
（越靠前的相关块，权重越高）
```

**示例：**
- 检索到 5 个块：[相关, 无关, 相关, 无关, 无关]
- 评分：考虑排序权重后，**得分中等**（相关内容未集中在前排）

> 🎯 强调**排序质量**：相关内容排在越前面，得分越高

---

### 4️⃣ Context Recall（上下文召回率）

| 维度 | 说明 |
|------|------|
| **评估对象** | 检索到的上下文 vs Ground Truth（标准答案） |
| **核心问题** | 回答问题所需的信息，是否都被检索回来了？ |
| **防止问题** | 关键信息遗漏（检索不完整） |

**计算逻辑：**
```
Context Recall = 能被上下文支撑的 GT 陈述数 / GT 总陈述数
```

**示例：**
- 标准答案包含 4 个关键事实
- 检索内容覆盖了其中 3 个
- 评分：3/4 = **0.75**

---

## 🧭 四指标的系统定位

```
┌─────────────────────────────────────────────────────┐
│                    RAG 系统管道                       │
│                                                       │
│  用户问题 ──→ [检索器 Retriever] ──→ [生成器 LLM]    │
│                      │                    │           │
└──────────────────────┼────────────────────┼───────────┘
                       │                    │
         ┌─────────────┴──────┐    ┌────────┴──────────┐
         │   评估检索质量      │    │   评估生成质量     │
         │                    │    │                    │
         │ ✅ Context Precision│    │ ✅ Faithfulness    │
         │ ✅ Context Recall   │    │ ✅ Answer Relevancy│
         └────────────────────┘    └────────────────────┘
```

| 指标 | 评估阶段 | 需要 Ground Truth | 侧重 |
|------|---------|:-----------------:|------|
| Faithfulness | 生成阶段 | ❌ | 防幻觉 |
| Answer Relevancy | 生成阶段 | ❌ | 防跑题 |
| Context Precision | 检索阶段 | ✅ | 防噪声 |
| Context Recall | 检索阶段 | ✅ | 防遗漏 |

---

## ⚙️ 实际使用示例（Python）

```python
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from datasets import Dataset

# 准备评估数据集
data = {
    "question": ["什么是RAG？"],
    "answer": ["RAG是检索增强生成技术..."],
    "contexts": [["RAG全称Retrieval-Augmented Generation..."]],
    "ground_truth": ["RAG是一种结合检索与生成的AI技术"]
}

dataset = Dataset.from_dict(data)

# 执行评估
result = evaluate(
    dataset,
    metrics=[faithfulness, answer_relevancy, 
             context_precision, context_recall]
)

print(result)
# {'faithfulness': 0.92, 'answer_relevancy': 0.88, 
#  'context_precision': 0.85, 'context_recall': 0.90}
```

---

## 🎯 指标诊断与优化方向

| 问题现象 | 低分指标 | 优化方向 |
|---------|---------|---------|
| 答案包含错误信息 | Faithfulness ↓ | 优化 Prompt，加强引用约束 |
| 答案答非所问 | Answer Relevancy ↓ | 优化问题理解、改进生成策略 |
| 检索到太多无关内容 | Context Precision ↓ | 优化检索算法、调整 Top-K |
| 关键信息未被检索 | Context Recall ↓ | 扩大知识库、改进分块策略 |

---

## 💡 总结

RAGAs 的核心价值在于将 RAG 系统的质量**量化、可解释、可追踪**，通过四个互补指标构成完整的评估闭环：

> **检索要精（Precision）且全（Recall），生成要忠（Faithfulness）且准（Relevancy）**

这使得团队能够**精准定位**是检索环节还是生成环节出现了问题，从而有针对性地进行优化。

---

## ⚠️ 讯飞 API 并发限制注意事项

本项目使用讯飞 API（`xf-yun.com`）作为 LLM 代理，其并发处理能力有限。

### 问题现象

RAGAs 的 `evaluate()` 默认 `max_workers=16`，会**并发提交 16 个 LLM 调用**（4 条样本 × 4 个指标）。讯飞 API 瞬间涌入大量请求会触发限流：

```
EngineInternalError:1105 | "The system is busy, please try again later."
```

大部分请求被拒绝，导致评估结果缺失。

### 解决方案

使用 `RunConfig` 降低并发数到 1（串行执行）：

```python
from ragas.run_config import RunConfig

run_config = RunConfig(max_workers=1, max_retries=3, max_wait=30)

result = evaluate(
    dataset=dataset,
    metrics=[...],
    llm=evaluator_llm,
    embeddings=evaluator_embeddings,
    run_config=run_config,  # ← 关键：串行执行避免限流
)
```

### 为什么不用批量推理 API

讯飞的批量推理 API 是**异步文件提交模式**（上传 JSONL → 轮询等待 → 几分钟到几小时后取结果），而 RAGAs 是**同步逐条调用**（每次 `invoke` 立即要结果来计算指标），两者模式不兼容。降低并发是最简单有效的方案。

### 通用建议

在所有使用讯飞 API 的代码中，**避免并发调用 LLM**：

| 场景 | 避免 | 推荐 |
|------|------|------|
| 批量生成 | `llm.batch([...])` | `for ...: llm.invoke(...)` |
| RAGAs 评估 | `evaluate(...)` 默认并发 | `evaluate(..., run_config=RunConfig(max_workers=1))` |
| TruLens | 多个 Feedback 并发计算 | 已内置 pace 控制，但仍建议减少 Feedback 数量 |