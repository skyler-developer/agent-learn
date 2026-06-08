# XXX（AI Agent + 全栈方向）


---

## 专业技能

- **AI Agent：** RAG 全流程落地（解析→分块→检索→重排→生成），多路召回 + 重排 + HyDE 优化；熟练 LangChain / LangGraph / Dify / RAGFlow + LangSmith 监控；具备 Skill 封装编排能力，了解 MCP 协议。
- **Java：** SE（集合 / Stream / 反射）、多线程（CAS / AQS / 线程池）、JVM（内存 / GC / 类加载）、MySQL（索引 / 事务 / MVCC / 锁）、Redis（数据类型 / 缓存一致性 / 穿透 / 雪崩）。
- **框架：** Spring Boot / Cloud Alibaba / MyBatis-Plus / Spring Security / Spring AI；了解 RabbitMQ / Kafka / MongoDB，阅读过 Nacos 源码。
- **前端：** React / Vue / React Native / 小程序，移动端原生及跨端开发。
- **工具：** Git / SVN / TFS、Linux、Docker。

---

## 工作经历

### 北京美团 – 前端 + AI 开发（2025.06 - 至今）| 地图 POI 贡献业务

融合 AI 能力完善美团地理数据，支持用户 / 业务方提交商户信息。

- **鸿蒙适配：** 优化 Prompt 实现 AI 自动适配，AI 生成代码使用率 >90%，沉淀为 Skill 分享全部门，降低适配成本。
- **智能巡检大盘：** 调用 OpenAI API 分析页面异常率、访问量、告警等指标，生成报告及建议，持续优化 Prompt，减轻巡检压力。
- **相机调用重构：** 使用 Builder 模式重构相机调用与上传，根据环境自动选择实现方式，提升可维护性。
- **视频组件迁移：** 从 0 到 1 完成 native → React Native 技术栈收敛，独立搭建仓库及基建（云控、日志、监控、埋点、网络），降低维护成本。
- **核实商户开发：** 使用状态机模式设计多页面跳转逻辑，防止页面栈堆积。
- **开发提示词沉淀：** 根据 UI 规范维护提示词文档，周会分享提升团队效率。

### 苏州凌志软件 – Java + AI 开发（2024.04 - 2025.06）| 证券机构 CRM

证券行业智能 CRM，融合 AI Agent 与低代码，提供客户分析、自动化服务、合规管理。

- **RAG 知识库：** 基于 RAGFlow 为低代码助手构建组件知识库，帮助开发者快速上手。
- **自然语言生成 SQL：** 集成 Chat2DB 实现 NL2SQL，加速后端开发。
- **金融报告分析：** 集成 DeepSearcher 实现长文本多维度检索与关键信息抽取，结合 LLM 生成结构化综述。
- **Prompt 优化：** 根据智能简报数据（公司概况、主营业务、拜访记录）生成分析报告与建议。
- **数据库适配：** 将 MySQL 适配为金仓数据库；使用线程池实现月末在职人员自动保存，大幅提升保存速度。
- **接口加密与死锁排查：** 采用 Nonce + 时间戳加签验签；通过加锁分析解决页面保存 / 删除的数据库死锁问题。
- **低代码组件开发：** 实现 button / form / table 等基础组件，支持动态渲染与可视化配置。

---

## 开源项目

### 智能考试系统 —— 基于 Agent 与 RAG 的 AI 辅助出题与评测平台

融合 AI Agent 与 RAG 技术的智能考试系统，支持智能出题、知识库增强评测、自动阅卷。

**技术栈：** Spring Boot + MySQL + Redis + Vue3；LangChain + Chroma + MCP + LangSmith

- **智能出题 Agent：** 基于 LangChain 构建多步编排 Agent，封装知识点检索、试题生成等 Skill，出题效率提升 60%。
- **RAG 知识库：** 基于 LangChain 搭建教材 / 真题知识库，通过多路召回 + 重排 + HyDE + 父文档检索优化准确率。
- **主观题评分：** Prompt Engineering + Function Calling，评分一致性 90%。
- **MCP 协议集成：** 标准化对接外部题库，实现松耦合集成。
- **链路监控：** 借助 LangSmith 全链路追踪，调优后准确率从 78% → 89%。
- **试题去重：** Chroma 向量检索实现去重，节省存储 25%；Redis 优化高并发场景。
