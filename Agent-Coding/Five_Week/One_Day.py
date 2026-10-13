"""第 5 周第 1 天：Multi-Agent 框架与协作模式学习模板。

学习目标：
1. 比较 AutoGen 与 CrewAI 的设计取向和适用场景。
2. 学会按职责、输入输出、工具权限和停止条件定义 Agent。
3. 理解 GroupChat、Sequential、Hierarchical 三种协作流程。
4. 理解消息历史、结构化共享状态、持久化快照三层状态管理。

默认示例会加载 Agent-Coding/.env，并通过其中的 OpenAI 兼容 API 发起真实模型调用：
    python3 Agent-Coding/Five_Week/One_Day.py

按章节运行：
    python3 Agent-Coding/Five_Week/One_Day.py compare
    python3 Agent-Coding/Five_Week/One_Day.py roles
    python3 Agent-Coding/Five_Week/One_Day.py sequential
    python3 Agent-Coding/Five_Week/One_Day.py groupchat
    python3 Agent-Coding/Five_Week/One_Day.py hierarchical
    python3 Agent-Coding/Five_Week/One_Day.py state

可选的真实框架示例需要额外安装：
    pip install "autogen-agentchat" "autogen-ext[openai]" "crewai"

说明：顺序、群聊、层级协作和状态管理示例默认均由真实 LLM 驱动，
并从 Agent-Coding/.env 读取 OPENAI_API_KEY、OPENAI_BASE_URL 和 RAG_AGENT_MODEL。
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import importlib
import json
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Protocol


PROJECT_DIR = Path(__file__).resolve().parents[1]


def load_environment() -> None:
    """从 Agent-Coding/.env 加载真实 API 配置，依赖缺失时给出明确提示。"""
    try:
        dotenv_module = importlib.import_module("dotenv")
    except ImportError as exc:
        raise RuntimeError("请先在 Agent-Coding 目录执行：uv sync") from exc
    dotenv_module.load_dotenv(PROJECT_DIR / ".env")


load_environment()

JsonDict = dict[str, Any]


def get_model_name() -> str:
    """读取 .env 中配置的 OpenAI 兼容模型名称。"""
    return os.getenv("RAG_AGENT_MODEL", "gpt-4o-mini")


def get_api_key() -> str:
    """读取密钥但绝不记录或打印它。"""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(f"未在 {PROJECT_DIR / '.env'} 中找到 OPENAI_API_KEY")
    return api_key


def get_base_url() -> str | None:
    """读取 OpenAI 兼容网关地址；官方 OpenAI 时可不设置。"""
    return os.getenv("OPENAI_BASE_URL") or None


def create_llm(temperature: float = 0.2) -> Any:
    """创建真实模型客户端；所有连接参数均来自 Agent-Coding/.env。"""
    try:
        chat_openai = importlib.import_module("langchain_openai").ChatOpenAI
    except ImportError as exc:
        raise RuntimeError("请先在 Agent-Coding 目录执行：uv sync") from exc
    return chat_openai(
        model=get_model_name(),
        api_key=get_api_key(),
        base_url=get_base_url(),
        temperature=temperature,
        max_retries=2,
    )


# =============================================================================
# 1. 框架选型：AutoGen vs. CrewAI
# =============================================================================


FRAMEWORK_COMPARISON: tuple[tuple[str, str, str], ...] = (
    ("核心抽象", "Agent + Message + Team", "Agent + Task + Crew / Flow"),
    ("设计倾向", "对话、事件驱动、Agent 间动态协商", "角色分工、任务编排、业务流程"),
    ("常见流程", "RoundRobin、Selector、Swarm、GraphFlow", "Sequential、Hierarchical、Flow"),
    ("通信方式", "共享聊天上下文、消息广播、handoff", "Task 输出/context、Crew 编排、Flow 状态"),
    ("状态管理", "Team/Agent save_state 与 load_state", "Task context、Flow state、外部存储"),
    ("控制力度", "动态性强，适合开放式协作", "流程清晰，适合可预测的业务任务"),
    ("典型场景", "讨论、代码协作、动态路由、研究", "内容流水线、分析报告、运营自动化"),
    ("主要风险", "对话轮次膨胀、终止条件难设计", "角色过度包装、流程灵活性不足"),
)


def print_comparison() -> None:
    """打印紧凑对照表；选型应由问题决定，而不是由框架热度决定。"""
    headers = ("维度", "AutoGen", "CrewAI")
    rows = (headers, *FRAMEWORK_COMPARISON)
    widths = [max(len(row[index]) for row in rows) for index in range(3)]
    for row_index, row in enumerate(rows):
        print(" | ".join(value.ljust(widths[index]) for index, value in enumerate(row)))
        if row_index == 0:
            print("-+-".join("-" * width for width in widths))
    print("\n选型口诀：动态讨论优先 AutoGen；明确流水线优先 CrewAI；简单任务先用单 Agent。")


# =============================================================================
# 2. 与框架无关的核心模型：角色、消息、状态、工具
# =============================================================================


class MessageKind(str, Enum):
    TASK = "task"
    RESULT = "result"
    FEEDBACK = "feedback"
    DECISION = "decision"


@dataclass(frozen=True)
class Message:
    """Agent 间通信契约，而不是随意拼接的一段字符串。"""

    sender: str
    recipient: str
    kind: MessageKind
    content: str
    metadata: JsonDict = field(default_factory=dict)


@dataclass(frozen=True)
class AgentRole:
    """一个可维护的角色定义至少回答五个问题。

    goal: 为什么存在？
    responsibilities: 做什么与不做什么？
    inputs/outputs: 上下游契约是什么？
    tools: 能调用哪些能力？
    success_criteria: 何时算完成？
    """

    name: str
    goal: str
    responsibilities: tuple[str, ...]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    tool_names: tuple[str, ...] = ()
    success_criteria: tuple[str, ...] = ()

    def system_prompt(self) -> str:
        return (
            f"你是 {self.name}。目标：{self.goal}\n"
            f"职责：{'；'.join(self.responsibilities)}\n"
            f"输入：{'、'.join(self.inputs)}；输出：{'、'.join(self.outputs)}\n"
            f"成功标准：{'；'.join(self.success_criteria)}"
        )


@dataclass
class SharedState:
    """显式共享的任务状态。

    messages 是 append-only 审计轨迹；artifacts 存放结构化中间产物；
    assignments 记录主管派工；revision 用于快照版本或并发控制。
    """

    objective: str
    messages: list[Message] = field(default_factory=list)
    artifacts: JsonDict = field(default_factory=dict)
    assignments: dict[str, str] = field(default_factory=dict)
    completed_steps: list[str] = field(default_factory=list)
    revision: int = 0

    def add_message(self, message: Message) -> None:
        self.messages.append(message)
        self.revision += 1

    def put_artifact(self, key: str, value: Any) -> None:
        self.artifacts[key] = value
        self.revision += 1

    def snapshot(self) -> JsonDict:
        data = asdict(self)
        data["messages"] = [
            {**asdict(message), "kind": message.kind.value} for message in self.messages
        ]
        return data

    @classmethod
    def from_snapshot(cls, data: JsonDict) -> SharedState:
        restored = copy.deepcopy(data)
        restored["messages"] = [
            Message(
                sender=item["sender"],
                recipient=item["recipient"],
                kind=MessageKind(item["kind"]),
                content=item["content"],
                metadata=item.get("metadata", {}),
            )
            for item in restored.get("messages", [])
        ]
        return cls(**restored)


class Agent(Protocol):
    role: AgentRole

    async def handle(self, message: Message, state: SharedState) -> Message: ...


class MessageBus:
    """最小消息总线：负责路由和留痕，不负责业务决策。"""

    def __init__(self, state: SharedState) -> None:
        self.state = state
        self._agents: dict[str, Agent] = {}

    def register(self, agent: Agent) -> None:
        if agent.role.name in self._agents:
            raise ValueError(f"Agent 名称重复：{agent.role.name}")
        self._agents[agent.role.name] = agent

    async def send(self, message: Message) -> Message:
        self.state.add_message(message)
        try:
            agent = self._agents[message.recipient]
        except KeyError as exc:
            raise ValueError(f"未知接收者：{message.recipient}") from exc
        response = await agent.handle(message, self.state)
        self.state.add_message(response)
        return response


# =============================================================================
# 3. 真实 API Agent：角色提示词 + 共享状态 + OpenAI 兼容模型
# =============================================================================


RESEARCHER = AgentRole(
    name="researcher",
    goal="收集与任务直接相关、可验证的事实",
    responsibilities=("拆解检索问题", "输出事实和来源线索", "不代替作者下最终结论"),
    inputs=("研究主题", "已有约束"),
    outputs=("research_notes",),
    tool_names=("search",),
    success_criteria=("至少覆盖三个要点", "明确事实与推断的边界"),
)

WRITER = AgentRole(
    name="writer",
    goal="把研究材料组织成清晰、可执行的初稿",
    responsibilities=("使用已有证据", "形成结构化初稿", "不虚构来源"),
    inputs=("research_notes", "写作要求"),
    outputs=("draft",),
    success_criteria=("结构完整", "结论与证据对应"),
)

REVIEWER = AgentRole(
    name="reviewer",
    goal="发现事实、逻辑和表达问题，并给出可操作反馈",
    responsibilities=("按标准审查", "指出具体问题", "满足标准时明确 APPROVE"),
    inputs=("draft", "验收标准"),
    outputs=("review", "approval"),
    success_criteria=("反馈可执行", "不得亲自重写整篇内容"),
)

MANAGER = AgentRole(
    name="manager",
    goal="分解目标、委派任务并整合团队产出",
    responsibilities=("规划任务", "选择执行者", "验收和汇总", "避免包办专业工作"),
    inputs=("总目标", "团队能力", "共享状态"),
    outputs=("assignments", "final_report"),
    success_criteria=("任务无遗漏", "产出通过审查"),
)


class LearningAgent:
    """真实 LLM Agent：每次执行时读取当前共享状态，并输出可审计消息。"""

    def __init__(self, role: AgentRole, llm: Any) -> None:
        self.role = role
        self._llm = llm

    async def handle(self, message: Message, state: SharedState) -> Message:
        artifacts = json.dumps(state.artifacts, ensure_ascii=False, indent=2, default=str)
        prompt = (
            f"任务总目标：{state.objective}\n"
            f"本次收到的消息（来自 {message.sender}，类型 {message.kind.value}）：\n"
            f"{message.content}\n\n"
            f"当前共享产物（仅使用其中已有信息，不得编造外部检索结果）：\n{artifacts}\n\n"
            "请仅完成你的角色职责，直接输出本次应交付的内容。"
        )
        messages_module = importlib.import_module("langchain_core.messages")
        response = await self._llm.ainvoke(
            [
                messages_module.SystemMessage(content=self.role.system_prompt()),
                messages_module.HumanMessage(content=prompt),
            ]
        )
        content = str(response.content)
        self._save_artifact(content, state)
        return Message(
            sender=self.role.name,
            recipient=message.sender,
            kind=MessageKind.RESULT,
            content=content,
            metadata={"model": get_model_name(), "state_revision_read": state.revision},
        )

    def _save_artifact(self, content: str, state: SharedState) -> None:
        if self.role.name == "researcher":
            state.put_artifact("research_notes", content)
        elif self.role.name == "writer":
            state.put_artifact("draft", content)
            state.put_artifact("draft_version", int(state.artifacts.get("draft_version", 0)) + 1)
        elif self.role.name == "reviewer":
            state.put_artifact("review", content)
            state.put_artifact("approved", "APPROVE" in content.upper())
        elif self.role.name == "manager":
            state.put_artifact("final_report", content)


def build_team(state: SharedState) -> tuple[MessageBus, dict[str, LearningAgent]]:
    # 一个团队共享同一客户端配置，但每位 Agent 都由独立 system prompt 约束职责。
    llm = create_llm()
    agents = {
        "researcher": LearningAgent(RESEARCHER, llm),
        "writer": LearningAgent(WRITER, llm),
        "reviewer": LearningAgent(REVIEWER, llm),
        "manager": LearningAgent(MANAGER, llm),
    }
    bus = MessageBus(state)
    for agent in agents.values():
        bus.register(agent)
    return bus, agents


# =============================================================================
# 4. Sequential Flow：固定顺序，可预测、易调试
# =============================================================================


async def run_sequential_flow(objective: str) -> SharedState:
    """研究 -> 写作 -> 审查；每一步消费共享状态中的上一步结构化产物。"""
    state = SharedState(objective=objective)
    bus, _ = build_team(state)
    steps = (
        ("researcher", f"研究：{objective}"),
        ("writer", "基于 research_notes 生成初稿"),
        ("reviewer", "依据验收标准审查 draft"),
    )
    for recipient, content in steps:
        response = await bus.send(
            Message("orchestrator", recipient, MessageKind.TASK, content)
        )
        state.completed_steps.append(recipient)
        print(f"[{response.sender}] {response.content}")
    return state


# =============================================================================
# 5. GroupChat：共享对话上下文，多轮反馈与终止条件
# =============================================================================


async def run_group_chat(objective: str, max_rounds: int = 3) -> SharedState:
    """模拟 RoundRobin GroupChat：writer 与 reviewer 轮流发言。

    两个安全阀缺一不可：语义终止条件 APPROVE + 硬上限 max_rounds。
    """
    state = SharedState(objective=objective)
    bus, _ = build_team(state)
    await bus.send(Message("user", "researcher", MessageKind.TASK, objective))

    for round_number in range(1, max_rounds + 1):
        draft = await bus.send(
            Message("groupchat", "writer", MessageKind.TASK, f"第 {round_number} 轮写作")
        )
        print(f"\n[Round {round_number}] writer:\n{draft.content}")
        review = await bus.send(
            Message("groupchat", "reviewer", MessageKind.FEEDBACK, "审查最新 draft")
        )
        print(f"[Round {round_number}] reviewer: {review.content}")
        if "APPROVE" in review.content:
            state.completed_steps.append("groupchat-approved")
            break
    else:
        state.put_artifact("stop_reason", "达到最大轮次，需人工介入")
    return state


# =============================================================================
# 6. Hierarchical Flow：主管规划/委派/验收，专家执行
# =============================================================================


async def run_hierarchical_flow(objective: str) -> SharedState:
    """主管不直接完成所有工作，而是维护计划并向专家派工。"""
    state = SharedState(objective=objective)
    bus, _ = build_team(state)
    state.assignments.update(
        researcher="收集事实", writer="撰写与修订", reviewer="质量验收"
    )

    await bus.send(Message("manager", "researcher", MessageKind.TASK, objective))
    await bus.send(Message("manager", "writer", MessageKind.TASK, "根据研究结果写初稿"))

    for _ in range(2):
        review = await bus.send(
            Message("manager", "reviewer", MessageKind.TASK, "验收最新初稿")
        )
        if "APPROVE" in review.content:
            break
        await bus.send(
            Message("manager", "writer", MessageKind.FEEDBACK, review.content)
        )

    final = await bus.send(
        Message("orchestrator", "manager", MessageKind.DECISION, "汇总最终结果")
    )
    state.put_artifact("final_report", final.content)
    state.completed_steps.append("manager-accepted")
    print(final.content)
    return state


# =============================================================================
# 7. 状态管理：消息、共享工作区、快照持久化
# =============================================================================


class JsonStateStore:
    """教学用 JSON 状态仓库；生产环境应考虑锁、事务、加密和 schema 迁移。"""

    def save(self, state: SharedState, path: Path) -> None:
        envelope = {
            "schema_version": 1,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "state": state.snapshot(),
        }
        path.write_text(json.dumps(envelope, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self, path: Path) -> SharedState:
        envelope = json.loads(path.read_text(encoding="utf-8"))
        if envelope.get("schema_version") != 1:
            raise ValueError("不支持的状态版本")
        return SharedState.from_snapshot(envelope["state"])


async def run_state_demo(objective: str) -> None:
    state = await run_sequential_flow(objective)
    # 用内存快照演示恢复，真实 API 生成的消息和产物同样可以被持久化。
    serialized = json.dumps(state.snapshot(), ensure_ascii=False)
    restored = SharedState.from_snapshot(json.loads(serialized))
    restored.put_artifact("resumed", True)
    print("\n状态恢复结果：")
    print(f"revision={restored.revision}, artifacts={list(restored.artifacts)}")
    print(f"messages={len(restored.messages)}, steps={restored.completed_steps}")


# =============================================================================
# 8. AutoGen 真实模板（默认不执行）
# =============================================================================


async def autogen_groupchat_template(task: str) -> Any:
    """AutoGen AgentChat 0.4+：RoundRobin 对话 + 明确终止条件。

    学习点：所有参与者共享对话上下文；每次发言会广播给团队。
    """
    try:
        agents_module = importlib.import_module("autogen_agentchat.agents")
        conditions_module = importlib.import_module("autogen_agentchat.conditions")
        teams_module = importlib.import_module("autogen_agentchat.teams")
        openai_module = importlib.import_module("autogen_ext.models.openai")
    except ImportError as exc:
        raise RuntimeError(
            "请安装：pip install 'autogen-agentchat' 'autogen-ext[openai]'"
        ) from exc

    AssistantAgent = agents_module.AssistantAgent
    MaxMessageTermination = conditions_module.MaxMessageTermination
    TextMentionTermination = conditions_module.TextMentionTermination
    RoundRobinGroupChat = teams_module.RoundRobinGroupChat
    OpenAIChatCompletionClient = openai_module.OpenAIChatCompletionClient
    model_client = OpenAIChatCompletionClient(
        model=get_model_name(), api_key=get_api_key(), base_url=get_base_url(),
        model_info={"vision": False, "function_calling": True, "json_output": False, "family": "unknown"},
    )
    writer = AssistantAgent(
        "writer",
        model_client=model_client,
        system_message=WRITER.system_prompt() + " 根据反馈修订；不要输出 APPROVE。",
    )
    reviewer = AssistantAgent(
        "reviewer",
        model_client=model_client,
        system_message=REVIEWER.system_prompt() + " 达标时仅在末尾输出 APPROVE。",
    )
    termination = TextMentionTermination("APPROVE") | MaxMessageTermination(8)
    team = RoundRobinGroupChat([writer, reviewer], termination_condition=termination)
    try:
        return await team.run(task=task)
    finally:
        await model_client.close()


async def autogen_selector_template(task: str) -> Any:
    """SelectorGroupChat：由模型根据描述动态选择下一位发言者。"""
    try:
        agents_module = importlib.import_module("autogen_agentchat.agents")
        conditions_module = importlib.import_module("autogen_agentchat.conditions")
        teams_module = importlib.import_module("autogen_agentchat.teams")
        openai_module = importlib.import_module("autogen_ext.models.openai")
    except ImportError as exc:
        raise RuntimeError("请先安装 AutoGen 可选依赖") from exc

    AssistantAgent = agents_module.AssistantAgent
    MaxMessageTermination = conditions_module.MaxMessageTermination
    TextMentionTermination = conditions_module.TextMentionTermination
    SelectorGroupChat = teams_module.SelectorGroupChat
    OpenAIChatCompletionClient = openai_module.OpenAIChatCompletionClient
    model_client = OpenAIChatCompletionClient(
        model=get_model_name(), api_key=get_api_key(), base_url=get_base_url(),
        model_info={"vision": False, "function_calling": True, "json_output": False, "family": "unknown"},
    )
    agents = [
        AssistantAgent("researcher", model_client=model_client, description=RESEARCHER.goal,
                       system_message=RESEARCHER.system_prompt()),
        AssistantAgent("writer", model_client=model_client, description=WRITER.goal,
                       system_message=WRITER.system_prompt()),
        AssistantAgent("reviewer", model_client=model_client, description=REVIEWER.goal,
                       system_message=REVIEWER.system_prompt() + " 达标后输出 APPROVE。"),
    ]
    team = SelectorGroupChat(
        agents,
        model_client=model_client,
        termination_condition=(
            TextMentionTermination("APPROVE") | MaxMessageTermination(12)
        ),
        allow_repeated_speaker=False,
    )
    try:
        return await team.run(task=task)
    finally:
        await model_client.close()


async def autogen_state_template(task: str, state_path: Path) -> None:
    """示意 AutoGen Team 的 save_state/load_state；恢复时使用相同团队结构。"""
    try:
        agents_module = importlib.import_module("autogen_agentchat.agents")
        conditions_module = importlib.import_module("autogen_agentchat.conditions")
        teams_module = importlib.import_module("autogen_agentchat.teams")
        openai_module = importlib.import_module("autogen_ext.models.openai")
    except ImportError as exc:
        raise RuntimeError("请先安装 AutoGen 可选依赖") from exc

    AssistantAgent = agents_module.AssistantAgent
    MaxMessageTermination = conditions_module.MaxMessageTermination
    RoundRobinGroupChat = teams_module.RoundRobinGroupChat
    OpenAIChatCompletionClient = openai_module.OpenAIChatCompletionClient
    model_client = OpenAIChatCompletionClient(
        model=get_model_name(), api_key=get_api_key(), base_url=get_base_url(),
        model_info={"vision": False, "function_calling": True, "json_output": False, "family": "unknown"},
    )
    agent = AssistantAgent("assistant", model_client=model_client)
    team = RoundRobinGroupChat(
        [agent], termination_condition=MaxMessageTermination(2)
    )
    try:
        await team.run(task=task)
        state_path.write_text(
            json.dumps(await team.save_state(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        await team.reset()
        await team.load_state(json.loads(state_path.read_text(encoding="utf-8")))
    finally:
        await model_client.close()


# =============================================================================
# 9. CrewAI 真实模板（默认不执行）
# =============================================================================


def create_crewai_llm(crewai_module: Any) -> Any:
    """为 CrewAI 显式注入 .env 中的 OpenAI 兼容模型配置。"""
    return crewai_module.LLM(
        model=f"openai/{get_model_name()}",
        api_key=get_api_key(),
        base_url=get_base_url(),
        temperature=0.2,
    )


def crewai_sequential_template(topic: str) -> Any:
    """CrewAI Sequential：Task 按顺序执行，context 显式声明依赖。"""
    try:
        crewai_module = importlib.import_module("crewai")
    except ImportError as exc:
        raise RuntimeError("请安装：pip install crewai") from exc

    CrewAgent = crewai_module.Agent
    Crew = crewai_module.Crew
    Process = crewai_module.Process
    Task = crewai_module.Task
    llm = create_crewai_llm(crewai_module)
    researcher = CrewAgent(
        role="Researcher",
        goal=RESEARCHER.goal,
        backstory="擅长把开放问题拆成可验证事实。",
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )
    writer = CrewAgent(
        role="Writer",
        goal=WRITER.goal,
        backstory="擅长将证据组织成结构清晰的内容。",
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )
    research_task = Task(
        description="围绕 {topic} 提炼三个关键事实与风险。",
        expected_output="带有事实、风险、待确认项的研究笔记。",
        agent=researcher,
    )
    writing_task = Task(
        description="根据研究笔记撰写学习总结，不得虚构信息。",
        expected_output="包含概念、对比、建议的 Markdown 总结。",
        agent=writer,
        context=[research_task],
    )
    crew = Crew(
        agents=[researcher, writer],
        tasks=[research_task, writing_task],
        process=Process.sequential,
        verbose=True,
    )
    return crew.kickoff(inputs={"topic": topic})


def crewai_hierarchical_template(topic: str) -> Any:
    """CrewAI Hierarchical：manager 负责规划和委派，成员负责专业执行。"""
    try:
        crewai_module = importlib.import_module("crewai")
    except ImportError as exc:
        raise RuntimeError("请安装：pip install crewai") from exc

    CrewAgent = crewai_module.Agent
    Crew = crewai_module.Crew
    Process = crewai_module.Process
    Task = crewai_module.Task
    llm = create_crewai_llm(crewai_module)
    researcher = CrewAgent(role="Researcher", goal=RESEARCHER.goal, llm=llm,
                           backstory="严谨的事实研究员", allow_delegation=False)
    writer = CrewAgent(role="Writer", goal=WRITER.goal, llm=llm,
                       backstory="清晰的技术作者", allow_delegation=False)
    manager = CrewAgent(role="Manager", goal=MANAGER.goal, llm=llm,
                        backstory="只规划、委派和验收，不包办专家工作",
                        allow_delegation=True)
    final_task = Task(
        description="研究 {topic} 并交付一份经过检查的学习指南。",
        expected_output="事实准确、结构完整、具有实践步骤的指南。",
    )
    crew = Crew(
        agents=[researcher, writer],
        tasks=[final_task],
        process=Process.hierarchical,
        manager_agent=manager,
        verbose=True,
    )
    return crew.kickoff(inputs={"topic": topic})


def crewai_flow_template() -> type[Any]:
    """CrewAI Flow：结构化 state 在多个步骤间传递。

    返回 Flow 类型而不直接 kickoff，便于学习者自行实例化和观察状态。
    """
    try:
        flow_module = importlib.import_module("crewai.flow.flow")
        pydantic_module = importlib.import_module("pydantic")
    except ImportError as exc:
        raise RuntimeError("请安装：pip install crewai") from exc

    Flow = flow_module.Flow
    listen = flow_module.listen
    start = flow_module.start
    BaseModel = pydantic_module.BaseModel

    class LearningState(BaseModel):
        topic: str = "Multi-Agent"
        research_notes: str = ""
        draft: str = ""
        approved: bool = False

    class LearningFlow(Flow):
        @start()
        def research(self) -> str:
            self.state.research_notes = "请在此处调用真实 CrewAI Agent 或工具。"
            return self.state.research_notes

        @listen(research)
        def write(self, notes: str) -> str:
            self.state.draft = f"主题：{self.state.topic}\n材料：{notes}"
            return self.state.draft

        @listen(write)
        def review(self, draft: str) -> bool:
            self.state.approved = "材料" in draft
            return self.state.approved

    return LearningFlow


# =============================================================================
# 10. 练习入口
# =============================================================================


async def run_roles_demo() -> None:
    for role in (RESEARCHER, WRITER, REVIEWER, MANAGER):
        print(f"\n--- {role.name} ---\n{role.system_prompt()}")


async def async_main(section: str, objective: str) -> None:
    if section == "compare":
        print_comparison()
    elif section == "roles":
        await run_roles_demo()
    elif section == "sequential":
        await run_sequential_flow(objective)
    elif section == "groupchat":
        await run_group_chat(objective)
    elif section == "hierarchical":
        await run_hierarchical_flow(objective)
    elif section == "state":
        await run_state_demo(objective)
    elif section == "autogen-groupchat":
        print(await autogen_groupchat_template(objective))
    elif section == "autogen-selector":
        print(await autogen_selector_template(objective))
    elif section == "crewai-sequential":
        print(crewai_sequential_template(objective))
    elif section == "crewai-hierarchical":
        print(crewai_hierarchical_template(objective))
    elif section == "all":
        print("\n=== 1. 框架对比 ===")
        print_comparison()
        print("\n=== 2. 角色定义 ===")
        await run_roles_demo()
        print("\n=== 3. Sequential ===")
        await run_sequential_flow(objective)
        print("\n=== 4. GroupChat ===")
        await run_group_chat(objective)
        print("\n=== 5. Hierarchical ===")
        await run_hierarchical_flow(objective)
        print("\n=== 6. State ===")
        await run_state_demo(objective)
    else:
        raise ValueError(f"未知章节：{section}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "section",
        nargs="?",
        default="all",
        choices=(
            "all", "compare", "roles", "sequential", "groupchat", "hierarchical", "state",
            "autogen-groupchat", "autogen-selector", "crewai-sequential", "crewai-hierarchical",
        ),
        help="选择要运行的学习章节（默认 all）",
    )
    parser.add_argument(
        "--objective",
        default="如何设计可靠的 Multi-Agent 系统",
        help="传给真实模型团队的学习任务",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    asyncio.run(async_main(args.section, args.objective))


if __name__ == "__main__":
    main()
