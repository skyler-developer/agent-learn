"""Agent 综合学习模板：ReAct、Planning、Tool Calling、工具封装与 Memory。

学习目标：
1. Planning：先把复杂目标拆成可跟踪的步骤。
2. ReAct：循环执行「决策 -> 工具调用 -> 观察 -> 再决策」。
3. Tool Calling：用 JSON Schema 向模型描述工具，并解析模型返回的调用。
4. 工具开发：演示如何安全封装 HTTP API 和数据库查询。
5. Memory：区分当前任务的工作记忆与跨任务的长期记忆。
6. 错误处理：瞬时错误自动重试，重试耗尽后调用降级工具。

默认演示完全离线，不需要 API Key：
    python3 Agent-Coding/Three_Week/One_Day.py

如需使用真实 OpenAI Tool Calling，可阅读 ``OpenAIToolCallingModel``，并将
``RuleBasedModel`` 替换为 ``OpenAIToolCallingModel(model="gpt-4.1-mini")``。
"""

from __future__ import annotations

import ast
import json
import operator
from importlib import import_module
import sqlite3
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


JsonObject = dict[str, Any]
ToolFunction = Callable[..., Any]


# =============================================================================
# 1. Tool Calling：Schema、调用协议和工具执行结果
# =============================================================================


class ToolError(RuntimeError):
    """所有工具错误的基类。"""


class TransientToolError(ToolError):
    """超时、限流、临时网络故障等可重试错误。"""


class PermanentToolError(ToolError):
    """参数非法、无权限等重试也无法恢复的错误。"""


@dataclass(frozen=True)
class ToolSchema:
    """OpenAI Function Calling 风格的工具说明书。

    ``parameters`` 遵循 JSON Schema：
    - type：参数整体类型，函数参数通常为 object；
    - properties：每个参数的类型、描述和约束；
    - required：必填参数；
    - additionalProperties=False：禁止模型虚构未声明参数。
    """

    name: str
    description: str
    parameters: JsonObject

    def __post_init__(self) -> None:
        if not self.name or not self.name.replace("_", "").isalnum():
            raise ValueError("工具名只能包含字母、数字和下划线")
        if not self.description.strip():
            raise ValueError(f"工具 {self.name} 必须提供明确描述")
        if self.parameters.get("type") != "object":
            raise ValueError(f"工具 {self.name} 的 parameters.type 必须为 object")

    def as_openai_tool(self) -> JsonObject:
        """转换为 OpenAI ``tools=[...]`` 所需的数据结构。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def validate_arguments(self, arguments: JsonObject) -> None:
        """执行端仍需校验参数，不能盲目信任模型生成的 JSON。"""
        properties = self.parameters.get("properties", {})
        required = self.parameters.get("required", [])

        missing = [key for key in required if key not in arguments]
        if missing:
            raise PermanentToolError(f"缺少必填参数：{missing}")

        if self.parameters.get("additionalProperties") is False:
            unknown = set(arguments) - set(properties)
            if unknown:
                raise PermanentToolError(f"包含未声明参数：{sorted(unknown)}")

        python_types = {
            "string": str,
            "integer": int,
            "number": (int, float),
            "boolean": bool,
            "array": list,
            "object": dict,
        }
        for key, value in arguments.items():
            rule = properties.get(key, {})
            expected = python_types.get(rule.get("type"))
            if expected and not isinstance(value, expected):
                raise PermanentToolError(
                    f"参数 {key} 类型错误：期望 {rule['type']}，实际 {type(value).__name__}"
                )
            if "enum" in rule and value not in rule["enum"]:
                raise PermanentToolError(f"参数 {key} 必须是 {rule['enum']} 之一")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if "minimum" in rule and value < rule["minimum"]:
                    raise PermanentToolError(f"参数 {key} 不能小于 {rule['minimum']}")
                if "maximum" in rule and value > rule["maximum"]:
                    raise PermanentToolError(f"参数 {key} 不能大于 {rule['maximum']}")


@dataclass(frozen=True)
class ToolCall:
    """模型生成的结构化函数调用，而不是模型直接执行函数。"""

    id: str
    name: str
    arguments: JsonObject


@dataclass(frozen=True)
class ToolResult:
    """统一返回结构，使模型能够理解成功、失败、重试和降级。"""

    ok: bool
    tool_call_id: str
    tool_name: str
    data: Any = None
    error_code: str | None = None
    error_message: str | None = None
    attempts: int = 1
    degraded: bool = False

    def as_dict(self) -> JsonObject:
        return {
            "ok": self.ok,
            "tool_call_id": self.tool_call_id,
            "tool_name": self.tool_name,
            "data": self.data,
            "error": (
                {"code": self.error_code, "message": self.error_message}
                if self.error_code
                else None
            ),
            "meta": {"attempts": self.attempts, "degraded": self.degraded},
        }


@dataclass
class Tool:
    """把普通 Python 函数包装成 Agent 工具。

    ``fallback`` 与主函数签名一致。主函数的瞬时错误在重试耗尽后才会触发它；
    参数错误等永久错误不会重试，避免无意义请求。
    """

    schema: ToolSchema
    function: ToolFunction
    max_attempts: int = 3
    retry_delay_seconds: float = 0.05
    fallback: ToolFunction | None = None

    def invoke(self, call: ToolCall) -> ToolResult:
        self.schema.validate_arguments(call.arguments)
        last_error: Exception | None = None

        for attempt in range(1, self.max_attempts + 1):
            try:
                data = self.function(**call.arguments)
                return ToolResult(
                    ok=True,
                    tool_call_id=call.id,
                    tool_name=call.name,
                    data=data,
                    attempts=attempt,
                )
            except (TransientToolError, TimeoutError, ConnectionError) as exc:
                last_error = exc
                if attempt < self.max_attempts:
                    # 生产环境常用指数退避 + 随机抖动；此处缩短等待便于演示。
                    time.sleep(self.retry_delay_seconds * (2 ** (attempt - 1)))
            except PermanentToolError:
                raise
            except Exception as exc:
                raise PermanentToolError(f"工具内部错误：{exc}") from exc

        if self.fallback is not None:
            try:
                data = self.fallback(**call.arguments)
                return ToolResult(
                    ok=True,
                    tool_call_id=call.id,
                    tool_name=call.name,
                    data=data,
                    attempts=self.max_attempts,
                    degraded=True,
                )
            except Exception as exc:
                last_error = exc

        return ToolResult(
            ok=False,
            tool_call_id=call.id,
            tool_name=call.name,
            error_code="TOOL_UNAVAILABLE",
            error_message=str(last_error),
            attempts=self.max_attempts,
            degraded=False,
        )


class ToolRegistry:
    """工具注册中心：向模型提供 Schema，按名称安全分发工具调用。"""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.schema.name in self._tools:
            raise ValueError(f"工具已注册：{tool.schema.name}")
        self._tools[tool.schema.name] = tool

    def schemas(self) -> list[JsonObject]:
        return [tool.schema.as_openai_tool() for tool in self._tools.values()]

    def invoke(self, call: ToolCall) -> ToolResult:
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolResult(
                ok=False,
                tool_call_id=call.id,
                tool_name=call.name,
                error_code="UNKNOWN_TOOL",
                error_message=f"未注册工具：{call.name}",
            )
        try:
            return tool.invoke(call)
        except PermanentToolError as exc:
            return ToolResult(
                ok=False,
                tool_call_id=call.id,
                tool_name=call.name,
                error_code="INVALID_TOOL_ARGUMENTS",
                error_message=str(exc),
            )


# =============================================================================
# 2. 工具开发：把 HTTP API、数据库和本地函数封装为工具
# =============================================================================


class JsonApiClient:
    """通用 HTTP JSON 客户端示例；负责超时、状态码和 JSON 解析。

    API Key 应从环境变量或密钥系统读取，绝不能让模型生成或直接看到。
    """

    def __init__(self, base_url: str, headers: dict[str, str] | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.headers = headers or {}

    def get(self, path: str, params: JsonObject, timeout: float = 5.0) -> Any:
        url = f"{self.base_url}/{path.lstrip('/')}?{urlencode(params)}"
        request = Request(url, headers={"Accept": "application/json", **self.headers})
        try:
            with urlopen(request, timeout=timeout) as response:  # noqa: S310
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            if exc.code == 429 or 500 <= exc.code < 600:
                raise TransientToolError(f"HTTP 临时错误：{exc.code}") from exc
            raise PermanentToolError(f"HTTP 请求被拒绝：{exc.code}") from exc
        except (TimeoutError, URLError) as exc:
            raise TransientToolError(f"网络请求失败：{exc}") from exc
        except json.JSONDecodeError as exc:
            raise PermanentToolError("API 返回了非法 JSON") from exc


class DemoWeatherService:
    """模拟真实 API：前两次调用失败，用于观察重试后成功。"""

    def __init__(self) -> None:
        self.calls = 0

    def get_current(self, city: str, unit: str) -> JsonObject:
        self.calls += 1
        if self.calls <= 2:
            raise TransientToolError("模拟天气 API 暂时超时")
        celsius = {"北京": 26, "上海": 29}.get(city)
        if celsius is None:
            raise PermanentToolError(f"暂不支持城市：{city}")
        temperature = celsius if unit == "celsius" else round(celsius * 9 / 5 + 32, 1)
        return {
            "city": city,
            "temperature": temperature,
            "unit": unit,
            "condition": "晴",
            "source": "primary_weather_api",
        }


WEATHER_CACHE: dict[str, JsonObject] = {
    "北京": {
        "city": "北京",
        "temperature": 25,
        "unit": "celsius",
        "condition": "晴（缓存）",
        "source": "local_cache",
    }
}


def cached_weather(city: str, unit: str) -> JsonObject:
    """主天气 API 不可用时的降级策略。"""
    cached = WEATHER_CACHE.get(city)
    if cached is None:
        raise PermanentToolError("缓存中也没有该城市")
    result = dict(cached)
    if unit == "fahrenheit":
        result["temperature"] = round(result["temperature"] * 9 / 5 + 32, 1)
        result["unit"] = unit
    return result


class SalesRepository:
    """数据库封装示例：只暴露受控业务查询，不允许模型直接提交 SQL。

    安全要点：
    - SQL 写在代码中，Agent 只能填写受限业务参数；
    - 使用 ``?`` 参数绑定，避免 SQL 注入；
    - 查询结果转换为 JSON 兼容结构后再返回给模型；
    - 生产环境还应使用只读账号、超时、行数限制和审计日志。
    """

    def __init__(self) -> None:
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript(
            """
            CREATE TABLE sales (
                id INTEGER PRIMARY KEY,
                city TEXT NOT NULL,
                sale_date TEXT NOT NULL,
                amount REAL NOT NULL
            );
            INSERT INTO sales(city, sale_date, amount) VALUES
                ('北京', '2026-07-11', 980.0),
                ('北京', '2026-07-12', 1250.0),
                ('北京', '2026-07-13', 1500.0),
                ('上海', '2026-07-13', 2100.0);
            """
        )

    def query_summary(self, city: str, start_date: str, end_date: str) -> JsonObject:
        rows = self.connection.execute(
            """
            SELECT city, COUNT(*) AS order_count, ROUND(SUM(amount), 2) AS total_amount
            FROM sales
            WHERE city = ? AND sale_date BETWEEN ? AND ?
            GROUP BY city
            LIMIT 100
            """,
            (city, start_date, end_date),
        ).fetchall()
        return {
            "filters": {"city": city, "start_date": start_date, "end_date": end_date},
            "rows": [dict(row) for row in rows],
            "source": "sqlite_readonly_repository",
        }


_ALLOWED_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_ALLOWED_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_ALLOWED_FUNCTIONS = {"abs": abs, "min": min, "max": max, "round": round}


def safe_calculate(expression: str) -> int | float:
    """AST 白名单计算器；永远不要对模型输入直接调用 ``eval``。"""

    def evaluate(node: ast.AST) -> int | float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINARY_OPERATORS:
            return _ALLOWED_BINARY_OPERATORS[type(node.op)](
                evaluate(node.left), evaluate(node.right)
            )
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPERATORS:
            return _ALLOWED_UNARY_OPERATORS[type(node.op)](evaluate(node.operand))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _ALLOWED_FUNCTIONS
            and not node.keywords
        ):
            return _ALLOWED_FUNCTIONS[node.func.id](*map(evaluate, node.args))
        raise PermanentToolError("表达式包含不允许的语法")

    try:
        return evaluate(ast.parse(expression, mode="eval"))
    except SyntaxError as exc:
        raise PermanentToolError("数学表达式语法错误") from exc


def build_tools() -> ToolRegistry:
    weather_service = DemoWeatherService()
    sales_repository = SalesRepository()
    registry = ToolRegistry()

    registry.register(
        Tool(
            schema=ToolSchema(
                name="get_weather",
                description=(
                    "查询指定城市的当前天气。用户询问实时天气、温度或户外活动条件时使用；"
                    "不要用于历史天气。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "城市中文名，例如北京"},
                        "unit": {
                            "type": "string",
                            "enum": ["celsius", "fahrenheit"],
                            "description": "温度单位",
                        },
                    },
                    "required": ["city", "unit"],
                    "additionalProperties": False,
                },
            ),
            function=weather_service.get_current,
            max_attempts=3,
            fallback=cached_weather,
        )
    )
    registry.register(
        Tool(
            schema=ToolSchema(
                name="query_sales_summary",
                description=(
                    "按城市和日期范围查询销售订单数与销售总额。仅执行受控只读聚合查询，"
                    "不能执行任意 SQL、写入或删除数据。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "销售城市"},
                        "start_date": {
                            "type": "string",
                            "description": "开始日期，格式 YYYY-MM-DD",
                        },
                        "end_date": {
                            "type": "string",
                            "description": "结束日期，格式 YYYY-MM-DD",
                        },
                    },
                    "required": ["city", "start_date", "end_date"],
                    "additionalProperties": False,
                },
            ),
            function=sales_repository.query_summary,
            max_attempts=1,
        )
    )
    registry.register(
        Tool(
            schema=ToolSchema(
                name="calculator",
                description="计算只包含基础四则运算及 abs/min/max/round 的数学表达式。",
                parameters={
                    "type": "object",
                    "properties": {
                        "expression": {"type": "string", "description": "数学表达式"}
                    },
                    "required": ["expression"],
                    "additionalProperties": False,
                },
            ),
            function=safe_calculate,
            max_attempts=1,
        )
    )
    return registry


# =============================================================================
# 3. Memory：工作记忆、对话轨迹和长期记忆
# =============================================================================


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class PlanStep:
    description: str
    status: StepStatus = StepStatus.PENDING


@dataclass
class Trace:
    """记录可观察的决策摘要、Action 和 Observation，不要求暴露模型隐式思维链。"""

    rationale: str
    action: str
    observation: JsonObject


@dataclass
class WorkingMemory:
    objective: str
    plan: list[PlanStep] = field(default_factory=list)
    traces: list[Trace] = field(default_factory=list)
    scratchpad: dict[str, Any] = field(default_factory=dict)

    def add_trace(self, rationale: str, action: str, observation: JsonObject) -> None:
        self.traces.append(Trace(rationale, action, observation))


class LongTermMemory:
    """内存版长期记忆；生产中可替换为数据库、Store 或向量库。"""

    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    def remember(self, key: str, value: str) -> None:
        self._store[key] = value

    def recall(self, key: str, default: str = "") -> str:
        return self._store.get(key, default)

    def search(self, query: str) -> dict[str, str]:
        normalized = query.lower()
        return {
            key: value
            for key, value in self._store.items()
            if normalized in key.lower() or normalized in value.lower()
        }


# =============================================================================
# 4. Planning：初始规划和失败后的动态重规划
# =============================================================================


class Planner(Protocol):
    def create_plan(self, objective: str, memory: LongTermMemory) -> list[PlanStep]: ...

    def replan(
        self, objective: str, plan: list[PlanStep], failed_tool: str
    ) -> list[PlanStep]: ...


class DemoPlanner:
    """教学规划器；真实项目可让 LLM 结构化输出 PlanStep。"""

    def create_plan(self, objective: str, memory: LongTermMemory) -> list[PlanStep]:
        style = memory.recall("report_style", "简洁")
        return [
            PlanStep("调用天气 API，获取北京实时天气"),
            PlanStep("通过只读数据库工具查询北京近三天销售汇总"),
            PlanStep("调用安全计算器计算跑步舒适度"),
            PlanStep(f"结合工具结果，按{style}风格形成答复"),
        ]

    def replan(
        self, objective: str, plan: list[PlanStep], failed_tool: str
    ) -> list[PlanStep]:
        del objective
        plan.append(PlanStep(f"工具 {failed_tool} 无法恢复，使用已有信息回答并明确缺失项"))
        return plan


# =============================================================================
# 5. ReAct 模型：离线规则模型 + 真实 OpenAI Tool Calling 适配器
# =============================================================================


@dataclass(frozen=True)
class Decision:
    """一次决策可以包含多个并行工具调用，或一个最终答案。"""

    rationale: str
    tool_calls: tuple[ToolCall, ...] = ()
    final_answer: str | None = None


class AgentModel(Protocol):
    def decide(
        self,
        memory: WorkingMemory,
        long_term_memory: LongTermMemory,
        tool_schemas: list[JsonObject],
    ) -> Decision: ...


class RuleBasedModel:
    """用确定性规则模拟 LLM，确保学习示例离线即可运行。"""

    def decide(
        self,
        memory: WorkingMemory,
        long_term_memory: LongTermMemory,
        tool_schemas: list[JsonObject],
    ) -> Decision:
        del tool_schemas
        if "weather" not in memory.scratchpad:
            return Decision(
                rationale="任务包含实时天气，需要先获取外部信息。",
                tool_calls=(
                    ToolCall("call_weather", "get_weather", {"city": "北京", "unit": "celsius"}),
                ),
            )
        if "sales" not in memory.scratchpad:
            return Decision(
                rationale="天气已获得，继续通过受控只读查询获取销售数据。",
                tool_calls=(
                    ToolCall(
                        "call_sales",
                        "query_sales_summary",
                        {
                            "city": "北京",
                            "start_date": "2026-07-11",
                            "end_date": "2026-07-13",
                        },
                    ),
                ),
            )
        if "score" not in memory.scratchpad:
            temperature = memory.scratchpad["weather"]["temperature"]
            return Decision(
                rationale="根据天气温度调用计算器，避免模型自行心算。",
                tool_calls=(
                    ToolCall(
                        "call_calculator",
                        "calculator",
                        {"expression": f"max(0, 100 - abs({temperature} - 20) * 5)"},
                    ),
                ),
            )

        weather = memory.scratchpad["weather"]
        sales = memory.scratchpad["sales"]
        score = memory.scratchpad["score"]
        rows = sales["rows"]
        sales_text = (
            f"{rows[0]['order_count']} 笔、总额 {rows[0]['total_amount']} 元"
            if rows
            else "无记录"
        )
        style = long_term_memory.recall("report_style", "简洁")
        return Decision(
            rationale="计划所需信息已齐全，可以汇总最终答案。",
            final_answer=(
                f"北京当前{weather['condition']}，{weather['temperature']}℃，"
                f"跑步舒适度 {score}/100；近三天销售为 {sales_text}。"
                f"建议短距离慢跑并及时补水。（风格：{style}）"
            ),
        )


class OpenAIToolCallingModel:
    """真实 OpenAI Function Calling 适配器（默认演示不实例化）。

    LangChain 的 ``bind_tools`` 会把本文件定义的 OpenAI JSON Schema 发给模型；
    模型返回 ``tool_calls`` 后，本类将其转换成统一的 ``Decision``。
    工具仍由本地 ``ToolRegistry`` 执行，模型本身不会执行 Python 函数。
    """

    def __init__(self, model: str = "gpt-4.1-mini") -> None:
        try:
            # 动态导入让离线演示不强制依赖 OpenAI SDK。
            chat_openai = import_module("langchain_openai").ChatOpenAI
        except (ImportError, AttributeError) as exc:
            raise RuntimeError("请先安装 langchain-openai") from exc
        self.model = chat_openai(model=model, temperature=0)

    def decide(
        self,
        memory: WorkingMemory,
        long_term_memory: LongTermMemory,
        tool_schemas: list[JsonObject],
    ) -> Decision:
        try:
            messages_module = import_module("langchain_core.messages")
            human_message = messages_module.HumanMessage
            system_message = messages_module.SystemMessage
        except (ImportError, AttributeError) as exc:
            raise RuntimeError("请先安装 langchain-core") from exc

        # 每轮把观察轨迹放回上下文；生产环境可以改成消息持久化/checkpointer。
        context = {
            "objective": memory.objective,
            "plan": [
                {"step": step.description, "status": step.status.value}
                for step in memory.plan
            ],
            "observations": [trace.observation for trace in memory.traces],
            "preferences": long_term_memory.search("style"),
        }
        bound_model = self.model.bind_tools(tool_schemas, tool_choice="auto")
        response = bound_model.invoke(
            [
                system_message(
                    content=(
                        "你是工具型 Agent。根据目标和已有观察选择工具；信息充足时直接回答。"
                        "不要声称已经执行尚未调用的工具。"
                    )
                ),
                human_message(content=json.dumps(context, ensure_ascii=False)),
            ]
        )

        calls: list[ToolCall] = []
        for raw_call in response.tool_calls:
            calls.append(
                ToolCall(
                    id=raw_call.get("id", f"call_{len(calls)}"),
                    name=raw_call["name"],
                    arguments=raw_call["args"],
                )
            )
        if calls:
            return Decision(rationale="模型根据目标选择了外部工具。", tool_calls=tuple(calls))
        return Decision(rationale="模型判断信息已经足够。", final_answer=str(response.content))


# =============================================================================
# 6. Agent 执行器：Planning -> ReAct -> Tool -> Observation -> Memory
# =============================================================================


class ReActAgent:
    def __init__(
        self,
        model: AgentModel,
        planner: Planner,
        tools: ToolRegistry,
        long_term_memory: LongTermMemory,
        max_iterations: int = 10,
    ) -> None:
        self.model = model
        self.planner = planner
        self.tools = tools
        self.long_term_memory = long_term_memory
        self.max_iterations = max_iterations

    def run(self, objective: str) -> tuple[str, WorkingMemory]:
        memory = WorkingMemory(objective=objective)
        memory.plan = self.planner.create_plan(objective, self.long_term_memory)

        for _ in range(self.max_iterations):
            decision = self.model.decide(memory, self.long_term_memory, self.tools.schemas())

            if decision.final_answer is not None:
                self._complete_next_step(memory)
                memory.add_trace(
                    decision.rationale,
                    "finish",
                    {"ok": True, "final_answer": decision.final_answer},
                )
                return decision.final_answer, memory

            if not decision.tool_calls:
                raise RuntimeError("模型必须返回 tool_calls 或 final_answer")

            # 多个互不依赖的调用可在生产中用线程池/asyncio 并发；这里顺序执行便于学习。
            for call in decision.tool_calls:
                self._start_next_step(memory)
                result = self.tools.invoke(call)
                memory.add_trace(
                    decision.rationale,
                    f"{call.name}({json.dumps(call.arguments, ensure_ascii=False)})",
                    result.as_dict(),
                )
                if result.ok:
                    self._save_result(memory, result)
                    self._complete_next_step(memory)
                else:
                    self._fail_running_step(memory)
                    memory.plan = self.planner.replan(objective, memory.plan, call.name)

        raise RuntimeError(f"超过最大循环次数 {self.max_iterations}，为避免死循环而终止")

    @staticmethod
    def _start_next_step(memory: WorkingMemory) -> None:
        for step in memory.plan:
            if step.status == StepStatus.PENDING:
                step.status = StepStatus.RUNNING
                return

    @staticmethod
    def _complete_next_step(memory: WorkingMemory) -> None:
        for step in memory.plan:
            if step.status in (StepStatus.RUNNING, StepStatus.PENDING):
                step.status = StepStatus.COMPLETED
                return

    @staticmethod
    def _fail_running_step(memory: WorkingMemory) -> None:
        for step in memory.plan:
            if step.status == StepStatus.RUNNING:
                step.status = StepStatus.FAILED
                return

    @staticmethod
    def _save_result(memory: WorkingMemory, result: ToolResult) -> None:
        key_by_tool = {
            "get_weather": "weather",
            "query_sales_summary": "sales",
            "calculator": "score",
        }
        memory.scratchpad[key_by_tool.get(result.tool_name, result.tool_name)] = result.data


# =============================================================================
# 7. 运行教学演示
# =============================================================================


def main() -> None:
    long_term_memory = LongTermMemory()
    long_term_memory.remember("report_style", "简洁中文")
    long_term_memory.remember("preferred_temperature_unit", "celsius")

    tools = build_tools()
    agent = ReActAgent(
        model=RuleBasedModel(),  # 有 OPENAI_API_KEY 时可替换为 OpenAIToolCallingModel()
        planner=DemoPlanner(),
        tools=tools,
        long_term_memory=long_term_memory,
    )
    answer, working_memory = agent.run(
        "查询北京天气和近三天销售数据，并判断今天是否适合跑步"
    )

    print("=== OpenAI Tool Schemas ===")
    print(json.dumps(tools.schemas(), ensure_ascii=False, indent=2))

    print("\n=== Planning ===")
    for index, step in enumerate(working_memory.plan, start=1):
        print(f"{index}. [{step.status.value}] {step.description}")

    print("\n=== ReAct Trace ===")
    for index, trace in enumerate(working_memory.traces, start=1):
        print(f"\n循环 {index}")
        print("Decision   :", trace.rationale)
        print("Action     :", trace.action)
        print("Observation:", json.dumps(trace.observation, ensure_ascii=False))

    print("\n=== Working Memory ===")
    print(json.dumps(working_memory.scratchpad, ensure_ascii=False, indent=2))

    print("\n=== Final Answer ===")
    print(answer)


if __name__ == "__main__":
    main()
