"""第 4 周：LLM 系统性能优化学习模板。

覆盖内容：
1. 缓存：用 Redis/内存缓存 LLM 响应和 Embedding，并正确设计缓存键。
2. 异步：用 asyncio 控制并发、超时、重试；提供 aiohttp HTTP 调用模板。
3. 批处理：Embedding 固定批处理、按长度分桶、LLM 并发批处理。
4. 推理：vLLM 的 OpenAI 兼容接口，以及 TensorRT-LLM 部署配置模板。
5. 观测：对比串行/并发耗时，统计缓存命中率与吞吐量。

默认运行的是完全离线的 Fake 模型，不需要 Redis、GPU 或 API Key：
    python3 Agent-Coding/Four_Week/One_Day.py

按章节运行：
    python3 Agent-Coding/Four_Week/One_Day.py cache
    python3 Agent-Coding/Four_Week/One_Day.py async
    python3 Agent-Coding/Four_Week/One_Day.py batch
    python3 Agent-Coding/Four_Week/One_Day.py inference

真实服务可选依赖：
    pip install "redis>=5" "aiohttp>=3.9" "openai>=1"

本文件刻意把基础设施抽象为 Protocol：学习时先运行 Fake 实现，再替换成真实适配器。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar


T = TypeVar("T")
JsonValue = dict[str, Any] | list[Any] | str | int | float | bool | None


# =============================================================================
# 0. 公共协议与 Fake 服务：先离线理解设计，再替换为真实服务
# =============================================================================


class AsyncCache(Protocol):
    """异步缓存最小接口；内存和 Redis 实现都遵循它。"""

    async def get(self, key: str) -> str | None: ...

    async def set(self, key: str, value: str, ttl_seconds: int) -> None: ...


class EmbeddingClient(Protocol):
    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class LLMClient(Protocol):
    async def complete(
        self,
        prompt: str,
        *,
        model: str,
        temperature: float = 0.0,
    ) -> str: ...


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    writes: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


# ---------------------------------------------------------------------------
# MemoryAsyncCache — 内存缓存（可运行，无需 Redis）
# ---------------------------------------------------------------------------


class MemoryAsyncCache:
    """可运行的 Redis 替身，支持 TTL，仅用于学习和单进程测试。

    生产环境应使用后面的 RedisAsyncCache：内存缓存不能跨进程共享，
    程序重启后也会丢失。
    """

    def __init__(self) -> None:
        self._data: dict[str, tuple[float, str]] = {}

    async def get(self, key: str) -> str | None:
        item = self._data.get(key)
        if item is None:
            return None
        expires_at, value = item
        if time.monotonic() >= expires_at:
            self._data.pop(key, None)
            return None
        return value

    async def set(self, key: str, value: str, ttl_seconds: int) -> None:
        self._data[key] = (time.monotonic() + ttl_seconds, value)


# ---------------------------------------------------------------------------
# RedisAsyncCache — 真实 Redis 适配器
# ---------------------------------------------------------------------------


class RedisAsyncCache:
    """真实 Redis 适配器。

    使用示例：
        cache = RedisAsyncCache("redis://localhost:6379/0")
        await cache.set("demo", "value", ttl_seconds=60)
        await cache.close()

    依赖使用时才导入，因此默认离线示例无需安装 redis。
    """

    def __init__(self, url: str = "redis://localhost:6379/0") -> None:
        try:
            from redis.asyncio import Redis
        except ImportError as exc:
            raise RuntimeError("请先执行：pip install 'redis>=5'") from exc
        self._client = Redis.from_url(url, decode_responses=True)

    async def get(self, key: str) -> str | None:
        value: str | None = await self._client.get(key)
        return value

    async def set(self, key: str, value: str, ttl_seconds: int) -> None:
        await self._client.set(key, value, ex=ttl_seconds)

    async def close(self) -> None:
        await self._client.aclose()


# ---------------------------------------------------------------------------
# Fake 服务 — 离线可运行，模拟延迟与故障
# ---------------------------------------------------------------------------


class FakeEmbeddingClient:
    """模拟网络延迟，并稳定地产生固定维度向量。"""

    def __init__(self, latency: float = 0.08, dimensions: int = 8) -> None:
        self.latency = latency
        self.dimensions = dimensions
        self.request_count = 0

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.request_count += 1
        await asyncio.sleep(self.latency)
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vector = [round(digest[i] / 255.0, 6) for i in range(self.dimensions)]
            vectors.append(vector)
        return vectors


class FakeLLMClient:
    """模拟 LLM；可设置失败率来练习重试。"""

    def __init__(self, latency: float = 0.12, failure_rate: float = 0.0) -> None:
        self.latency = latency
        self.failure_rate = failure_rate
        self.request_count = 0

    async def complete(
        self,
        prompt: str,
        *,
        model: str,
        temperature: float = 0.0,
    ) -> str:
        self.request_count += 1
        await asyncio.sleep(self.latency)
        if random.random() < self.failure_rate:
            raise ConnectionError("模拟的临时网络错误")
        return f"[{model}, temperature={temperature}] 回答：{prompt[:32]}"


# =============================================================================
# 1. 缓存策略：稳定缓存键、TTL、Cache Aside、Single Flight
# =============================================================================


def stable_cache_key(namespace: str, payload: JsonValue, version: str = "v1") -> str:
    """把所有影响结果的参数放入 payload，生成短且稳定的缓存键。

    sort_keys 保证字典字段顺序不影响哈希；version 用于模型/Prompt 升级后失效。
    注意：不要把明文隐私放进 key；哈希虽不可直接阅读，但仍应隔离用户命名空间。
    """

    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"{namespace}:{version}:{digest}"


class CachedAIService:
    """组合 LLM、Embedding 与缓存，并收集命中率。

    ``_locks`` 实现进程内 Single Flight：同一缓存键并发未命中时，只有一个请求
    真正访问模型。多进程生产环境需改为 Redis 分布式锁，或允许少量重复计算。
    """

    def __init__(
        self,
        cache: AsyncCache,
        llm: LLMClient,
        embedding: EmbeddingClient,
    ) -> None:
        self.cache = cache
        self.llm = llm
        self.embedding = embedding
        self.stats = CacheStats()
        self._locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    async def complete(
        self,
        prompt: str,
        *,
        system_prompt: str = "你是一个教学助手",
        model: str = "fake-chat-model",
        temperature: float = 0.0,
        user_scope: str = "public",
        ttl_seconds: int = 300,
    ) -> str:
        # 真实应用还应放入 tools、对话历史、知识库版本等所有影响输出的参数。
        key = stable_cache_key(
            f"llm:{user_scope}",
            {
                "model": model,
                "system_prompt": system_prompt,
                "prompt": prompt,
                "temperature": temperature,
            },
            version="prompt-v1",
        )

        cached = await self.cache.get(key)
        if cached is not None:
            self.stats.hits += 1
            return cached

        async with self._locks[key]:
            # 获得锁后必须二次检查，前一个协程可能已经写入缓存。
            cached = await self.cache.get(key)
            if cached is not None:
                self.stats.hits += 1
                return cached

            self.stats.misses += 1
            result = await self.llm.complete(
                f"System: {system_prompt}\nUser: {prompt}",
                model=model,
                temperature=temperature,
            )
            await self.cache.set(key, result, ttl_seconds)
            self.stats.writes += 1
            return result

    async def embed_one(
        self,
        text: str,
        *,
        model: str = "fake-embedding-model",
        ttl_seconds: int = 7 * 24 * 3600,
    ) -> list[float]:
        key = stable_cache_key(
            "embedding",
            {"model": model, "text": text},
            version="embedding-v1",
        )
        cached = await self.cache.get(key)
        if cached is not None:
            self.stats.hits += 1
            return [float(value) for value in json.loads(cached)]

        async with self._locks[key]:
            cached = await self.cache.get(key)
            if cached is not None:
                self.stats.hits += 1
                return [float(value) for value in json.loads(cached)]

            self.stats.misses += 1
            vector = (await self.embedding.embed([text]))[0]
            await self.cache.set(key, json.dumps(vector), ttl_seconds)
            self.stats.writes += 1
            return vector


# =============================================================================
# 2. asyncio / aiohttp：受控并发、超时、指数退避和连接池复用
# =============================================================================


async def retry_async(
    operation: Callable[[], Awaitable[T]],
    *,
    attempts: int = 3,
    base_delay: float = 0.05,
    retryable: tuple[type[BaseException], ...] = (TimeoutError, ConnectionError),
) -> T:
    """只重试瞬时错误；参数错误、认证错误等永久错误不应重试。

    等待时间 = min(cap, base × 2^n) + random(0, jitter)
    即指数退避 + 随机抖动，防止大量客户端在同一时刻重试（雷群效应）。
    """

    if attempts < 1:
        raise ValueError("attempts 必须至少为 1")

    for attempt in range(attempts):
        try:
            return await operation()
        except retryable:
            if attempt == attempts - 1:
                raise
            delay = base_delay * (2**attempt) + random.uniform(0, base_delay)
            await asyncio.sleep(delay)
    raise AssertionError("unreachable")


async def map_with_concurrency(
    items: Sequence[T],
    worker: Callable[[T], Awaitable[Any]],
    *,
    max_concurrency: int,
    timeout_seconds: float,
) -> list[Any]:
    """并发映射，同时限制在途请求数，并保留输入顺序。"""

    if max_concurrency < 1:
        raise ValueError("max_concurrency 必须至少为 1")
    semaphore = asyncio.Semaphore(max_concurrency)

    async def run_one(item: T) -> Any:
        async with semaphore:
            async with asyncio.timeout(timeout_seconds):
                return await worker(item)

    # return_exceptions=True 可隔离单个任务故障；业务层再决定重试、降级或失败。
    return await asyncio.gather(*(run_one(item) for item in items), return_exceptions=True)


async def fetch_json_many(
    urls: Sequence[str],
    *,
    max_concurrency: int = 10,
    timeout_seconds: float = 10.0,
) -> list[Any]:
    """真实 aiohttp 模板：共享一个 ClientSession，复用 TCP 连接池。"""

    try:
        import aiohttp
    except ImportError as exc:
        raise RuntimeError("请先执行：pip install 'aiohttp>=3.9'") from exc

    semaphore = asyncio.Semaphore(max_concurrency)
    timeout = aiohttp.ClientTimeout(total=timeout_seconds)
    connector = aiohttp.TCPConnector(limit=max_concurrency)

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        async def fetch(url: str) -> Any:
            async with semaphore:
                async with session.get(url) as response:
                    response.raise_for_status()
                    return await response.json()

        return await asyncio.gather(*(fetch(url) for url in urls), return_exceptions=True)


# =============================================================================
# 3. 批处理：减少网络往返，并在吞吐量与延迟之间取舍
# =============================================================================


def batched(items: Sequence[T], batch_size: int) -> list[list[T]]:
    """将序列按固定大小分组。"""

    if batch_size < 1:
        raise ValueError("batch_size 必须至少为 1")
    return [list(items[index : index + batch_size]) for index in range(0, len(items), batch_size)]


def bucket_by_length(texts: Sequence[str], bucket_width: int = 20) -> list[str]:
    """按近似长度排序，使相近文本进入同一批，减少模型 Padding 浪费。

    生产中应使用模型 tokenizer 的 token 数，而不是字符数。
    """

    if bucket_width < 1:
        raise ValueError("bucket_width 必须至少为 1")
    return sorted(texts, key=lambda text: (len(text) // bucket_width, len(text)))


async def embed_in_batches(
    client: EmbeddingClient,
    texts: Sequence[str],
    *,
    batch_size: int = 32,
    max_concurrency: int = 4,
) -> list[list[float]]:
    """先组批，再并发执行批次；结果顺序与排序后的输入一致。"""

    groups = batched(texts, batch_size)
    semaphore = asyncio.Semaphore(max_concurrency)

    async def embed_batch(group: list[str]) -> list[list[float]]:
        async with semaphore:
            return await retry_async(lambda: client.embed(group))

    nested = await asyncio.gather(*(embed_batch(group) for group in groups))
    return [vector for group_vectors in nested for vector in group_vectors]


async def llm_batch(
    client: LLMClient,
    prompts: Sequence[str],
    *,
    model: str = "fake-chat-model",
    max_concurrency: int = 5,
) -> list[str | BaseException]:
    """客户端并发批处理。

    注意：这不一定是真正的 GPU Batch。vLLM 会在服务端用 continuous batching
    动态合并不同用户请求，才属于模型服务层批处理。
    """

    async def worker(prompt: str) -> str:
        return await retry_async(
            lambda: client.complete(prompt, model=model, temperature=0.0)
        )

    results = await map_with_concurrency(
        prompts,
        worker,
        max_concurrency=max_concurrency,
        timeout_seconds=5.0,
    )
    return results


# =============================================================================
# 4. 推理加速：vLLM 与 TensorRT-LLM 的真实接入模板
# =============================================================================


class OpenAICompatibleLLM:
    """调用 vLLM / TensorRT-LLM OpenAI 兼容服务。

    vLLM 启动示例（命令需在有 NVIDIA GPU 的机器执行）：
        vllm serve Qwen/Qwen2.5-7B-Instruct \\
          --host 0.0.0.0 --port 8000 \\
          --max-model-len 8192 --gpu-memory-utilization 0.90

    多 GPU 可加入：--tensor-parallel-size 2
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "unused",
    ) -> None:
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise RuntimeError("请先执行：pip install 'openai>=1'") from exc
        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key)

    async def complete(
        self,
        prompt: str,
        *,
        model: str,
        temperature: float = 0.0,
    ) -> str:
        response = await self._client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        return response.choices[0].message.content or ""


@dataclass(frozen=True)
class InferenceDeploymentPlan:
    """推理部署决策模板；这里只生成计划，不会安装 CUDA 或构建 Engine。"""

    framework: str
    model: str
    precision: str
    tensor_parallel_size: int
    max_batch_size: int
    max_input_length: int
    max_output_length: int
    notes: tuple[str, ...] = field(default_factory=tuple)

    def validate(self) -> None:
        if self.framework not in {"vllm", "tensorrt-llm"}:
            raise ValueError("framework 必须是 vllm 或 tensorrt-llm")
        if self.precision not in {"float16", "bfloat16", "float8", "int8", "int4"}:
            raise ValueError("不支持的精度")
        if min(
            self.tensor_parallel_size,
            self.max_batch_size,
            self.max_input_length,
            self.max_output_length,
        ) < 1:
            raise ValueError("数值配置必须为正整数")

    def explain(self) -> str:
        self.validate()
        if self.framework == "vllm":
            core = [
                "vLLM 部署要点：",
                f"  模型：{self.model}",
                f"  精度：{self.precision}",
                f"  精度说明：权重和 KV Cache 使用 {self.precision}，可降低显存占用。",
                f"  单请求最大输入：{self.max_input_length} tokens",
                f"  单请求最大输出：{self.max_output_length} tokens",
                f"  服务端动态批处理上限：{self.max_batch_size}",
                "  关键技术：",
                "    PagedAttention — 将 KV Cache 分页管理，减少显存碎片。",
                "    Continuous Batching — 请求完成即移出，新请求即时加入。",
                f"  Tensor Parallel：{self.tensor_parallel_size} GPU",
            ]
        else:
            core = [
                "TensorRT-LLM 部署要点：",
                f"  模型：{self.model}",
                f"  精度：{self.precision}",
                "  工作流：HF 模型 → 转换权重 → 构建 Engine → 推理/部署服务",
                "  关键优化：",
                "    算子融合 — 合并多个 CUDA Kernel 为一个，减少 GPU 启动开销。",
                "    量化 — FP16/INT8/INT4 降低显存和带宽压力。",
                "    In-flight Batching — 类似 Continuous Batching，动态管理请求。",
                "    专用 KV Cache — 针对 NVIDIA 架构优化的 KV Cache 管理。",
                f"  单请求最大输入：{self.max_input_length} tokens",
                f"  单请求最大输出：{self.max_output_length} tokens",
                f"  Tensor Parallel：{self.tensor_parallel_size} GPU",
            ]

        lines = list(core)
        if self.notes:
            lines.append("  补充说明：")
            lines.extend(f"    - {note}" for note in self.notes)

        # 加上启动命令提示
        if self.framework == "vllm":
            lines.append("")
            lines.append("  启动命令参考：")
            tp = f" --tensor-parallel-size {self.tensor_parallel_size}" if self.tensor_parallel_size > 1 else ""
            lines.append(
                f"    vllm serve {self.model}"
                f" --host 0.0.0.0 --port 8000"
                f" --max-model-len {self.max_input_length}"
                f" --dtype {self.precision}{tp}"
            )
        else:
            lines.append("")
            lines.append("  构建命令参考（需要 NVIDIA GPU + TensorRT-LLM 环境）：")
            tp = f" --tp_size {self.tensor_parallel_size}" if self.tensor_parallel_size > 1 else ""
            lines.append(
                f"    python convert_checkpoint.py"
                f" --model_dir {self.model}"
                f" --output_dir ./trt_ckpt"
                f" --dtype {self.precision}{tp}"
            )
            lines.append(
                f"    trtllm-build"
                f" --checkpoint_dir ./trt_ckpt"
                f" --output_dir ./trt_engine"
                f" --max_batch_size {self.max_batch_size}"
                f" --max_input_len {self.max_input_length}"
                f" --max_seq_len {self.max_input_length + self.max_output_length}{tp}"
            )

        return "\n".join(lines)


def estimate_vram_gb(
    param_billion: float,
    *,
    precision_bytes: float = 2.0,
    kv_cache_overhead_ratio: float = 0.3,
    activation_overhead_ratio: float = 0.1,
) -> float:
    """粗略估算单 GPU 显存需求。

    公式：
        模型权重 ≈ 参数量 × 每参数字节数
        KV Cache ≈ 权重 × kv_cache_overhead_ratio
        激活值   ≈ 权重 × activation_overhead_ratio
        合计     ≈ 权重 × (1 + kv_cache_overhead_ratio + activation_overhead_ratio)

    精度参考：
        float32 → 4 bytes, float16/bfloat16 → 2 bytes
        int8 → 1 byte, int4 → 0.5 bytes

    注意：这只是非常粗略的估算，实际显存需求还取决于 batch size、
    序列长度、并行策略和框架实现。
    """

    weight_gb = param_billion * precision_bytes
    total_gb = weight_gb * (1 + kv_cache_overhead_ratio + activation_overhead_ratio)
    return round(total_gb, 2)


# =============================================================================
# 5. 演示入口：按章节运行，带性能计时与对比
# =============================================================================


async def demo_cache() -> None:
    """第 1 章：缓存策略演示。"""
    print("=" * 60)
    print("第 1 章：缓存策略 — Redis/内存缓存 LLM 响应与 Embedding")
    print("=" * 60)

    cache = MemoryAsyncCache()
    llm = FakeLLMClient(latency=0.1)
    embedding = FakeEmbeddingClient(latency=0.05)
    service = CachedAIService(cache, llm, embedding)

    questions = [
        "什么是 RAG？",
        "LLM 如何微调？",
        "什么是向量数据库？",
    ]

    # ---- LLM 缓存 ----
    print("\n【LLM 响应缓存】")
    print("-" * 40)

    # 第一次：全部 miss
    print("\n第一轮调用（全部未命中）：")
    for question in questions:
        answer = await service.complete(question)
        print(f"  Q: {question}")
        print(f"  A: {answer}")

    print(f"  → 统计：命中 {service.stats.hits}，未命中 {service.stats.misses}，"
          f"命中率 {service.stats.hit_rate:.0%}")

    # 第二次：全部 hit
    print("\n第二轮调用（相同问题，全部命中缓存）：")
    for question in questions:
        answer = await service.complete(question)
        print(f"  Q: {question}")
        print(f"  A: {answer}")

    print(f"  → 统计：命中 {service.stats.hits}，未命中 {service.stats.misses}，"
          f"命中率 {service.stats.hit_rate:.0%}")

    # 新问题：miss
    print("\n新问题（未命中）：")
    answer = await service.complete("什么是 Agent？")
    print(f"  Q: 什么是 Agent？")
    print(f"  A: {answer}")
    print(f"  → 统计：命中 {service.stats.hits}，未命中 {service.stats.misses}，"
          f"命中率 {service.stats.hit_rate:.0%}")

    # ---- Embedding 缓存 ----
    print("\n【Embedding 缓存】")
    print("-" * 40)

    docs = ["文档一：RAG 检索增强生成", "文档二：LangChain 框架"]
    for doc in docs:
        vector = await service.embed_one(doc)
        print(f"  文本：{doc}")
        print(f"  向量：{vector[:4]}... (dim={len(vector)})")

    # 重复查询
    for doc in docs:
        vector = await service.embed_one(doc)
        print(f"  [缓存命中] 文本：{doc} → {vector[:4]}...")

    print(f"  → 总统计：命中 {service.stats.hits}，未命中 {service.stats.misses}，"
          f"命中率 {service.stats.hit_rate:.0%}")

    # ---- 缓存键隔离演示 ----
    print("\n【缓存键隔离】")
    print("-" * 40)
    print("  同一问题 + 不同 temperature → 不同缓存键：")
    a0 = await service.complete("什么是 RAG？", temperature=0.0)
    a7 = await service.complete("什么是 RAG？", temperature=0.7)
    print(f"    temperature=0.0 → {a0}")
    print(f"    temperature=0.7 → {a7}")
    print("  不同用户的私有 scope → 不同缓存键：")
    pub = await service.complete("我的余额是多少？", user_scope="user:alice")
    pri = await service.complete("我的余额是多少？", user_scope="user:bob")
    print(f"    user:alice → {pub}")
    print(f"    user:bob   → {pri}")

    # ---- 切换到 Redis 的方式 ----
    print("\n【切换到真实 Redis】")
    print("-" * 40)
    print("  只需将 MemoryAsyncCache() 替换为 RedisAsyncCache()：")
    print("    cache = RedisAsyncCache('redis://localhost:6379/0')")
    print("    service = CachedAIService(cache, llm, embedding)")
    print("  其余代码完全不变 — 这就是 Protocol 抽象的好处。")

    print("\n【何时不适合缓存】")
    print("-" * 40)
    print("  ✗ temperature 较高 → 每次输出不同，缓存无意义")
    print("  ✗ 强依赖实时数据 → 缓存会返回过时信息")
    print("  ✗ 用户私有信息未隔离 → 不同用户可能看到彼此的缓存")
    print("  ✗ 工具调用有副作用 → 缓存会跳过实际执行")
    print("  ✓ 适合：FAQ、文档 Embedding、确定性 Prompt、低 temperature")


async def demo_async() -> None:
    """第 2 章：asyncio 异步并发演示。"""
    print("\n" + "=" * 60)
    print("第 2 章：异步处理 — asyncio 并发、超时、重试")
    print("=" * 60)

    llm = FakeLLMClient(latency=0.1)
    prompts = [f"问题 {i}" for i in range(1, 11)]

    # ---- 串行 vs 并发 ----
    print("\n【串行 vs 并发对比】")
    print("-" * 40)

    # 串行
    llm.request_count = 0
    start = time.perf_counter()
    for prompt in prompts:
        await llm.complete(prompt, model="test")
    serial_time = time.perf_counter() - start
    print(f"  串行 10 个请求：{serial_time:.2f}s，调用 {llm.request_count} 次")

    # 并发（Semaphore 限制 5）
    llm.request_count = 0
    start = time.perf_counter()
    results = await map_with_concurrency(
        prompts,
        lambda p: llm.complete(p, model="test"),
        max_concurrency=5,
        timeout_seconds=5.0,
    )
    concurrent_time = time.perf_counter() - start
    success = sum(1 for r in results if not isinstance(r, BaseException))
    print(f"  并发 10 个请求（max_concurrency=5）：{concurrent_time:.2f}s，"
          f"成功 {success}/{len(prompts)}")
    print(f"  → 加速比：{serial_time / concurrent_time:.1f}x")

    # ---- 超时 ----
    print("\n【超时控制】")
    print("-" * 40)
    slow_llm = FakeLLMClient(latency=2.0)
    try:
        await asyncio.wait_for(
            slow_llm.complete("慢请求", model="test"),
            timeout=0.5,
        )
    except asyncio.TimeoutError:
        print("  ✓ 0.5s 超时生效：慢请求被正确取消")

    # ---- 重试 ----
    print("\n【指数退避重试】")
    print("-" * 40)
    flaky = FakeLLMClient(latency=0.02, failure_rate=0.7)
    try:
        result = await retry_async(
            lambda: flaky.complete("不稳定请求", model="test"),
            attempts=5,
            base_delay=0.01,
        )
        print(f"  ✓ 重试成功：{result}")
    except ConnectionError:
        print("  ✗ 重试耗尽，最终失败")

    # ---- 异常隔离 ----
    print("\n【并发异常隔离】")
    print("-" * 40)
    flaky2 = FakeLLMClient(latency=0.02, failure_rate=0.4)
    results = await map_with_concurrency(
        ["正常", "可能失败", "正常", "可能失败", "正常"],
        lambda p: flaky2.complete(p, model="test"),
        max_concurrency=3,
        timeout_seconds=5.0,
    )
    for i, result in enumerate(results):
        status = "成功" if not isinstance(result, BaseException) else f"失败({type(result).__name__})"
        print(f"  请求 {i + 1}：{status}")

    # ---- aiohttp 模板 ----
    print("\n【aiohttp 真实调用模板】")
    print("-" * 40)
    print("  当需要调用真实 HTTP API 时，使用 aiohttp 代替 requests：")
    print()
    print("  results = await fetch_json_many(")
    print("      ['https://api.example.com/1', 'https://api.example.com/2'],")
    print("      max_concurrency=10,")
    print("      timeout_seconds=10.0,")
    print("  )")
    print()
    print("  关键点：")
    print("    1. 复用 ClientSession — 底层 TCP 连接池自动 keep-alive")
    print("    2. Semaphore 限制并发 — 防止打爆目标 API 限流")
    print("    3. return_exceptions=True — 单个失败不影响其他请求")
    print("    4. 不要在 async 函数中使用 requests.get() 或 time.sleep()")
    print("       应该用 aiohttp 和 asyncio.sleep()")


async def demo_batch() -> None:
    """第 3 章：批处理优化演示。"""
    print("\n" + "=" * 60)
    print("第 3 章：批处理优化 — Embedding 与 LLM 批处理")
    print("=" * 60)

    embedding = FakeEmbeddingClient(latency=0.06)

    # 模拟 100 段文档
    docs = [f"这是第 {i} 段文档，内容关于 RAG、向量检索和 LLM。" for i in range(100)]

    # ---- 逐条 vs 批处理 vs 批处理+并发 ----
    print("\n【Embedding：逐条 vs 批处理 vs 批处理+并发】")
    print("-" * 40)

    # 逐条
    embedding.request_count = 0
    start = time.perf_counter()
    for doc in docs:
        await embedding.embed([doc])
    one_by_one_time = time.perf_counter() - start
    one_by_one_calls = embedding.request_count

    # 批处理（batch_size=32, 串行执行批次）
    embedding.request_count = 0
    start = time.perf_counter()
    await embed_in_batches(embedding, docs, batch_size=32, max_concurrency=1)
    batch_only_time = time.perf_counter() - start
    batch_only_calls = embedding.request_count

    # 批处理 + 并发（batch_size=32, max_concurrency=4）
    embedding.request_count = 0
    start = time.perf_counter()
    await embed_in_batches(embedding, docs, batch_size=32, max_concurrency=4)
    batch_concurrent_time = time.perf_counter() - start
    batch_concurrent_calls = embedding.request_count

    print(f"  逐条调用：         {one_by_one_time:.2f}s，API 调用 {one_by_one_calls} 次")
    print(f"  批处理（串行批次）：{batch_only_time:.2f}s，API 调用 {batch_only_calls} 次")
    print(f"  批处理+并发：       {batch_concurrent_time:.2f}s，API 调用 {batch_concurrent_calls} 次")
    print(f"  → 批处理将 {one_by_one_calls} 次调用降到 {batch_only_calls} 次")
    print(f"  → 批处理+并发 比逐条快 {one_by_one_time / batch_concurrent_time:.1f}x")

    # ---- 按长度分桶 ----
    print("\n【按长度分桶（Bucketing）】")
    print("-" * 40)
    mixed = [
        "短文本" * 1,
        "中等长度文本，用于测试分桶效果。" * 3,
        "短" * 2,
        "这是一段比较长的文档内容，包含了多个句子和详细的描述。" * 5,
        "中" * 10,
        "另一段长文档，模拟真实场景中不同长度的文本。" * 4,
    ]
    bucketed = bucket_by_length(mixed, bucket_width=20)
    print(f"  原始顺序：{[len(t) for t in mixed]}")
    print(f"  分桶排序：{[len(t) for t in bucketed]}")
    print("  效果：相近长度的文本进入同一批，减少 Padding 浪费")

    # ---- LLM 批处理 ----
    print("\n【LLM 并发批处理】")
    print("-" * 40)
    llm = FakeLLMClient(latency=0.05)
    prompts = [f"总结文档 {i}" for i in range(20)]

    llm.request_count = 0
    start = time.perf_counter()
    results = await llm_batch(llm, prompts, max_concurrency=5)
    batch_time = time.perf_counter() - start

    successes = [r for r in results if not isinstance(r, BaseException)]
    failures = [r for r in results if isinstance(r, BaseException)]
    print(f"  20 个 Prompt，max_concurrency=5")
    print(f"  耗时：{batch_time:.2f}s，调用 {llm.request_count} 次")
    print(f"  成功：{len(successes)}，失败：{len(failures)}")
    print("  注意：这是客户端并发批处理，不是 GPU 上的模型级批处理。")
    print("  真正的模型级批处理由 vLLM 的 Continuous Batching 在服务端完成。")

    # ---- Batch Size 取舍 ----
    print("\n【Batch Size 如何选择】")
    print("-" * 40)
    print("  Batch Size 过小：")
    print("    ✗ GPU 利用率低，吞吐量低")
    print("    ✗ 网络调用次数多")
    print("  Batch Size 过大：")
    print("    ✗ GPU 显存可能不足（OOM）")
    print("    ✗ 单批处理时间增加，首个请求等待变长")
    print("    ✗ 可能超过 API Token 限制")
    print("  建议：")
    print("    Embedding batch_size 从 32/64/128 开始测试")
    print("    按文本长度分组（Bucketing）减少 Padding 浪费")
    print("    最终值必须通过压测确定，不能靠猜测")


async def demo_inference() -> None:
    """第 4 章：推理加速演示。"""
    print("\n" + "=" * 60)
    print("第 4 章：推理加速 — vLLM 与 TensorRT-LLM")
    print("=" * 60)

    # ---- vLLM 部署计划 ----
    print("\n【vLLM 部署计划】")
    print("-" * 40)
    vllm_plan = InferenceDeploymentPlan(
        framework="vllm",
        model="Qwen/Qwen2.5-7B-Instruct",
        precision="bfloat16",
        tensor_parallel_size=1,
        max_batch_size=32,
        max_input_length=8192,
        max_output_length=2048,
        notes=(
            "PagedAttention 将 KV Cache 分页管理，类似虚拟内存",
            "Continuous Batching 动态管理请求，已完成的立即移出",
            "支持 OpenAI 兼容 API，业务层无需改造",
        ),
    )
    print(vllm_plan.explain())

    # ---- TensorRT-LLM 部署计划 ----
    print("\n【TensorRT-LLM 部署计划】")
    print("-" * 40)
    trt_plan = InferenceDeploymentPlan(
        framework="tensorrt-llm",
        model="Qwen/Qwen2.5-7B-Instruct",
        precision="float16",
        tensor_parallel_size=1,
        max_batch_size=32,
        max_input_length=8192,
        max_output_length=2048,
        notes=(
            "需要先转换模型权重，再构建 TensorRT Engine",
            "构建 Engine 耗时较长，但只需执行一次",
            "针对 NVIDIA GPU 架构深度优化计算图",
        ),
    )
    print(trt_plan.explain())

    # ---- 显存估算 ----
    print("\n【显存粗略估算】")
    print("-" * 40)
    for params, precision_name, precision_bytes in [
        (7, "float16", 2.0),
        (7, "int8", 1.0),
        (7, "int4", 0.5),
        (14, "bfloat16", 2.0),
        (14, "int8", 1.0),
        (72, "bfloat16", 2.0),
        (72, "int8", 1.0),
    ]:
        vram = estimate_vram_gb(params, precision_bytes=precision_bytes)
        print(f"  {params}B 模型 + {precision_name:>10s} → ≈ {vram:6.1f} GB")

    print("\n  注意：这只是非常粗略的估算。实际显存还取决于：")
    print("    - KV Cache 大小（与 batch size × seq_len 成正比）")
    print("    - 激活值大小（与 batch size × seq_len × hidden_dim 成正比）")
    print("    - 框架开销和临时缓冲区")
    print("    - 量化方式（GPTQ、AWQ 等有额外校准开销）")

    # ---- vLLM vs TensorRT-LLM 对比 ----
    print("\n【vLLM vs TensorRT-LLM 对比】")
    print("-" * 40)
    comparison = [
        ("目标", "易用、高吞吐 LLM 服务", "NVIDIA GPU 极致推理性能"),
        ("部署难度", "较低：直接加载 HF 模型", "较高：需转换 + 构建 Engine"),
        ("动态批处理", "Continuous Batching", "In-flight Batching"),
        ("KV Cache", "PagedAttention（分页）", "NVIDIA 专用优化"),
        ("硬件范围", "较灵活", "主要针对 NVIDIA GPU"),
        ("调优成本", "低：参数少", "高：需精确配置"),
        ("适合阶段", "开发 & 通用部署", "性能要求极高的生产部署"),
    ]
    print(f"  {'对比项':<12s} | {'vLLM':<30s} | {'TensorRT-LLM':<30s}")
    print(f"  {'-' * 12} | {'-' * 30} | {'-' * 30}")
    for item, vllm_val, trt_val in comparison:
        print(f"  {item:<12s} | {vllm_val:<30s} | {trt_val:<30s}")

    # ---- OpenAI 兼容调用模板 ----
    print("\n【OpenAI 兼容调用模板】")
    print("-" * 40)
    print("  vLLM 和 TensorRT-LLM 都可以提供 OpenAI 兼容 API。")
    print("  使用 OpenAICompatibleLLM 即可调用：")
    print()
    print("  # 1. 启动 vLLM 服务（需 NVIDIA GPU）")
    print("  #    vllm serve Qwen/Qwen2.5-7B-Instruct \\")
    print("  #      --host 0.0.0.0 --port 8000 --max-model-len 8192")
    print()
    print("  # 2. 在代码中调用")
    print("  llm = OpenAICompatibleLLM(")
    print("      base_url='http://localhost:8000/v1',")
    print("      api_key='unused',")
    print("  )")
    print("  answer = await llm.complete('你好', model='Qwen/Qwen2.5-7B-Instruct')")

    # ---- 量化说明 ----
    print("\n【量化说明】")
    print("-" * 40)
    print("  量化 = 降低模型参数的数值精度，以节省显存和带宽：")
    print()
    print("  精度          每参数字节数    7B 模型权重约")
    print("  ───────────   ────────────   ──────────────")
    for name, bw in [("float32", 4), ("float16/bf16", 2), ("int8", 1), ("int4", 0.5)]:
        weight_gb = 7 * bw
        print(f"  {name:<14s} {bw:>10.1f} B      {weight_gb:>6.1f} GB")
    print()
    print("  量化收益：减少显存占用、提升带宽利用率、可能加速推理")
    print("  量化代价：可能有精度损失、部分方案需要校准数据")
    print("  选择建议：先用 float16/bfloat16 验证效果，再按需尝试 int8/int4")


async def demo_all() -> None:
    """运行全部章节演示。"""
    await demo_cache()
    await demo_async()
    await demo_batch()
    await demo_inference()

    print("\n" + "=" * 60)
    print("学习总结")
    print("=" * 60)
    print("""
  四种优化方式的组合：

    用户请求
       ↓
    检查 Redis 响应缓存 ── 命中 → 直接返回
       ↓ 未命中
    异步并发执行多个任务
    ├─ 查询用户信息
    ├─ 查询会话信息
    └─ 获取 Query Embedding（检查缓存）
           ↓
    异步查询向量数据库
           ↓
    组装 Prompt
           ↓
    调用 vLLM / TensorRT-LLM（服务端 Continuous Batching）
           ↓
    写入 Redis 缓存 → 返回

  优化的正确顺序：
    1. 建立性能基线（延迟、吞吐量、缓存命中率、GPU 利用率）
    2. 增加缓存（优先 Embedding 和确定性 LLM 输出）
    3. 改造异步 I/O（并发 + 超时 + 重试）
    4. 增加批处理（Embedding 批处理 + 按长度分桶）
    5. 优化模型部署（vLLM → TensorRT-LLM → 量化）
    6. 压测 + 持续调参

  核心原则：先测量，再定位瓶颈，最后针对瓶颈优化。
""")


# =============================================================================
# 命令行入口
# =============================================================================


CHAPTERS: dict[str, Callable[[], Awaitable[None]]] = {
    "cache": demo_cache,
    "async": demo_async,
    "batch": demo_batch,
    "inference": demo_inference,
}


def main() -> None:
    chapter = sys.argv[1] if len(sys.argv) > 1 else "all"

    if chapter == "all":
        asyncio.run(demo_all())
    elif chapter in CHAPTERS:
        asyncio.run(CHAPTERS[chapter]())
    else:
        print(f"未知章节：{chapter}")
        print(f"可选：all, {', '.join(CHAPTERS)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
