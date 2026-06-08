from __future__ import annotations

import sqlite3
from collections.abc import Callable
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain.messages import ToolMessage
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

from .config import Settings
from .store import get_vector_store, index_documents

SYSTEM_PROMPT = """You are a retrieval-augmented AI assistant.
Always use the search_knowledge_base tool before answering factual questions about the indexed documents.
Only answer with information grounded in retrieved context.
If the retrieved context is insufficient, clearly say you do not know yet.
When you use retrieved evidence, cite sources inline using [source: <file_name>].
Keep answers concise but complete.
"""


class _JsonPlusSerializerCompat(JsonPlusSerializer):
    """Bridge langgraph-checkpoint 4.x serializer API for sqlite saver metadata."""

    def dumps(self, obj: Any) -> bytes:
        return self.dumps_typed(obj)[1]

    def loads(self, data: bytes) -> Any:
        return self.loads_typed(("msgpack", data))


def _format_docs(docs: list[Document]) -> str:
    sections: list[str] = []
    for index, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        start_index = doc.metadata.get("start_index", 0)
        page = doc.metadata.get("page")
        location = f"start={start_index}"
        if page is not None:
            location = f"page={page}, {location}"
        sections.append(
            f"[{index}] source={source}; {location}\n{doc.page_content.strip()}"
        )
    return "\n\n---\n\n".join(sections)


def _get_chat_model(settings: Settings) -> ChatOpenAI:
    if settings.model_provider != "openai":
        raise ValueError(
            "This project currently supports only OpenAI-compatible chat models. "
            "Set RAG_AGENT_MODEL_PROVIDER=openai and point OPENAI_API_BASE/OPENAI_BASE_URL to your provider endpoint."
        )

    kwargs: dict[str, object] = {"model": settings.resolved_model_name}
    if settings.openai_api_key:
        kwargs["api_key"] = settings.openai_api_key
    if settings.resolved_chat_base_url:
        kwargs["base_url"] = settings.resolved_chat_base_url
    return ChatOpenAI(**kwargs)


@wrap_tool_call
def handle_tool_errors(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage],
) -> ToolMessage:
    try:
        return handler(request)
    except Exception as exc:
        return ToolMessage(
            content=f"Tool error: Please check your input and try again. ({exc})",
            tool_call_id=request.tool_call["id"],
        )


class RAGAgentRuntime:
    def __init__(self, settings: Settings):
        self.settings = settings
        settings.checkpoints_path.parent.mkdir(parents=True, exist_ok=True)
        self._sqlite_connection = sqlite3.connect(settings.checkpoints_path, check_same_thread=False)
        self._checkpointer = SqliteSaver(self._sqlite_connection)
        self._checkpointer.jsonplus_serde = _JsonPlusSerializerCompat()
        self._retriever = get_vector_store(settings).as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": settings.retrieval_k,
                "fetch_k": settings.retrieval_fetch_k,
            },
        )
        self._search_tool = self._build_search_tool()
        self._agent = create_agent(
            model=_get_chat_model(settings),
            tools=[self._search_tool],
            system_prompt=SYSTEM_PROMPT,
            middleware=[handle_tool_errors],
            checkpointer=self._checkpointer,
        )

    def _build_search_tool(self):
        retriever = self._retriever
        settings = self.settings

        @tool
        def search_knowledge_base(query: str) -> str:
            """Search the local knowledge base for evidence relevant to a user question."""
            if not settings.manifest_path.exists():
                return (
                    "The knowledge base has not been indexed yet. "
                    "Run the index command before asking document-grounded questions."
                )

            docs = retriever.invoke(query)
            if not docs:
                return "No relevant context was found in the knowledge base."
            return _format_docs(docs)

        return search_knowledge_base

    def invoke(self, question: str, thread_id: str = "default") -> dict[str, Any]:
        return self._agent.invoke(
            {"messages": [{"role": "user", "content": question}]},
            config={"configurable": {"thread_id": thread_id}},
        )

    def ask(self, question: str, thread_id: str = "default") -> str:
        result = self.invoke(question=question, thread_id=thread_id)
        final_message = result["messages"][-1]
        content = final_message.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(item.get("text", ""))
                else:
                    parts.append(str(item))
            return "\n".join(part for part in parts if part)
        return str(content)

    def ensure_index(self, rebuild: bool = False) -> None:
        index_documents(self.settings, rebuild=rebuild)

    def close(self) -> None:
        self._sqlite_connection.close()

    def __enter__(self) -> "RAGAgentRuntime":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
