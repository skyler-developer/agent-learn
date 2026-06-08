from __future__ import annotations

import json
import shutil
from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from .config import Settings
from .ingestion import build_knowledge_snapshot, discover_knowledge_files, load_documents, split_documents


@dataclass(slots=True)
class IndexReport:
    files_indexed: int
    chunks_indexed: int
    skipped: bool
    reason: str


def _ensure_storage_dirs(settings: Settings) -> None:
    settings.rag_dir.mkdir(parents=True, exist_ok=True)
    settings.knowledge_dir.mkdir(parents=True, exist_ok=True)
    settings.checkpoints_path.parent.mkdir(parents=True, exist_ok=True)


def _get_embeddings(settings: Settings) -> OpenAIEmbeddings:
    kwargs: dict[str, object] = {"model": settings.resolved_embedding_model}
    if settings.resolved_embedding_api_key:
        kwargs["api_key"] = settings.resolved_embedding_api_key
    if settings.resolved_embedding_base_url:
        kwargs["base_url"] = settings.resolved_embedding_base_url
    if settings.openai_compat_mode:
        kwargs["check_embedding_ctx_length"] = False
    return OpenAIEmbeddings(**kwargs)


def get_vector_store(settings: Settings) -> Chroma:
    _ensure_storage_dirs(settings)
    return Chroma(
        collection_name=settings.collection_name,
        persist_directory=str(settings.vector_db_dir),
        embedding_function=_get_embeddings(settings),
    )


def clear_index(settings: Settings) -> None:
    if settings.vector_db_dir.exists():
        shutil.rmtree(settings.vector_db_dir)
    if settings.manifest_path.exists():
        settings.manifest_path.unlink()


def index_documents(settings: Settings, rebuild: bool = False) -> IndexReport:
    _ensure_storage_dirs(settings)

    files = discover_knowledge_files(settings)
    snapshot = build_knowledge_snapshot(files, settings)

    if not files:
        clear_index(settings)
        return IndexReport(
            files_indexed=0,
            chunks_indexed=0,
            skipped=False,
            reason="知识库目录为空，请先放入 .md/.txt/.pdf 文件。",
        )

    if not rebuild and settings.manifest_path.exists():
        previous_snapshot = json.loads(settings.manifest_path.read_text(encoding="utf-8"))
        if previous_snapshot == snapshot and settings.vector_db_dir.exists():
            return IndexReport(
                files_indexed=len(files),
                chunks_indexed=0,
                skipped=True,
                reason="知识库没有变化，跳过重复索引。",
            )

    clear_index(settings)
    documents = load_documents(settings)
    splits = split_documents(settings, documents)
    if not splits:
        return IndexReport(
            files_indexed=len(files),
            chunks_indexed=0,
            skipped=False,
            reason="知识文件存在，但没有提取到可索引内容。",
        )

    vector_store = get_vector_store(settings)
    ids = [doc.metadata["chunk_id"] for doc in splits]
    vector_store.add_documents(splits, ids=ids)

    settings.manifest_path.write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    return IndexReport(
        files_indexed=len(files),
        chunks_indexed=len(splits),
        skipped=False,
        reason="知识库索引完成。",
    )
