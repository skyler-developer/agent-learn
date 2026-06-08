from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Settings

SUPPORTED_TEXT_EXTENSIONS = {".md", ".txt", ".rst", ".log"}
SUPPORTED_EXTENSIONS = SUPPORTED_TEXT_EXTENSIONS | {".pdf"}


def discover_knowledge_files(settings: Settings) -> list[Path]:
    if not settings.knowledge_dir.exists():
        return []

    files = [
        path
        for path in settings.knowledge_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(files)


def build_knowledge_snapshot(files: Iterable[Path], settings: Settings) -> dict[str, str]:
    snapshot: dict[str, str] = {}
    for path in files:
        relative_path = path.relative_to(settings.knowledge_dir).as_posix()
        snapshot[relative_path] = hashlib.sha1(path.read_bytes()).hexdigest()
    return snapshot


def load_documents(settings: Settings) -> list[Document]:
    documents: list[Document] = []
    for path in discover_knowledge_files(settings):
        relative_path = path.relative_to(settings.knowledge_dir).as_posix()
        if path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(path))
        else:
            loader = TextLoader(str(path), autodetect_encoding=True)

        loaded = loader.load()
        for doc in loaded:
            doc.metadata.update(
                {
                    "source": relative_path,
                    "file_name": path.name,
                    "extension": path.suffix.lower(),
                }
            )
        documents.extend(loaded)
    return documents


def split_documents(settings: Settings, documents: list[Document]) -> list[Document]:
    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
    )
    splits = splitter.split_documents(documents)
    for index, doc in enumerate(splits):
        source = doc.metadata.get("source", "unknown")
        start_index = doc.metadata.get("start_index", 0)
        doc.metadata["chunk_id"] = f"{source}::chunk::{index}::{start_index}"
    return splits
