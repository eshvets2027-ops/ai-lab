"""Колекція документів: читання, метадані, поділ на фрагменти.

Цей модуль — той самий, що в ПР5, і тут він лишений заготовкою навмисно.
Замініть файл своєю реалізацією з `pr5/app/` цілком: у ПР6 вона не
змінюється, а лише використовується. Якщо в ПР5 ви перейменували
функції або поля — узгодьте з ними виклики в нових модулях.

Це єдине місце, яке знає, як влаштовані файли в `docs/`: де в них
метадані, як розмічено текст, за якими межами його ділити. Решта
застосунку працює з готовими фрагментами (`Chunk`) і не читає файлів.

Розбір блоку метаданих реалізовано: це формат файлів, а не предмет
роботи. Поділ на фрагменти — заготовка: розмір, межі, перекриття і те,
що саме потрапляє в кожен фрагмент, — рішення з розділу 2 практичної
роботи.
"""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
DOCS_DIR = Path(__file__).parent.parent / "docs"
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))


@dataclass
class Chunk:
    text: str
    source: str
    metadata: dict = field(default_factory=dict)


def parse_front_matter(raw: str) -> tuple[dict, str]:
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw
    metadata = {}
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            return metadata, "\n".join(lines[i + 1:]).lstrip("\n")
        if ":" in line:
            key, _, value = line.partition(":")
            metadata[key.strip()] = value.strip()
    return {}, raw


def load_documents(docs_dir: Path = DOCS_DIR) -> list[tuple[str, dict, str]]:
    if not docs_dir.exists():
        raise FileNotFoundError(f"Папку документів не знайдено: {docs_dir}")
    documents = []
    for path in sorted(docs_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        metadata, body = parse_front_matter(path.read_text(encoding="utf-8"))
        documents.append((path.name, metadata, body))
    return documents


def _split_long_text(text: str, size: int, overlap: int) -> list[str]:
    result = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start + size // 2:
                end = boundary
        part = text[start:end].strip()
        if part:
            result.append(part)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return result


def split(text: str, source: str, metadata: dict) -> list[Chunk]:
    size = max(100, CHUNK_SIZE)
    overlap = max(0, min(CHUNK_OVERLAP, size // 2))
    title = metadata.get("title", Path(source).stem)
    lines = text.splitlines()
    sections = []
    heading = ""
    current = []

    for line in lines:
        if line.strip().startswith("#"):
            if current:
                sections.append((heading, "\n".join(current).strip()))
                current = []
            heading = line.strip().lstrip("#").strip()
        else:
            current.append(line)
    if current:
        sections.append((heading, "\n".join(current).strip()))

    chunks = []
    chunk_number = 0
    for section, body in sections:
        if not body:
            continue
        prefix = f"Документ: {title}\n"
        if section:
            prefix += f"Розділ: {section}\n"
        available = max(80, size - len(prefix))
        pieces = []
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        current_text = ""
        for paragraph in paragraphs:
            if len(paragraph) > available:
                if current_text:
                    pieces.append(current_text)
                    current_text = ""
                pieces.extend(_split_long_text(paragraph, available, overlap))
            elif not current_text:
                current_text = paragraph
            elif len(current_text) + 2 + len(paragraph) <= available:
                current_text += "\n\n" + paragraph
            else:
                pieces.append(current_text)
                current_text = paragraph
        if current_text:
            pieces.append(current_text)

        previous_tail = ""
        for piece in pieces:
            combined = prefix + piece
            if previous_tail:
                combined = prefix + previous_tail + "\n" + piece
                if len(combined) > size:
                    combined = prefix + piece
            chunk_number += 1
            chunk_metadata = dict(metadata)
            chunk_metadata["section"] = section
            chunk_metadata["chunk"] = chunk_number
            chunks.append(Chunk(combined[:size], source, chunk_metadata))
            previous_tail = piece[-overlap:] if overlap else ""
    return chunks


def load_chunks(docs_dir: Path = DOCS_DIR) -> list[Chunk]:
    chunks = []
    for source, metadata, body in load_documents(docs_dir):
        chunks.extend(split(body, source, metadata))
    return chunks
