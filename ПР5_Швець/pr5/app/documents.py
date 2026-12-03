"""Колекція документів: читання, метадані, поділ на фрагменти.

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
            body = "\n".join(lines[i + 1:]).lstrip("\n")
            return metadata, body

        if ":" in line:
            key, _, value = line.partition(":")
            metadata[key.strip()] = value.strip()

    return {}, raw


def load_documents(docs_dir: Path = DOCS_DIR) -> list:
    documents = []

    for path in sorted(docs_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue

        metadata, body = parse_front_matter(
            path.read_text(encoding="utf-8")
        )

        documents.append((path.name, metadata, body))

    return documents


def split(text: str, source: str, metadata: dict) -> list[Chunk]:
    if CHUNK_SIZE <= 0:
        raise ValueError("CHUNK_SIZE має бути більше нуля")

    if CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError("CHUNK_OVERLAP має бути меншим за CHUNK_SIZE")

    lines = text.splitlines()

    paragraphs = []
    current_paragraph = []
    current_section = ""

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("#"):
            if current_paragraph:
                paragraphs.append(
                    ("\n".join(current_paragraph), current_section)
                )
                current_paragraph = []

            current_section = stripped.lstrip("#").strip()
            continue

        if not stripped:
            if current_paragraph:
                paragraphs.append(
                    ("\n".join(current_paragraph), current_section)
                )
                current_paragraph = []
        else:
            current_paragraph.append(stripped)

    if current_paragraph:
        paragraphs.append(
            ("\n".join(current_paragraph), current_section)
        )

    title = metadata.get("title", source)

    chunks = []
    current_text = ""
    current_section = ""

    def save_chunk(value, section):
        value = value.strip()

        if not value:
            return

        chunk_metadata = metadata.copy()
        chunk_metadata["section"] = section
        chunk_metadata["chunk_id"] = len(chunks)

        chunks.append(
            Chunk(
                text=value,
                source=source,
                metadata=chunk_metadata
            )
        )

    for paragraph, section in paragraphs:
        prefix = f"Документ: {title}\n"

        if section:
            prefix += f"Розділ: {section}\n"

        available_size = CHUNK_SIZE - len(prefix)

        if available_size <= 0:
            available_size = CHUNK_SIZE

        if len(paragraph) > available_size:
            if current_text:
                save_chunk(current_text, current_section)
                current_text = ""

            start = 0

            while start < len(paragraph):
                end = start + available_size
                part = paragraph[start:end]

                save_chunk(prefix + part, section)

                start += max(1, available_size - CHUNK_OVERLAP)

            current_section = section
            continue

        if current_text and len(current_text) + len(paragraph) + 2 > CHUNK_SIZE:
            previous = current_text
            save_chunk(previous, current_section)

            overlap_text = previous[-CHUNK_OVERLAP:] if CHUNK_OVERLAP else ""
            current_text = overlap_text + "\n\n" + paragraph if overlap_text else paragraph
        else:
            if current_text:
                current_text += "\n\n" + paragraph
            else:
                current_text = prefix + paragraph

        current_section = section

    if current_text:
        save_chunk(current_text, current_section)

    return chunks


def load_chunks(docs_dir: Path = DOCS_DIR) -> list[Chunk]:
    chunks = []

    for source, metadata, body in load_documents(docs_dir):
        chunks.extend(split(body, source, metadata))

    return chunks
