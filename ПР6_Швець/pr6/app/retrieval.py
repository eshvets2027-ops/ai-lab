"""Відбір фрагментів для моделі та збирання контексту.

Між пошуком із ПР5 і мовною моделлю стоїть шар, якого в ПР5 не було: він
вирішує, *що саме* модель побачить. Пошук повертає влучення з оцінками —
стільки, скільки попросили; модель потребує тексту — обмеженого за
розміром, упорядкованого, з позначками джерел, на які вона зможе
послатися. Цей шар — тут.

Сам пошук сюди імпортується, а не переписується: `index.search` і
`keyword.search` — ваші модулі з ПР5. Веб-рівень сюди не звертається;
цей модуль викликає `app/rag.py`.

Функції нижче — заготовки. Реалізуйте їх самі, ухваливши рішення з
розділу 2 практичної роботи:

* яким пошуком добирати фрагменти — семантичним, за словами, обома
  (і як тоді злити дві видачі в одну);
* які фільтри накладає код **завжди**, незалежно від того, що просив
  користувач: аудиторія, статус документа;
* скільки фрагментів віддавати моделі, чи згортати кілька фрагментів
  одного документа й чи потрібен поріг «нижче — не віддавати»;
* у якому порядку ставити фрагменти в контекст і як їх позначати, щоб
  модель могла послатися на конкретний;
* як умістити контекст у бюджет і що відкидати, коли він не вміщується.
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

from . import embeddings, index as vector_index, keyword
from .index import Hit, SearchIndex
from .keyword import KeywordIndex


load_dotenv()

CONTEXT_CHUNKS = int(os.getenv("RAG_CONTEXT_CHUNKS", "4"))
CONTEXT_BUDGET = int(os.getenv("RAG_CONTEXT_BUDGET", "1500"))
CANDIDATES = int(os.getenv("RAG_RETRIEVAL_CANDIDATES", "20"))

ALLOWED_FILTERS = {"product", "category"}


@dataclass
class Source:
    ref: int
    chunk: object
    score: float


def _public_chunk(chunk) -> bool:
    """Exclude internal and unpublished documents."""

    metadata = chunk.metadata or {}

    audience = str(
        metadata.get("audience", "")
    ).strip().casefold()

    status = str(
        metadata.get("status", "")
    ).strip().casefold()

    source = str(chunk.source).casefold()

    title = str(
        metadata.get("title", "")
    ).casefold()

    internal_markers = (
        "внутріш",
        "службов",
        "оператор",
        "адміністратор",
        "internal",
        "operator",
        "administrator",
        "admin"
    )

    # Internal documents must never enter the context.
    for marker in internal_markers:
        if marker in audience:
            return False

        if marker in source:
            return False

        if marker in title:
            return False

    inactive_statuses = (
        "чернетка",
        "неактивний",
        "неактивна",
        "архів",
        "скасований",
        "скасована",
        "застарілий",
        "застаріла",
        "draft",
        "inactive",
        "archived",
        "deleted",
        "unpublished"
    )

    for marker in inactive_statuses:
        if marker in status:
            return False

    return True


def _check_filters(filters: dict | None) -> dict:
    """Validate user filters."""

    if filters is None:
        return {}

    if not isinstance(filters, dict):
        raise ValueError("Фільтри повинні бути словником.")

    unknown = set(filters) - ALLOWED_FILTERS

    if unknown:
        raise ValueError(
            "Невідомі фільтри: " + ", ".join(sorted(unknown))
        )

    return filters


def _chunk_key(chunk) -> tuple:
    """Create a unique key for a chunk."""

    return (
        str(chunk.source),
        str(chunk.metadata.get("chunk", "")),
        chunk.text
    )


def retrieve(
    query: str,
    index: SearchIndex,
    keyword_index: KeywordIndex | None,
    filters: dict | None = None
) -> list[Hit]:
    """Combine semantic and keyword search using RRF."""

    query = str(query).strip()

    if not query:
        return []

    filters = _check_filters(filters)

    if not index or not index.chunks:
        return []

    candidate_count = max(
        CANDIDATES,
        len(index.chunks)
    )

    # Semantic search.
    semantic = vector_index.search(
        index,
        embeddings.embed_query(query),
        top_k=candidate_count,
        filters=filters or None,
        threshold=None
    )

    # Keyword search.
    if keyword_index is not None:
        lexical = keyword.search(
            keyword_index,
            query,
            top_k=candidate_count,
            filters=filters or None
        )
    else:
        lexical = []

    # Reciprocal Rank Fusion.
    fused = {}
    objects = {}

    for rank, hit in enumerate(semantic, start=1):
        key = _chunk_key(hit.chunk)

        fused[key] = fused.get(key, 0.0) + (
            1.0 / (60 + rank)
        )

        objects[key] = hit.chunk

    for rank, hit in enumerate(lexical, start=1):
        key = _chunk_key(hit.chunk)

        fused[key] = fused.get(key, 0.0) + (
            1.0 / (60 + rank)
        )

        objects[key] = hit.chunk

    # Apply mandatory document restrictions.
    ranked = []

    for key, score in fused.items():
        chunk = objects[key]

        if not _public_chunk(chunk):
            continue

        ranked.append(
            Hit(chunk, score)
        )

    ranked.sort(
        key=lambda item: item.score,
        reverse=True
    )

    # Limit the number of chunks from one document.
    result = []
    per_source = {}

    for hit in ranked:
        source_name = hit.chunk.source

        count = per_source.get(source_name, 0)

        if count >= 2:
            continue

        result.append(hit)

        per_source[source_name] = count + 1

        if len(result) >= CONTEXT_CHUNKS:
            break

    return result


def _estimate_tokens(text: str) -> int:
    """Estimate token count approximately."""

    return max(1, len(text) // 4)


def build_context(
    hits: list[Hit],
    budget: int = CONTEXT_BUDGET
) -> tuple[str, list[Source]]:
    """Build numbered context for the language model."""

    blocks = []
    sources = []

    used = 0

    for hit in hits:
        metadata = hit.chunk.metadata or {}

        title = metadata.get(
            "title",
            hit.chunk.source
        )

        section = metadata.get(
            "section",
            ""
        )

        ref = len(sources) + 1

        header = (
            f"[ДЖЕРЕЛО {ref} | "
            f"Файл: {hit.chunk.source} | "
            f"Назва: {title}"
        )

        if section:
            header += f" | Розділ: {section}"

        header += "]"

        block = header + "\n" + hit.chunk.text

        cost = _estimate_tokens(block)

        if used + cost > budget:
            continue

        blocks.append(block)

        sources.append(
            Source(
                ref=ref,
                chunk=hit.chunk,
                score=hit.score
            )
        )

        used += cost

    return "\n\n".join(blocks), sources

