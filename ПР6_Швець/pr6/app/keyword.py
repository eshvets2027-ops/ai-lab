"""Пошук за ключовими словами — точка порівняння для семантичного.

Цей модуль — той самий, що в ПР5, і тут він лишений заготовкою навмисно.
Замініть файл своєю реалізацією з `pr5/app/` цілком: у ПР6 вона не
змінюється, а лише використовується. Якщо в ПР5 ви перейменували
функції або поля — узгодьте з ними виклики в нових модулях.

Той самий набір фрагментів, той самий формат влучень (`Hit`), ті самі
фільтри — інший спосіб ранжувати. Без цього модуля не буде з чим
порівнювати семантичний пошук, а без порівняння — не буде відповіді на
питання, чи він узагалі потрібен для цієї колекції.

Функції нижче — заготовки. Реалізуйте їх самі, ухваливши рішення:

* як розбивати текст на слова: що робити з регістром, розділовими
  знаками, апострофом у «звʼязок», числами й артикулами на кшталт
  `OR-X2-BLK`;
* чи зводити слова до основи — і чим, якщо так; без цього «повернути»
  й «повернення» для пошуку різні слова;
* чим ранжувати: кількістю збігів, TF-IDF, BM25 (пакет `rank_bm25`
  вже в залежностях);
* у яких одиницях оцінка й чи можна її порівнювати з оцінкою
  семантичного пошуку.
"""

import re
from dataclasses import dataclass, field

from rank_bm25 import BM25Okapi

from .documents import Chunk
from .index import DEFAULT_TOP_K, Hit


@dataclass
class KeywordIndex:
    chunks: list[Chunk]
    extra: dict = field(default_factory=dict)


def tokenize(text: str) -> list[str]:
    """Convert text into searchable tokens."""
    text = text.casefold()

    return re.findall(
        r"[a-zа-яіїєґ0-9]+(?:[-'’ʼ][a-zа-яіїєґ0-9]+)*",
        text
    )


def build(chunks: list[Chunk]) -> KeywordIndex:
    """Build BM25 index from document chunks."""
    tokens = []

    for chunk in chunks:
        title = str(chunk.metadata.get("title", ""))
        section = str(chunk.metadata.get("section", ""))
        source = str(chunk.source)

        searchable_text = (
            title + " " +
            section + " " +
            source + " " +
            chunk.text
        )

        tokens.append(tokenize(searchable_text))

    model = BM25Okapi(tokens) if tokens else None

    return KeywordIndex(
        chunks=chunks,
        extra={
            "model": model,
            "tokens": tokens
        }
    )


def search(
    index: KeywordIndex,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    filters: dict | None = None
) -> list[Hit]:
    """Find the most relevant chunks using BM25."""
    if index is None:
        return []

    model = index.extra.get("model")

    if model is None:
        return []

    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    scores = model.get_scores(query_tokens)

    hits = []

    for i, score in enumerate(scores):
        chunk = index.chunks[i]

        if filters:
            valid = True

            for key, value in filters.items():
                chunk_value = str(
                    chunk.metadata.get(key, "")
                ).strip().casefold()

                filter_value = str(value).strip().casefold()

                if chunk_value != filter_value:
                    valid = False
                    break

            if not valid:
                continue

        if score > 0:
            hits.append(Hit(chunk, float(score)))

    hits.sort(
        key=lambda item: item.score,
        reverse=True
    )

    return hits[:max(1, top_k)]
