"""Пошук за ключовими словами — точка порівняння для семантичного.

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


import math
import re
from collections import Counter
from dataclasses import dataclass, field

from .documents import Chunk
from .index import DEFAULT_TOP_K, Hit


@dataclass
class KeywordIndex:
    chunks: list[Chunk]
    extra: dict = field(default_factory=dict)


def tokenize(text: str) -> list[str]:
    text = text.lower()

    text = text.replace("’", "'").replace("ʼ", "'")

    tokens = re.findall(
        r"[^\W_]+(?:[-'][^\W_]+)*",
        text,
        flags=re.UNICODE
    )

    return tokens


def build(chunks: list[Chunk]) -> KeywordIndex:
    documents = []

    document_frequencies = Counter()
    document_lengths = []

    for chunk in chunks:
        tokens = tokenize(chunk.text)

        documents.append(Counter(tokens))
        document_lengths.append(len(tokens))

        for word in set(tokens):
            document_frequencies[word] += 1

    total_documents = len(chunks)

    average_length = (
        sum(document_lengths) / total_documents
        if total_documents else 0
    )

    extra = {
        "documents": documents,
        "document_frequencies": document_frequencies,
        "document_lengths": document_lengths,
        "average_length": average_length,
        "total_documents": total_documents,
        "k1": 1.5,
        "b": 0.75
    }

    return KeywordIndex(
        chunks=chunks,
        extra=extra
    )


def search(
    index: KeywordIndex,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    filters: dict | None = None
) -> list[Hit]:

    if top_k < 1:
        raise ValueError("top_k має бути більше нуля")

    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    extra = index.extra

    documents = extra["documents"]
    document_frequencies = extra["document_frequencies"]
    document_lengths = extra["document_lengths"]

    total_documents = extra["total_documents"]
    average_length = extra["average_length"]

    k1 = extra["k1"]
    b = extra["b"]

    query_counts = Counter(query_tokens)

    hits = []

    for i, chunk in enumerate(index.chunks):
        if filters:
            matches = True

            for key, value in filters.items():
                if chunk.metadata.get(key) != value:
                    matches = False
                    break

            if not matches:
                continue

        score = 0.0
        document = documents[i]
        doc_length = document_lengths[i]

        for word, query_frequency in query_counts.items():
            frequency = document.get(word, 0)

            if frequency == 0:
                continue

            df = document_frequencies[word]

            idf = math.log(
                1 + (total_documents - df + 0.5) / (df + 0.5)
            )

            denominator = (
                frequency +
                k1 * (
                    1 - b +
                    b * doc_length / max(average_length, 1)
                )
            )

            word_score = (
                idf *
                frequency *
                (k1 + 1) /
                denominator
            )

            score += word_score * query_frequency

        if score > 0:
            hits.append(
                Hit(
                    chunk=chunk,
                    score=float(score)
                )
            )

    hits.sort(
        key=lambda hit: hit.score,
        reverse=True
    )

    return hits[:top_k]
