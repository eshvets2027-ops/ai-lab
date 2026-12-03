"""Векторний індекс: зберігання векторів фрагментів і пошук найближчих.

Індекс — це вектори всіх фрагментів, самі фрагменти з метаданими й назва
моделі, якою вектори отримано. Він будується окремою командою
(`ingest.py`) і зберігається на диску, а застосунок при старті лише
читає його: перераховувати ембедінги колекції на кожен запуск — марна
трата часу, а на кожен запит — тим паче.

Веб-рівень (`app/main.py`) звертається сюди з вектором запиту й отримує
список влучень із оцінкою схожості. Звідки береться вектор — не справа
індексу; що показувати клієнтові — не його справа теж.

Функції нижче — заготовки. Реалізуйте їх самі, ухваливши рішення з
розділу 2 практичної роботи:

* яку міру схожості взяти й що зробити з векторами перед порівнянням;
* як шукати: перебір усіх векторів (для сотень фрагментів — цілком
  доречно) чи бібліотека наближеного пошуку;
* у якому вигляді зберігати індекс на диску і що обовʼязково покласти
  поруч із векторами, щоб потім не переплутати, чиї вони;
* де застосовувати фільтри за метаданими — до ранжування чи після — і що
  станеться з top-k у кожному з варіантів;
* що робити з кількома фрагментами одного документа у видачі;
* чи потрібен поріг схожості й звідки взяти його значення.
"""


import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from .documents import Chunk

load_dotenv()

INDEX_DIR = Path(__file__).parent.parent / "index"

DEFAULT_TOP_K = int(os.getenv("SEARCH_TOP_K", "5"))

_threshold = os.getenv("SIMILARITY_THRESHOLD", "").strip()

SIMILARITY_THRESHOLD = (
    float(_threshold) if _threshold else None
)


@dataclass
class Hit:
    chunk: Chunk
    score: float


@dataclass
class SearchIndex:
    chunks: list[Chunk]
    vectors: np.ndarray
    model_name: str
    extra: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.chunks)


def normalize_vectors(vectors):
    vectors = np.asarray(vectors, dtype=np.float32)

    if vectors.ndim != 2:
        raise ValueError("Вектори повинні бути двовимірним масивом")

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)

    norms[norms == 0] = 1.0

    return vectors / norms


def build(
    chunks: list[Chunk],
    vectors: np.ndarray,
    model_name: str
) -> SearchIndex:

    vectors = np.asarray(vectors, dtype=np.float32)

    if len(chunks) != len(vectors):
        raise ValueError(
            "Кількість фрагментів не збігається з кількістю векторів"
        )

    if len(chunks) == 0:
        raise ValueError("Немає фрагментів для індексування")

    if vectors.ndim != 2:
        raise ValueError("Неправильна розмірність векторів")

    if not np.isfinite(vectors).all():
        raise ValueError("Вектори містять некоректні значення")

    vectors = normalize_vectors(vectors)

    return SearchIndex(
        chunks=chunks,
        vectors=vectors,
        model_name=model_name
    )


def save(index: SearchIndex, path: Path = INDEX_DIR) -> None:
    path.mkdir(parents=True, exist_ok=True)

    np.save(
        path / "vectors.npy",
        index.vectors
    )

    data = {
        "model_name": index.model_name,
        "extra": index.extra,
        "chunks": [
            {
                "text": chunk.text,
                "source": chunk.source,
                "metadata": chunk.metadata
            }
            for chunk in index.chunks
        ]
    }

    with open(
        path / "index.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(f"Індекс збережено: {path}")


def load(path: Path = INDEX_DIR) -> SearchIndex:
    json_path = path / "index.json"
    vectors_path = path / "vectors.npy"

    if not json_path.exists() or not vectors_path.exists():
        raise FileNotFoundError(
            "Індекс не знайдено. Виконайте python ingest.py"
        )

    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    vectors = np.load(vectors_path)

    chunks = []

    for item in data["chunks"]:
        chunks.append(
            Chunk(
                text=item["text"],
                source=item["source"],
                metadata=item["metadata"]
            )
        )

    if len(chunks) != len(vectors):
        raise ValueError("Пошкоджений індекс: кількість векторів не збігається")

    vectors = normalize_vectors(vectors)

    return SearchIndex(
        chunks=chunks,
        vectors=vectors,
        model_name=data["model_name"],
        extra=data.get("extra", {})
    )


def search(
    index: SearchIndex,
    query_vector: np.ndarray,
    top_k: int = DEFAULT_TOP_K,
    filters: dict | None = None,
    threshold: float | None = SIMILARITY_THRESHOLD
) -> list[Hit]:

    if top_k < 1:
        raise ValueError("top_k має бути більше нуля")

    if threshold is not None and not -1 <= threshold <= 1:
        raise ValueError("Поріг має бути від -1 до 1")

    query_vector = np.asarray(query_vector, dtype=np.float32).reshape(-1)

    if query_vector.shape[0] != index.vectors.shape[1]:
        raise ValueError("Розмірність вектора запиту не збігається з індексом")

    norm = np.linalg.norm(query_vector)

    if norm == 0 or not np.isfinite(norm):
        raise ValueError("Некоректний вектор запиту")

    query_vector = query_vector / norm

    scores = np.dot(index.vectors, query_vector)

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

        score = float(scores[i])

        if threshold is not None and score < threshold:
            continue

        hits.append(
            Hit(
                chunk=chunk,
                score=score
            )
        )

    hits.sort(
        key=lambda hit: hit.score,
        reverse=True
    )

    return hits[:top_k]
