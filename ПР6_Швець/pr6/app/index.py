"""Векторний індекс: зберігання векторів фрагментів і пошук найближчих.

Цей модуль — той самий, що в ПР5, і тут він лишений заготовкою навмисно.
Замініть файл своєю реалізацією з `pr5/app/` цілком: у ПР6 вона не
змінюється, а лише використовується. Якщо в ПР5 ви перейменували
функції або поля — узгодьте з ними виклики в нових модулях.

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
SIMILARITY_THRESHOLD = float(_threshold) if _threshold else None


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


def build(chunks: list[Chunk], vectors: np.ndarray, model_name: str) -> SearchIndex:
    vectors = np.asarray(vectors, dtype=np.float32)
    if len(chunks) != len(vectors):
        raise ValueError("Кількість фрагментів не збігається з кількістю векторів.")
    if len(vectors) and vectors.ndim != 2:
        raise ValueError("Вектори мають бути двовимірним масивом.")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True) if len(vectors) else np.empty((0, 1))
    norms[norms == 0] = 1
    vectors = vectors / norms if len(vectors) else vectors
    return SearchIndex(chunks, vectors, model_name)


def save(index: SearchIndex, path: Path = INDEX_DIR) -> None:
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "vectors.npy", index.vectors)
    data = {
        "model_name": index.model_name,
        "chunks": [
            {"text": c.text, "source": c.source, "metadata": c.metadata}
            for c in index.chunks
        ],
    }
    (path / "index.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load(path: Path = INDEX_DIR) -> SearchIndex:
    json_path = path / "index.json"
    vector_path = path / "vectors.npy"
    if not json_path.exists() or not vector_path.exists():
        raise FileNotFoundError("Індекс не збудовано. Спочатку виконайте: python ingest.py")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    chunks = [Chunk(x["text"], x["source"], x.get("metadata", {})) for x in data["chunks"]]
    vectors = np.load(vector_path)
    if len(chunks) != len(vectors):
        raise ValueError("Файли індексу пошкоджені: різна кількість фрагментів і векторів.")
    return build(chunks, vectors, data["model_name"])


def _matches(metadata: dict, filters: dict | None) -> bool:
    if not filters:
        return True
    for key, value in filters.items():
        actual = str(metadata.get(key, "")).strip().casefold()
        wanted = str(value).strip().casefold()
        if wanted and actual != wanted:
            return False
    return True


def search(index: SearchIndex, query_vector: np.ndarray, top_k: int = DEFAULT_TOP_K,
           filters: dict | None = None, threshold: float | None = SIMILARITY_THRESHOLD) -> list[Hit]:
    if not index.chunks:
        return []
    query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
    if query.shape[0] != index.vectors.shape[1]:
        raise ValueError("Розмірність вектора запиту не збігається з індексом.")
    scores = index.vectors @ query
    candidates = []
    for i, score in enumerate(scores):
        chunk = index.chunks[i]
        if not _matches(chunk.metadata, filters):
            continue
        value = float(score)
        if threshold is not None and value < threshold:
            continue
        candidates.append(Hit(chunk, value))
    candidates.sort(key=lambda item: item.score, reverse=True)
    return candidates[:max(1, top_k)]
