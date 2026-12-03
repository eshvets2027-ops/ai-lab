"""Модуль ембедінгів: єдине місце застосунку, яке знає, яка модель
перетворює текст на вектор і як її викликати.

Індекс (`app/index.py`) і веб-рівень (`app/main.py`) отримують звідси
готові вектори й не знають, локальна це модель чи API. Замінивши модель
тут, ви не змінюєте решту коду — але маєте перебудувати індекс: вектори
різних моделей непорівнянні.

Функції нижче — заготовки. Реалізуйте їх самі, ухваливши рішення з
розділу 2 практичної роботи:

* яку модель узяти й чому саме її: мови, розмірність, довжина входу,
  розмір, швидкість на CPU;
* чи потрібні моделі префікси для запиту й для тексту (у деяких моделей
  запит і документ кодуються по-різному — дивіться картку моделі);
* чи нормалізувати вектори і де — тут чи в індексі;
* як кодувати кілька сотень фрагментів: по одному чи пакетами.

Назва моделі читається з `.env`; значення за замовчуванням — відправна
точка, а не рекомендація.
"""


import os

import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "intfloat/multilingual-e5-small"
)

_model = None


def get_model():
    global _model

    if _model is None:
        print(f"Завантаження моделі: {MODEL_NAME}")
        _model = SentenceTransformer(MODEL_NAME)
        print("Модель успішно завантажена")

    return _model


def embed_passages(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    model = get_model()

    prepared_texts = [
        "passage: " + text
        for text in texts
    ]

    vectors = model.encode(
        prepared_texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return np.asarray(vectors, dtype=np.float32)


def embed_query(text: str) -> np.ndarray:
    model = get_model()

    prepared_text = "query: " + text.strip()

    vector = model.encode(
        [prepared_text],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return np.asarray(vector[0], dtype=np.float32)
