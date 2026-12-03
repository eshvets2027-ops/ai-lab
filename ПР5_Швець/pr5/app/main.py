"""Веб-рівень застосунку: сторінка пошуку і JSON-ендпоінти.

Цей файл не знає ані якою моделлю отримано вектори, ані як влаштований
індекс, ані як ранжує пошук за словами — усе це лишається в модулях
`app/embeddings.py`, `app/index.py`, `app/keyword.py`. Тут вирішується
інше: що застосунок приймає від сторінки, що віддає їй і з яким
HTTP-статусом.

Індекс будується заздалегідь командою `python ingest.py` (з папки pr5),
а тут лише читається при старті.

Запуск із папки pr5:

    uvicorn app.main:app --reload

Далі відкрийте http://127.0.0.1:8000
"""

import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import embeddings, index, keyword

app = FastAPI(title="Пошук у базі знань — ПР5")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"

ALLOWED_FILTERS = {
    "audience",
    "status",
    "category",
    "product"
}


class SearchRequest(BaseModel):
    query: str
    mode: str = "both"
    top_k: int = Field(default=index.DEFAULT_TOP_K, ge=1, le=50)
    filters: dict = Field(default_factory=dict)
    threshold: float | None = None


def hit_to_dict(hit: index.Hit) -> dict:
    return {
        "score": round(hit.score, 4),
        "text": hit.chunk.text,
        "source": hit.chunk.source,
        "metadata": hit.chunk.metadata
    }


@app.on_event("startup")
def load_indexes():
    app.state.index = None
    app.state.keyword_index = None

    try:
        app.state.index = index.load()

        app.state.keyword_index = keyword.build(
            app.state.index.chunks
        )

        print("Індекс успішно завантажено")
        print(f"Кількість фрагментів: {len(app.state.index)}")
        print(f"Модель: {app.state.index.model_name}")

    except Exception as exc:
        print(
            f"Індекс не завантажено: "
            f"{type(exc).__name__}: {exc}"
        )


@app.get("/", response_class=HTMLResponse)
def page():
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/status")
def api_status():
    idx = app.state.index

    if idx is None:
        return {
            "ready": False,
            "hint": "Індекс не збудовано. Виконайте python ingest.py"
        }

    sources = {
        chunk.source for chunk in idx.chunks
    }

    return {
        "ready": True,
        "chunks": len(idx),
        "documents": len(sources),
        "model": idx.model_name
    }


@app.post("/api/search")
def api_search(payload: SearchRequest):

    query = payload.query.strip()

    if not query:
        raise HTTPException(
            status_code=400,
            detail="Введіть пошуковий запит"
        )

    if payload.mode not in ("semantic", "keyword", "both"):
        raise HTTPException(
            status_code=400,
            detail="Невідомий режим пошуку"
        )

    if payload.threshold is not None:
        if not -1 <= payload.threshold <= 1:
            raise HTTPException(
                status_code=400,
                detail="Поріг схожості повинен бути від -1 до 1"
            )

    if not isinstance(payload.filters, dict):
        raise HTTPException(
            status_code=400,
            detail="Фільтри повинні бути словником"
        )

    unknown_filters = (
        set(payload.filters.keys()) - ALLOWED_FILTERS
    )

    if unknown_filters:
        raise HTTPException(
            status_code=400,
            detail=f"Невідомі фільтри: {', '.join(unknown_filters)}"
        )

    idx = app.state.index
    keyword_idx = app.state.keyword_index

    if (
        payload.mode in ("semantic", "both")
        or payload.mode == "keyword"
    ):
        if idx is None or keyword_idx is None:
            raise HTTPException(
                status_code=503,
                detail="Індекс відсутній. Спочатку виконайте python ingest.py"
            )

    if payload.mode in ("semantic", "both"):
        if idx.model_name != embeddings.MODEL_NAME:
            raise HTTPException(
                status_code=409,
                detail=(
                    "Модель не відповідає моделі індексу. "
                    "Перебудуйте індекс командою python ingest.py"
                )
            )

    result = {
        "query": query,
        "semantic": None,
        "keyword": None,
        "elapsed": {}
    }

    filters = payload.filters or None

    if payload.mode in ("semantic", "both"):
        try:
            started = time.perf_counter()

            vector = embeddings.embed_query(query)

            hits = index.search(
                idx,
                vector,
                top_k=payload.top_k,
                filters=filters,
                threshold=(
                    payload.threshold
                    if payload.threshold is not None
                    else index.SIMILARITY_THRESHOLD
                )
            )

            result["elapsed"]["semantic"] = round(
                time.perf_counter() - started,
                5
            )

            result["semantic"] = [
                hit_to_dict(hit) for hit in hits
            ]

        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Помилка семантичного пошуку: {exc}"
            )

    if payload.mode in ("keyword", "both"):
        try:
            started = time.perf_counter()

            hits = keyword.search(
                keyword_idx,
                query,
                top_k=payload.top_k,
                filters=filters
            )

            result["elapsed"]["keyword"] = round(
                time.perf_counter() - started,
                5
            )

            result["keyword"] = [
                hit_to_dict(hit) for hit in hits
            ]

        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Помилка пошуку за словами: {exc}"
            )

    return result
