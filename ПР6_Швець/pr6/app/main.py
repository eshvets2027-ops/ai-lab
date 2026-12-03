"""Веб-рівень застосунку: сторінка помічника і JSON-ендпоінти.

Цей файл не знає ані як шукаються фрагменти, ані як збирається контекст,
ані якою моделлю й за якою інструкцією отримано відповідь — усе це
лишається в `app/retrieval.py`, `app/llm.py`, `app/schema.py` і
поєднується в `app/rag.py`. Тут вирішується інше: що застосунок приймає
від сторінки, що віддає їй і з яким HTTP-статусом.

Індекс будується заздалегідь командою `python ingest.py` (з папки pr6),
а тут лише читається при старті — як у ПР5.

Запуск із папки pr6:

    uvicorn app.main:app --reload

Далі відкрийте http://127.0.0.1:8000
"""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import index, keyword, rag, llm

app = FastAPI(title="RAG-помічник магазину «Сузір'я» — ПР6")
INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"


class AskRequest(BaseModel):
    question: str
    filters: dict = Field(default_factory=dict)


def hit_to_dict(hit):
    return {
        "score": hit.score,
        "text": hit.chunk.text,
        "source": hit.chunk.source,
        "metadata": hit.chunk.metadata,
    }


def answer_to_dict(result: rag.Answer):
    return {
        "answer": result.text,
        "found": result.found,
        "sources": [
            {"ref": s.ref, "score": s.score, "source": s.chunk.source,
             "metadata": s.chunk.metadata, "text": s.chunk.text}
            for s in result.sources
        ],
        "retrieved": [hit_to_dict(h) for h in result.retrieved],
        "model": result.model,
        "elapsed": result.elapsed,
        "usage": result.usage,
    }


@app.on_event("startup")
def load_indexes():
    app.state.index = None
    app.state.keyword_index = None
    try:
        app.state.index = index.load()
        app.state.keyword_index = keyword.build(app.state.index.chunks)
    except Exception as exc:
        print(f"Індекс не завантажено: {type(exc).__name__}: {exc}")


@app.get("/", response_class=HTMLResponse)
def page():
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/status")
def api_status():
    idx = app.state.index
    if idx is None:
        return {"ready": False, "hint": "Індекс не збудовано — виконайте python ingest.py"}
    return {
        "ready": True,
        "chunks": len(idx),
        "documents": len({chunk.source for chunk in idx.chunks}),
        "model": idx.model_name,
    }


@app.post("/api/ask")
def api_ask(payload: AskRequest):
    if not payload.question or not payload.question.strip():
        raise HTTPException(status_code=400, detail="Введіть питання.")
    if app.state.index is None:
        raise HTTPException(status_code=503, detail="Індекс не збудовано. Виконайте python ingest.py.")
    try:
        result = rag.answer(
            payload.question, app.state.index, app.state.keyword_index,
            filters=payload.filters or None
        )
        return answer_to_dict(result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except llm.LLMError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except Exception as exc:
        print(f"Помилка /api/ask: {type(exc).__name__}: {exc}")
        raise HTTPException(status_code=500, detail="Внутрішня помилка під час обробки питання.") from exc
