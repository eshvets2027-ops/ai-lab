"""Веб-рівень застосунку: сторінка помічника оператора і JSON-ендпоінти.

Цей файл не знає ані який провайдер відповідає, ані скільки було спроб,
ані в якому потоці йде генерація — усе це в `app/gateway.py`,
`app/providers/` і `app/jobs.py`. Тут вирішується інше: що застосунок
приймає від сторінки, що віддає їй і з яким HTTP-статусом, і як події
фонової роботи стають потоком server-sent events.

Запуск із папки pr10:

    uvicorn app.main:app --reload

Далі відкрийте http://127.0.0.1:8000
"""


import json
import logging
import math
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from . import gateway, jobs, limits, samples

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("pr10.web")

app = FastAPI(title="Помічник оператора — ПР10")
INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"


class AppError(Exception):
    """Контрольована HTTP-помилка в єдиному форматі JSON."""

    def __init__(
        self,
        status_code: int,
        kind: str,
        message: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.kind = kind
        self.message = message
        self.headers = headers or {}


class DraftIn(BaseModel):
    """Замовлення чернетки зі сторінки."""

    request_id: str
    client: str = "anonymous"


def _req_id(request: Request) -> str:
    return getattr(request.state, "request_id", None) or uuid.uuid4().hex[:8]


def _error_payload(kind: str, message: str, request_id: str) -> dict:
    return {"error": {"kind": kind, "message": message, "request_id": request_id}}


@app.middleware("http")
async def attach_request_id(request: Request, call_next):
    req_id = (request.headers.get("X-Request-ID") or "").strip() or uuid.uuid4().hex[:8]
    request.state.request_id = req_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = req_id
    return response


@app.exception_handler(AppError)
async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content=_error_payload(exc.kind, exc.message, _req_id(request)),
        headers=exc.headers,
    )


@app.exception_handler(RequestValidationError)
async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content=_error_payload("bad_request", "Некоректні параметри запиту.", _req_id(request)),
    )


@app.exception_handler(Exception)
async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    req_id = _req_id(request)
    logger.exception("Unhandled web error request_id=%s", req_id)
    return JSONResponse(
        status_code=500,
        content=_error_payload("unknown", "Внутрішня помилка сервера.", req_id),
    )


def draft_to_dict(draft: jobs.Draft) -> dict:
    """Знімок чернетки для сторінки — без журналу подій."""
    data = asdict(draft)
    data["events"] = len(draft.events)
    return data


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    """Віддати сторінку."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/health")
def api_health() -> dict:
    """Чинні налаштування — без секретних ключів."""
    return {"gateway": gateway.settings(), "limits": limits.settings()}


@app.get("/api/requests")
def api_requests() -> list[dict]:
    """Зразки звернень для вибору на сторінці."""
    return [samples.public(s) for s in samples.all_samples()]


@app.post("/api/drafts", status_code=202)
def api_create(payload: DraftIn) -> dict:
    """Замовити чернетку. Повертає її стан одразу, не чекаючи на генерацію."""
    sample = samples.get(payload.request_id)
    if sample is None:
        raise AppError(404, "not_found", f"Звернення «{payload.request_id}» не знайдено.")

    try:
        limits.acquire(payload.client)
    except limits.RateLimited as exc:
        retry_sec = max(1, math.ceil(exc.retry_after))
        raise AppError(
            429,
            "rate_limit",
            f"Перевищено ліміт запитів. Спробуйте знову через {retry_sec} с.",
            headers={"Retry-After": str(retry_sec)},
        ) from exc

    return draft_to_dict(jobs.start(sample, payload.client))


@app.get("/api/drafts")
def api_drafts() -> list[dict]:
    """Останні чернетки, нові першими."""
    return [draft_to_dict(d) for d in jobs.list_drafts()]


@app.get("/api/drafts/{draft_id}")
def api_draft(draft_id: str) -> dict:
    """Знімок однієї чернетки."""
    draft = jobs.get(draft_id)
    if draft is None:
        raise AppError(404, "not_found", f"Чернетку «{draft_id}» не знайдено.")
    return draft_to_dict(draft)


@app.get("/api/drafts/{draft_id}/events")
def api_events(draft_id: str, request: Request) -> StreamingResponse:
    """Потік подій чернетки у форматі server-sent events."""
    if jobs.get(draft_id) is None:
        raise AppError(404, "not_found", f"Чернетку «{draft_id}» не знайдено.")

    try:
        since = max(0, int(request.headers.get("last-event-id") or 0))
    except ValueError:
        since = 0

    def stream() -> Iterator[str]:
        for event in jobs.subscribe(draft_id, since):
            if event is None:
                yield ": ping\n\n"
                continue
            data = json.dumps(event["data"], ensure_ascii=False)
            yield f"id: {event['id']}\nevent: {event['event']}\ndata: {data}\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/drafts/{draft_id}/cancel")
def api_cancel(draft_id: str) -> dict:
    """Скасувати генерацію."""
    try:
        return draft_to_dict(jobs.cancel(draft_id))
    except jobs.DraftNotFoundError as exc:
        raise AppError(404, "not_found", f"Чернетку «{draft_id}» не знайдено.") from exc
    except jobs.DraftAlreadyFinishedError as exc:
        raise AppError(
            409,
            "conflict",
            f"Чернетку «{draft_id}» уже завершено (статус: {exc}).",
        ) from exc