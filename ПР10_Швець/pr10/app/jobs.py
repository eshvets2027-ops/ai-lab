"""Фонові задачі: чернетка генерується не в HTTP-запиті, а окремо.

`POST /api/drafts` повертається одразу з номером чернетки, а робота
триває у фоні: сторінка дізнається про стан через потік подій
(`GET /api/drafts/{id}/events`) або знімок (`GET /api/drafts/{id}`) і
може скасувати її (`POST /api/drafts/{id}/cancel`). Так чернетка не
прив'язана до одного HTTP-зʼєднання: сторінку можна перезавантажити,
а потім відкрити ту саму чернетку й побачити все, що встигло статися.

Модуль не знає, як влаштований шлюз і що саме генерується; він знає
лише `Draft`, події і те, що робота виконується не в потоці запиту.

Що тут дано готовим — реєстр чернеток і події. `emit` додає подію до
журналу чернетки й будить тих, хто чекає; `subscribe` віддає події
від указаного номера і далі в міру надходження, доки чернетка не
дійде до кінцевого статусу. Веб-рівень перетворює це на
server-sent events; реалізація фонової роботи до цього не торкається.

Заготовки — `start` і `cancel`. Рішення з розділу 2 практичної роботи:

* у чому виконувати: потік на чернетку, пул потоків, asyncio-задача?
  Що обмежує кількість одночасних робіт — це чи шлюз;
* порядок дій у фоновій роботі: яку подію й який статус виставити
  спершу, що робити з фрагментами, що — з результатом і з помилкою.
  Жоден виняток не має лишити чернетку в стані `running`;
* скасування — спільне: фонова робота сама перевіряє прапорець між
  фрагментами й спробами. Хто його ставить, де він живе, що
  відбувається з текстом, який уже надіслано, і чи може скасована
  чернетка потім стати `done`, якщо потік завершився пізніше;
* `cancel` для чернетки, яка вже завершена чи не існує, — помилка якого
  роду і з яким HTTP-статусом;
* що буває зі старими чернетками: реєстр у памʼяті росте з кожною.
  Скільки тримати і коли прибирати.

Події, які розуміє сторінка (інші вона показує як є):

    status     {"status": "running", "attempt": 1, "provider": "openai",
                "fallback": false, "detail": "…"}
    delta      {"text": "…"}                      приріст тексту
    done       {"text": "…", "provider": "…", "model": "…",
                "usage": {...}, "elapsed": {...}, "attempts": 2,
                "fallback": false, "warnings": ["…"]}
    error      {"kind": "timeout", "message": "…", "retryable": true}
    cancelled  {}

Поля — відправна точка; змінюючи їх, змініть і сторінку.
"""


import datetime
import logging
import threading
import uuid
from dataclasses import dataclass, field
from time import perf_counter
from typing import Iterator

from . import drafting, gateway
from .providers.base import ProviderError

logger = logging.getLogger("pr10.jobs")

# Статуси, після яких подій більше не буде.
TERMINAL = {"done", "failed", "cancelled"}
MAX_DRAFTS = 100


class DraftNotFoundError(Exception):
    """Чернетку не знайдено."""


class DraftAlreadyFinishedError(Exception):
    """Чернетку вже завершено (done, failed або cancelled)."""


@dataclass
class Draft:
    """Стан однієї чернетки."""

    draft_id: str
    request_id: str
    client: str
    status: str = "queued"
    text: str = ""
    attempts: int = 0
    provider: str | None = None
    model: str | None = None
    fallback: bool = False
    error: dict | None = None
    usage: dict | None = None
    elapsed: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    events: list[dict] = field(default_factory=list)


_drafts: dict[str, Draft] = {}
_order: list[str] = []
_cancel_events: dict[str, threading.Event] = {}
_lock = threading.Lock()
_changed = threading.Condition(_lock)


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def _prune_old_locked() -> None:
    if len(_order) <= MAX_DRAFTS:
        return
    kept: list[str] = []
    to_remove = len(_order) - MAX_DRAFTS
    for did in reversed(_order):
        d = _drafts.get(did)
        if to_remove > 0 and d is not None and d.status in TERMINAL:
            _drafts.pop(did, None)
            _cancel_events.pop(did, None)
            to_remove -= 1
        else:
            kept.append(did)
    _order[:] = list(reversed(kept))


def new_draft(request_id: str, client: str) -> Draft:
    """Створити чернетку зі статусом `queued` і зареєструвати її."""
    draft = Draft(
        draft_id=uuid.uuid4().hex[:8],
        request_id=request_id,
        client=client,
        created_at=_now(),
        updated_at=_now(),
    )
    with _lock:
        _drafts[draft.draft_id] = draft
        _order.insert(0, draft.draft_id)
        _cancel_events[draft.draft_id] = threading.Event()
        _prune_old_locked()
    return draft


def get(draft_id: str) -> Draft | None:
    with _lock:
        return _drafts.get(draft_id)


def list_drafts(limit: int = 50) -> list[Draft]:
    """Чернетки, нові першими."""
    with _lock:
        return [_drafts[i] for i in _order[:limit] if i in _drafts]


def _append_event_locked(draft: Draft, event: str, data: dict | None = None) -> None:
    draft.events.append({"id": len(draft.events) + 1, "event": event, "data": data or {}})
    draft.updated_at = _now()
    _changed.notify_all()


def emit(draft: Draft, event: str, data: dict | None = None) -> None:
    """Додати подію до журналу чернетки й розбудити підписників."""
    with _changed:
        _append_event_locked(draft, event, data)


def subscribe(draft_id: str, since: int = 0, heartbeat: float = 15.0) -> Iterator[dict | None]:
    """Віддавати події чернетки, починаючи з номера `since + 1`."""
    while True:
        with _changed:
            draft = _drafts.get(draft_id)
            if draft is None:
                return
            pending = draft.events[since:]
            if not pending:
                if draft.status in TERMINAL:
                    return
                _changed.wait(timeout=heartbeat)
                pending = draft.events[since:]
        if not pending:
            yield None
            continue
        for event in pending:
            yield event
        since += len(pending)


def _mark_cancelled_locked(draft: Draft) -> None:
    draft.status = "cancelled"
    if not any(ev["event"] == "cancelled" for ev in draft.events):
        _append_event_locked(draft, "cancelled", {})
    else:
        draft.updated_at = _now()
        _changed.notify_all()


def _run_job(draft: Draft, sample: dict, cancel_event: threading.Event) -> None:
    started = perf_counter()
    first_token_at: list[float | None] = [None]

    with _changed:
        if cancel_event.is_set() or draft.status == "cancelled":
            _mark_cancelled_locked(draft)
            return
        draft.status = "running"
        _append_event_locked(draft, "status", {"status": "running", "detail": "підготовка запиту…"})

    def on_status(info: dict) -> None:
        with _changed:
            if cancel_event.is_set() or draft.status in TERMINAL:
                return
            if "attempt" in info and info["attempt"] is not None:
                draft.attempts = int(info["attempt"])
            if "provider" in info and info["provider"]:
                draft.provider = info["provider"]
            if "model" in info and info["model"]:
                draft.model = info["model"]
            if "fallback" in info:
                draft.fallback = bool(info["fallback"])
            payload = dict(info)
            payload["status"] = "running"
            _append_event_locked(draft, "status", payload)

    def on_delta(chunk_text: str) -> None:
        with _changed:
            if cancel_event.is_set() or draft.status in TERMINAL:
                return
            if first_token_at[0] is None:
                first_token_at[0] = round(perf_counter() - started, 3)
            draft.text += chunk_text
            _append_event_locked(draft, "delta", {"text": chunk_text})

    try:
        request = drafting.build_request(sample)
        result = gateway.generate(
            request,
            on_delta=on_delta,
            on_status=on_status,
            is_cancelled=cancel_event.is_set,
        )
        warnings = drafting.check(result.text, sample)
        total_sec = round(perf_counter() - started, 3)
        ft = first_token_at[0] if first_token_at[0] is not None else result.first_token_elapsed
        elapsed: dict[str, float] = {"total": total_sec}
        if ft is not None:
            elapsed["first_token"] = round(ft, 3)

        with _changed:
            if cancel_event.is_set() or draft.status == "cancelled":
                _mark_cancelled_locked(draft)
                return
            draft.status = "done"
            draft.text = result.text
            draft.provider = result.provider
            draft.model = result.model
            draft.attempts = result.attempts
            draft.fallback = result.fallback
            draft.usage = result.usage
            draft.elapsed = elapsed
            draft.warnings = warnings
            _append_event_locked(
                draft,
                "done",
                {
                    "text": result.text,
                    "provider": result.provider,
                    "model": result.model,
                    "usage": result.usage,
                    "elapsed": elapsed,
                    "attempts": result.attempts,
                    "fallback": result.fallback,
                    "warnings": warnings,
                },
            )
    except ProviderError as err:
        total_sec = round(perf_counter() - started, 3)
        with _changed:
            if err.kind == "cancelled" or cancel_event.is_set() or draft.status == "cancelled":
                _mark_cancelled_locked(draft)
                return
            draft.status = "failed"
            draft.elapsed = {"total": total_sec}
            draft.error = {
                "kind": err.kind,
                "message": err.message,
                "retryable": err.retryable,
            }
            _append_event_locked(draft, "error", dict(draft.error))
    except Exception:  # noqa: BLE001
        logger.exception("Unhandled error in draft job %s", draft.draft_id)
        total_sec = round(perf_counter() - started, 3)
        with _changed:
            if cancel_event.is_set() or draft.status == "cancelled":
                _mark_cancelled_locked(draft)
                return
            draft.status = "failed"
            draft.elapsed = {"total": total_sec}
            draft.error = {
                "kind": "unknown",
                "message": "Внутрішня помилка під час генерації чернетки.",
                "retryable": False,
            }
            _append_event_locked(draft, "error", dict(draft.error))


def start(sample: dict, client: str) -> Draft:
    """Створити чернетку для звернення `sample` і запустити генерацію у фоні."""
    draft = new_draft(request_id=sample["id"], client=client)
    with _lock:
        cancel_event = _cancel_events.get(draft.draft_id)
        if cancel_event is None:
            cancel_event = threading.Event()
            _cancel_events[draft.draft_id] = cancel_event

    worker = threading.Thread(
        target=_run_job,
        args=(draft, sample, cancel_event),
        name=f"draft-{draft.draft_id}",
        daemon=True,
    )
    worker.start()
    return draft


def cancel(draft_id: str) -> Draft:
    """Попросити фонову роботу зупинитися."""
    with _changed:
        draft = _drafts.get(draft_id)
        if draft is None:
            raise DraftNotFoundError(draft_id)
        if draft.status in TERMINAL:
            raise DraftAlreadyFinishedError(draft.status)
        cancel_event = _cancel_events.get(draft_id)
        if cancel_event is not None:
            cancel_event.set()
        _mark_cancelled_locked(draft)
        return draft