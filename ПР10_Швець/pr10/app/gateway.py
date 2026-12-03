"""Шлюз до моделі: єдиний шлях, яким застосунок звертається до
провайдера.

Решта застосунку не викликає провайдерів напряму. Вона каже шлюзу
«згенеруй» — і отримує або результат, або контрольовану помилку. Між
цими двома подіями шлюз робить те, що не повинен робити ані провайдер,
ані веб-рівень, ані фонова задача:

* обирає провайдера за конфігурацією (`LLM_PROVIDER`) і запасний
  варіант (`LLM_FALLBACK`);
* тримає таймаути: на спробу, на бездіяльність у streaming, на весь
  запит разом зі спробами;
* повторює спроби — лише ті збої, які має сенс повторювати, з
  наростаючою паузою й випадковою часткою, не більше `MAX_ATTEMPTS`
  і не довше за `TOTAL_TIMEOUT`;
* обмежує кількість одночасних звертань до провайдера на весь
  застосунок (`MAX_CONCURRENT`);
* перериває роботу, коли той, хто просив, передумав;
* повідомляє, що відбувається: яка спроба, який провайдер, чи це
  запасний варіант — щоб сторінка могла це показати.

Шлюз не знає, що саме генерується (чернетка відповіді чи щось інше) і
звідки прийшов запит (сторінка, тест, скрипт). Він знає лише
`providers.base`.

Функції нижче — заготовки. Рішення з розділу 2 практичної роботи:

* три таймаути — на спробу, на бездіяльність, на весь запит. Який
  ловить що, і що стається, коли спливає кожен із них посеред
  streaming, коли частину тексту вже віддано;
* які `kind` повторювати, а які ні; що робити з `retry_after` від
  провайдера, якщо він більший за ваш бюджет часу;
* чи повторювати спробу після того, як перший фрагмент уже віддано
  споживачеві. Якщо так — як сказати йому «починаємо спочатку»;
* коли вмикати запасний варіант: після всіх спроб, після першої, одразу
  на певних видах збою? Що з результату має сказати, що він запасний;
* що означає `MAX_CONCURRENT`, коли місця немає: чекати (скільки?) чи
  відмовляти одразу — і як це відрізняється від обмеження частоти для
  клієнтів у `app/limits.py`;
* як передавати фрагменти й стан назовні: зворотний виклик, генератор,
  черга? Як дізнаватися про скасування між фрагментами й між спробами;
* що потрапляє в підсумок для журналу: спроби, провайдер, модель, час
  до першого фрагмента, загальний час, токени.
"""


import logging
import os
import queue
import random
import threading
from dataclasses import replace
from time import perf_counter, sleep
from typing import Callable

from dotenv import load_dotenv

from .providers.base import Provider, ProviderError, Request, Result
from .providers.mock import MockProvider
from .providers.openai_compat import OpenAICompatProvider

load_dotenv()

logger = logging.getLogger("pr10.gateway")

PROVIDER = os.getenv("LLM_PROVIDER", "openai")
FALLBACK = os.getenv("LLM_FALLBACK", "none")

TIMEOUT = float(os.getenv("LLM_TIMEOUT", "20"))
IDLE_TIMEOUT = float(os.getenv("LLM_IDLE_TIMEOUT", "8"))
TOTAL_TIMEOUT = float(os.getenv("LLM_TOTAL_TIMEOUT", "45"))
MAX_ATTEMPTS = int(os.getenv("LLM_MAX_ATTEMPTS", "3"))
BACKOFF_BASE = float(os.getenv("LLM_BACKOFF_BASE", "0.5"))
BACKOFF_MAX = float(os.getenv("LLM_BACKOFF_MAX", "8"))
MAX_CONCURRENT = int(os.getenv("LLM_MAX_CONCURRENT", "2"))

# Параметри генерації — спільні для всіх провайдерів.
MODEL = os.getenv("LLM_MODEL")
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "600"))

_sem_lock = threading.Lock()
_semaphore: threading.BoundedSemaphore | None = None
_sem_limit: int | None = None


def _get_semaphore() -> threading.BoundedSemaphore:
    global _semaphore, _sem_limit
    limit = max(1, MAX_CONCURRENT)
    with _sem_lock:
        if _semaphore is None or _sem_limit != limit:
            _semaphore = threading.BoundedSemaphore(limit)
            _sem_limit = limit
        return _semaphore


def settings() -> dict:
    """Чинні налаштування шлюзу — для сторінки й журналу. Ключа тут немає."""
    return {
        "provider": PROVIDER,
        "fallback": FALLBACK,
        "model": MODEL,
        "timeout": TIMEOUT,
        "idle_timeout": IDLE_TIMEOUT,
        "total_timeout": TOTAL_TIMEOUT,
        "max_attempts": MAX_ATTEMPTS,
        "max_concurrent": MAX_CONCURRENT,
    }


def make_provider(name: str) -> Provider:
    """Зібрати провайдера за назвою: `openai`, `mock` або інша назва моделі."""
    normalized = (name or "").strip()
    if normalized == "mock":
        return MockProvider(timeout=TIMEOUT, idle_timeout=IDLE_TIMEOUT)

    base_url = os.getenv("LLM_BASE_URL", "")
    api_key = os.getenv("LLM_API_KEY", "")
    model = (MODEL or "") if normalized == "openai" else normalized
    return OpenAICompatProvider(
        base_url=base_url,
        api_key=api_key,
        model=model,
        timeout=TIMEOUT,
        idle_timeout=IDLE_TIMEOUT,
    )


def _sleep_cancellable(seconds: float, is_cancelled: Callable[[], bool], total_deadline: float) -> bool:
    """Пауза з опитуванням скасування. Повертає False, якщо скасовано."""
    if seconds <= 0:
        return not is_cancelled()
    end = min(total_deadline, perf_counter() + seconds)
    while True:
        if is_cancelled():
            return False
        rem = end - perf_counter()
        if rem <= 0:
            return True
        sleep(min(0.05, rem))


def _acquire_slot(
    sem: threading.BoundedSemaphore,
    total_deadline: float,
    is_cancelled: Callable[[], bool],
    on_status: Callable[[dict], None],
    attempt: int,
    provider_name: str,
    model_name: str | None,
    fallback: bool,
) -> None:
    if sem.acquire(blocking=False):
        return
    on_status(
        {
            "status": "running",
            "attempt": attempt,
            "provider": provider_name,
            "model": model_name,
            "fallback": fallback,
            "detail": "очікування вільного слота провайдера…",
        }
    )
    while True:
        if is_cancelled():
            raise ProviderError(
                kind="cancelled",
                message="Генерацію скасовано.",
                retryable=False,
                detail="cancelled while waiting for concurrency slot",
            )
        rem = total_deadline - perf_counter()
        if rem <= 0:
            raise ProviderError(
                kind="timeout",
                message="Вичерпано загальний час очікування в черзі до провайдера.",
                retryable=True,
                detail="total_timeout exceeded waiting for MAX_CONCURRENT slot",
            )
        if sem.acquire(timeout=min(0.1, rem)):
            return


class _AttemptFailed(Exception):
    def __init__(self, error: ProviderError, emitted_any: bool) -> None:
        super().__init__(error.message)
        self.error = error
        self.emitted_any = emitted_any


def _run_attempt(
    provider: Provider,
    request: Request,
    *,
    attempt_timeout: float,
    idle_timeout: float,
    total_deadline: float,
    started_at: float,
    on_delta: Callable[[str], None],
    is_cancelled: Callable[[], bool],
    use_complete: bool,
) -> tuple[Result, bool]:
    """Виконати одну спробу звернення до провайдера з контролем трьох таймаутів."""
    q: queue.Queue = queue.Queue()
    abort_event = threading.Event()

    def attempt_cancelled() -> bool:
        return abort_event.is_set() or is_cancelled()

    meta = dict(request.metadata)
    meta["is_cancelled"] = attempt_cancelled
    req = replace(request, metadata=meta)

    def worker() -> None:
        try:
            if use_complete:
                res = provider.complete(req)
                q.put(("result", res))
            else:
                for chunk in provider.stream(req):
                    if attempt_cancelled():
                        break
                    q.put(("chunk", chunk))
                q.put(("eof", None))
        except ProviderError as err:
            q.put(("err", err))
        except Exception as exc:  # noqa: BLE001
            q.put(
                (
                    "err",
                    ProviderError(
                        kind="unknown",
                        message="Непередбачена помилка провайдера.",
                        retryable=False,
                        detail=type(exc).__name__,
                    ),
                )
            )

    t = threading.Thread(target=worker, daemon=True)
    t.start()

    attempt_start = perf_counter()
    attempt_deadline = min(total_deadline, attempt_start + max(0.05, attempt_timeout))
    last_activity = attempt_start
    emitted_any = False
    first_token_elapsed: float | None = None
    parts: list[str] = []
    usage: dict | None = None
    finish_reason: str | None = None

    while True:
        if is_cancelled():
            abort_event.set()
            raise _AttemptFailed(
                ProviderError(kind="cancelled", message="Генерацію скасовано.", retryable=False),
                emitted_any,
            )

        now = perf_counter()
        if now >= total_deadline:
            abort_event.set()
            raise _AttemptFailed(
                ProviderError(
                    kind="timeout",
                    message="Вичерпано загальний бюджет часу на генерацію.",
                    retryable=True,
                    detail="total_timeout exceeded during attempt",
                ),
                emitted_any,
            )

        if now >= attempt_deadline:
            abort_event.set()
            raise _AttemptFailed(
                ProviderError(
                    kind="timeout",
                    message="Модель не відповіла в межах таймауту спроби.",
                    retryable=True,
                    detail=f"attempt timeout ({attempt_timeout:.1f}s)",
                ),
                emitted_any,
            )

        if not use_complete and (now - last_activity) >= idle_timeout:
            abort_event.set()
            raise _AttemptFailed(
                ProviderError(
                    kind="timeout",
                    message="Перевищено таймаут бездіяльності потоку відповіді.",
                    retryable=True,
                    detail=f"idle timeout ({idle_timeout:.1f}s)",
                ),
                emitted_any,
            )

        wait_until = min(total_deadline, attempt_deadline)
        if not use_complete:
            wait_until = min(wait_until, last_activity + idle_timeout)
        step = max(0.01, min(0.1, wait_until - now))

        try:
            kind, payload = q.get(timeout=step)
        except queue.Empty:
            continue

        if kind == "chunk":
            last_activity = perf_counter()
            if payload.usage is not None:
                usage = payload.usage
            if payload.finish_reason is not None:
                finish_reason = payload.finish_reason
            if payload.text:
                if first_token_elapsed is None:
                    first_token_elapsed = round(perf_counter() - started_at, 3)
                emitted_any = True
                parts.append(payload.text)
                if not is_cancelled():
                    on_delta(payload.text)
        elif kind == "result":
            res: Result = payload
            res.first_token_elapsed = res.first_token_elapsed or round(perf_counter() - started_at, 3)
            return res, emitted_any
        elif kind == "eof":
            text = "".join(parts).strip()
            if not text:
                raise _AttemptFailed(
                    ProviderError(
                        kind="unavailable",
                        message="Модель завершила потік без тексту.",
                        retryable=True,
                        detail="empty stream result",
                    ),
                    emitted_any,
                )
            return (
                Result(
                    text=text,
                    provider=provider.name,
                    model=getattr(provider, "model", None) or request.model or "",
                    usage=usage,
                    finish_reason=finish_reason,
                    elapsed=round(perf_counter() - started_at, 3),
                    first_token_elapsed=first_token_elapsed,
                ),
                emitted_any,
            )
        elif kind == "err":
            raise _AttemptFailed(payload, emitted_any)


def _compute_backoff(attempt: int, retry_after: float | None) -> float:
    exp_delay = min(BACKOFF_MAX, BACKOFF_BASE * (2 ** max(0, attempt - 1)))
    jitter = random.uniform(0.0, exp_delay * 0.25)
    delay = exp_delay + jitter
    if retry_after is not None:
        delay = max(delay, float(retry_after))
    return round(delay, 3)


def generate(
    request: Request,
    on_delta: Callable[[str], None],
    on_status: Callable[[dict], None],
    is_cancelled: Callable[[], bool],
) -> Result:
    """Згенерувати відповідь із повторами, таймаутами, слотами й запасним варіантом."""
    started_at = perf_counter()
    total_deadline = started_at + max(0.2, TOTAL_TIMEOUT)
    sem = _get_semaphore()

    primary_name = PROVIDER
    fallback_name = FALLBACK
    primary = make_provider(primary_name)
    primary_model = getattr(primary, "model", None) or request.model

    attempts_used = 0
    emitted_any = False
    last_error: ProviderError | None = None
    max_attempts = max(1, MAX_ATTEMPTS)
    req_id = request.metadata.get("request_id", "-")

    for attempt in range(1, max_attempts + 1):
        if is_cancelled():
            raise ProviderError(kind="cancelled", message="Генерацію скасовано.", retryable=False)

        remaining_total = total_deadline - perf_counter()
        if remaining_total <= 0.05:
            last_error = last_error or ProviderError(
                kind="timeout",
                message="Вичерпано загальний бюджет часу на генерацію.",
                retryable=True,
                detail="total_timeout reached before attempt",
            )
            break

        attempts_used += 1
        use_complete = emitted_any
        detail = (
            "повтор повної відповіді після обриву…"
            if use_complete
            else ("звернення до моделі…" if attempt == 1 else "повторна спроба…")
        )
        on_status(
            {
                "status": "running",
                "attempt": attempt,
                "provider": primary.name,
                "model": primary_model,
                "fallback": False,
                "detail": detail,
            }
        )

        attempt_timeout = min(TIMEOUT, remaining_total)
        acquired = False
        try:
            _acquire_slot(
                sem,
                total_deadline,
                is_cancelled,
                on_status,
                attempt,
                primary.name,
                primary_model,
                False,
            )
            acquired = True
            res, attempt_emitted = _run_attempt(
                primary,
                request,
                attempt_timeout=attempt_timeout,
                idle_timeout=min(IDLE_TIMEOUT, attempt_timeout),
                total_deadline=total_deadline,
                started_at=started_at,
                on_delta=on_delta,
                is_cancelled=is_cancelled,
                use_complete=use_complete,
            )
            res.attempts = attempts_used
            res.fallback = False
            res.elapsed = round(perf_counter() - started_at, 3)
            logger.info(
                "draft ok req=%s provider=%s model=%s attempts=%d fallback=False elapsed=%.2fs",
                req_id,
                res.provider,
                res.model,
                res.attempts,
                res.elapsed,
            )
            return res
        except ProviderError as err:
            if err.kind == "cancelled" or is_cancelled():
                raise ProviderError(kind="cancelled", message="Генерацію скасовано.", retryable=False) from err
            last_error = err
            break
        except _AttemptFailed as failure:
            err = failure.error
            emitted_any = emitted_any or failure.emitted_any
            if err.kind == "cancelled" or is_cancelled():
                raise ProviderError(kind="cancelled", message="Генерацію скасовано.", retryable=False) from err
            last_error = err
            logger.warning(
                "attempt failed req=%s provider=%s attempt=%d/%d kind=%s retryable=%s detail=%s",
                req_id,
                primary.name,
                attempt,
                max_attempts,
                err.kind,
                err.retryable,
                err.detail,
            )
        finally:
            if acquired:
                sem.release()

        if not last_error.retryable:
            break
        if attempt >= max_attempts:
            break

        delay = _compute_backoff(attempt, last_error.retry_after)
        remaining_after = total_deadline - perf_counter()
        if delay >= remaining_after - 0.1:
            logger.info(
                "budget too tight for backoff req=%s delay=%.2fs remaining=%.2fs",
                req_id,
                delay,
                remaining_after,
            )
            break

        on_status(
            {
                "status": "running",
                "attempt": attempt,
                "provider": primary.name,
                "model": primary_model,
                "fallback": False,
                "detail": f"пауза {delay:.1f} с перед спробою {attempt + 1} ({last_error.kind})…",
            }
        )
        if not _sleep_cancellable(delay, is_cancelled, total_deadline):
            raise ProviderError(kind="cancelled", message="Генерацію скасовано.", retryable=False)

    assert last_error is not None

    should_fallback = bool(fallback_name and fallback_name.lower() != "none")
    if should_fallback and fallback_name != "mock" and last_error.kind in ("auth", "bad_request"):
        should_fallback = False

    remaining_total = total_deadline - perf_counter()
    if should_fallback and remaining_total > 0.2 and not is_cancelled():
        fb_provider = make_provider(fallback_name)
        fb_model = getattr(fb_provider, "model", None) or fallback_name
        fb_meta = dict(request.metadata)
        fb_meta["is_fallback"] = True
        fb_request = replace(
            request,
            model=None if fallback_name == "mock" else fb_model,
            metadata=fb_meta,
        )
        attempts_used += 1
        on_status(
            {
                "status": "running",
                "attempt": attempts_used,
                "provider": fb_provider.name,
                "model": fb_model,
                "fallback": True,
                "detail": "основний провайдер не впорався — запасний варіант…",
            }
        )
        acquired = False
        try:
            _acquire_slot(
                sem,
                total_deadline,
                is_cancelled,
                on_status,
                attempts_used,
                fb_provider.name,
                fb_model,
                True,
            )
            acquired = True
            fb_timeout = min(TIMEOUT, total_deadline - perf_counter())
            res, _ = _run_attempt(
                fb_provider,
                fb_request,
                attempt_timeout=fb_timeout,
                idle_timeout=min(IDLE_TIMEOUT, fb_timeout),
                total_deadline=total_deadline,
                started_at=started_at,
                on_delta=on_delta,
                is_cancelled=is_cancelled,
                use_complete=emitted_any,
            )
            res.attempts = attempts_used
            res.fallback = True
            res.elapsed = round(perf_counter() - started_at, 3)
            logger.info(
                "draft fallback ok req=%s provider=%s model=%s attempts=%d elapsed=%.2fs",
                req_id,
                res.provider,
                res.model,
                res.attempts,
                res.elapsed,
            )
            return res
        except ProviderError as fb_err:
            if fb_err.kind == "cancelled" or is_cancelled():
                raise ProviderError(kind="cancelled", message="Генерацію скасовано.", retryable=False) from fb_err
            last_error = fb_err
        except _AttemptFailed as failure:
            if failure.error.kind == "cancelled" or is_cancelled():
                raise ProviderError(
                    kind="cancelled", message="Генерацію скасовано.", retryable=False
                ) from failure.error
            logger.warning(
                "fallback failed req=%s provider=%s kind=%s detail=%s",
                req_id,
                fb_provider.name,
                failure.error.kind,
                failure.error.detail,
            )
            last_error = failure.error
        finally:
            if acquired:
                sem.release()

    logger.error(
        "draft failed req=%s kind=%s retryable=%s attempts=%d",
        req_id,
        last_error.kind,
        last_error.retryable,
        attempts_used,
    )
    raise last_error