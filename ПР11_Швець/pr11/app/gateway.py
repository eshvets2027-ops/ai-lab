"""Заготовка з ПР10. Замініть цей файл своїм `pr10/app/gateway.py` і
допишіть те, що перелічено нижче.

Що додати в ПР11:

* журнал: запис на кожну спробу — початок і кінець — та підсумок на
  запит. Поля: ідентифікатори запиту й чернетки (з `Request.metadata`),
  клієнт, спроба, провайдер, модель, яка відповіла, версія prompt, час
  очікування в черзі одночасності, час до першого фрагмента, тривалість,
  статус або вид збою, запасний варіант, токени, вартість, кеш. Рівень:
  `INFO` для штатного, `WARNING` для повтору й запасного варіанту,
  `ERROR` для остаточного збою. Без тексту повідомлень і без ключа;
* кеш: перед першою спробою — `cache.get(cache.make_key(...))`.
  Влучання — результат із `cached=True` без звертання до провайдера,
  але фрагменти споживачеві все одно віддаються (одним шматком чи
  кількома — ваше рішення). Промах — після вдалої генерації
  `cache.put`. Прапорець `fresh` у `metadata` оминає читання кешу
  (а запис?). Запасний варіант і підставний провайдер — кешувати чи ні;
* бюджет: `budget.check()` перед звертанням до провайдера — не перед
  кешем. Вичерпано — `ProviderError(kind="budget", retryable=False)` з
  повідомленням для людини й часом відновлення, без повторів.
  `budget.record(cost)` після кожного платного звертання — включно зі
  спробами, що завершилися збоєм після того, як токени вже витрачено;
* вартість: `costs.estimate(usage, ...)` після кожного звертання → у
  `Result.cost`, `Result.cost_estimated` і в журнал; `usage` зі
  streaming — див. провайдера.

Шлюз і далі не знає, як влаштовані журнал, кеш, бюджет і ціни: він
викликає `cache.get/put`, `budget.check/record`, `costs.estimate` і
`logging` — і все.

Нижче — заготовка ПР10 без змін.

Шлюз до моделі: єдиний шлях, яким застосунок звертається до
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

import os
import json
import logging
import queue
import random
import threading
import time
from typing import Callable

from dotenv import load_dotenv

from . import budget, cache, costs
from .providers.base import Chunk, Provider, ProviderError, Request, Result
from .telemetry import request_id_var

load_dotenv()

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
BASE_URL = os.getenv("LLM_BASE_URL", "")
API_KEY = os.getenv("LLM_API_KEY", "")
_log = logging.getLogger("app.gateway")
_semaphore = threading.BoundedSemaphore(max(1, MAX_CONCURRENT))
_RETRYABLE = {"timeout", "rate_limit", "unavailable"}


def settings() -> dict:
    """Чинні налаштування шлюзу — для сторінки й журналу. Ключа тут
    немає і бути не може."""
    return {
        "provider": PROVIDER,
        "fallback": FALLBACK,
        "model": "mock-1" if PROVIDER == "mock" else MODEL,
        "timeout": TIMEOUT,
        "idle_timeout": IDLE_TIMEOUT,
        "total_timeout": TOTAL_TIMEOUT,
        "max_attempts": MAX_ATTEMPTS,
        "max_concurrent": MAX_CONCURRENT,
    }


def make_provider(name: str) -> Provider:
    """Зібрати провайдера за назвою: `openai` — з налаштувань доступу в
    `.env`, `mock` — підставний. Інша назва — та сама адреса й ключ, але
    інша модель (для запасного варіанту)."""
    if name == "mock":
        from .providers.mock import MockProvider
        return MockProvider()
    if name in {"openai", "openai_compat"} or name:
        if not API_KEY:
            raise ProviderError("auth", "Не налаштовано ключ доступу до провайдера.", retryable=False)
        from .providers.openai_compat import OpenAICompatProvider
        model = MODEL if name in {"openai", "openai_compat"} else name
        if not BASE_URL:
            raise ProviderError("bad_request", "Не задано адресу LLM_BASE_URL.", retryable=False)
        return OpenAICompatProvider(BASE_URL, API_KEY, model or "", TIMEOUT)
    raise ProviderError("bad_request", f"Невідомий провайдер: {name}", retryable=False)


def _log_fields(request: Request, **fields) -> dict:
    metadata = request.metadata or {}
    return {
        "request_id": metadata.get("trace_id") or request_id_var.get(),
        "order_id": metadata.get("request_id"),
        "draft_id": metadata.get("draft_id"),
        "client": metadata.get("client"),
        "prompt_version": metadata.get("prompt_version"),
        **fields,
    }


def _stream_attempt(provider: Provider, request: Request, on_delta: Callable[[str], None],
                    is_cancelled: Callable[[], bool], deadline: float) -> tuple[str, dict | None, str | None, float | None]:
    """Споживати sync-генератор із межами очікування на кожен фрагмент."""
    events: queue.Queue = queue.Queue(maxsize=16)
    stopped = threading.Event()
    started = time.perf_counter()

    def send(item) -> bool:
        while not stopped.is_set():
            try:
                events.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def worker() -> None:
        iterator = None
        try:
            iterator = provider.stream(request)
            for chunk in iterator:
                if stopped.is_set():
                    break
                if not send(("chunk", chunk)):
                    break
            send(("end", None))
        except Exception as exc:  # Provider boundary should translate this; keep the gateway defensive.
            send(("error", exc))
        finally:
            close = getattr(iterator, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    threading.Thread(target=worker, name="llm-stream", daemon=True).start()
    text_parts: list[str] = []
    usage = None
    finish_reason = None
    first_token = None
    last_activity = time.perf_counter()
    try:
        while True:
            if is_cancelled():
                raise ProviderError("cancelled", "Генерацію скасовано.", retryable=False)
            now = time.perf_counter()
            remaining = deadline - now
            idle_remaining = IDLE_TIMEOUT - (now - last_activity)
            if remaining <= 0 or idle_remaining <= 0:
                raise ProviderError("timeout", "Перевищено час очікування відповіді.", retryable=True)
            try:
                kind, value = events.get(timeout=min(remaining, idle_remaining, 0.25))
            except queue.Empty:
                continue
            last_activity = time.perf_counter()
            if kind == "end":
                break
            if kind == "error":
                if isinstance(value, ProviderError):
                    raise value
                raise ProviderError("unknown", "Під час читання потоку сталася помилка.",
                                    retryable=False, detail=type(value).__name__) from None
            chunk: Chunk = value
            if chunk.usage:
                usage = chunk.usage
            if chunk.finish_reason:
                finish_reason = chunk.finish_reason
            if chunk.text:
                if first_token is None:
                    first_token = time.perf_counter() - started
                text_parts.append(chunk.text)
                on_delta(chunk.text)
        return "".join(text_parts), usage, finish_reason, first_token
    finally:
        stopped.set()


def _expected_cost(request: Request, provider_name: str) -> float:
    prompt = json.dumps(request.messages, ensure_ascii=False)
    return costs.upper_bound(prompt, request.max_tokens, provider=provider_name)


def _make_cached_result(result: Result) -> Result:
    return Result(
        text=result.text,
        provider=result.provider,
        model=result.model,
        usage=result.usage,
        finish_reason=result.finish_reason,
        elapsed=0.0,
        cost=0.0,
        cost_estimated=False,
        cached=True,
    )


def generate(request: Request, on_delta: Callable[[str], None],
             on_status: Callable[[dict], None], is_cancelled: Callable[[], bool]) -> Result:
    """Згенерувати відповідь, дотримуючись таймаутів, спроб, обмеження
    одночасності й запасного варіанту.

    `on_delta` отримує кожен фрагмент тексту, `on_status` — зміни стану
    (наприклад, `{"attempt": 2, "provider": "openai"}` або
    `{"fallback": True}`), `is_cancelled` опитується між фрагментами й
    між спробами. Сигнатура — відправна точка: якщо вам зручніше
    генератор чи черга, змініть і її, і `app/jobs.py`.

    Повертає `Result` або підіймає `ProviderError` — уже остаточний,
    після всіх спроб і запасного варіанту. Інших винятків назовні не
    виходить.
    """
    started = time.perf_counter()
    deadline = started + max(0.1, TOTAL_TIMEOUT)
    metadata = request.metadata
    http_request_id = metadata.get("trace_id") or request_id_var.get()
    prompt_version = str(metadata.get("prompt_version") or "unknown")
    request.metadata.setdefault("provider", PROVIDER)
    request.metadata.setdefault("model", "mock-1" if PROVIDER == "mock" else request.model or MODEL)
    key = cache.make_key(request, prompt_version)
    fresh = bool(metadata.get("fresh"))

    if fresh:
        cache.bypass()
        _log.info("cache.lookup", extra=_log_fields(request, cache_status="bypassed", cache_key=key))
    else:
        cached = cache.get(key)
        if cached is not None:
            _log.info("cache.lookup", extra=_log_fields(request, cache_status="hit", cache_key=key))
            on_status({"cached": True, "provider": cached.provider, "model": cached.model})
            if cached.text:
                on_delta(cached.text)
            _log.info("llm.result", extra=_log_fields(
                request, status="cached", provider=cached.provider, model=cached.model,
                attempts=0, cached=True, cost=0.0, cost_estimated=False, cache_key=key,
                duration_ms=round((time.perf_counter() - started) * 1000, 1),
            ))
            return _make_cached_result(cached)
        _log.info("cache.lookup", extra=_log_fields(request, cache_status="miss", cache_key=key))

    provider_name = PROVIDER
    fallback_name = FALLBACK
    target_specs = [(provider_name, False, MAX_ATTEMPTS)]
    if fallback_name and fallback_name.lower() != "none":
        target_specs.append((fallback_name, True, 1))

    all_attempts = 0
    fallback_used = False
    delivered_overall = False
    last_error: ProviderError | None = None
    first_token_total = None
    queue_wait_total = 0.0
    for target_index, (target, is_fallback, max_tries) in enumerate(target_specs):
        if is_fallback:
            if last_error is None or last_error.kind not in _RETRYABLE or delivered_overall:
                break
            fallback_used = True
            on_status({"fallback": True, "provider": target, "detail": "Перехід на запасний варіант"})
        try:
            provider = make_provider(target)
        except ProviderError as exc:
            last_error = exc
            break

        model = getattr(provider, "model", None) or request.model or (MODEL if target in {"openai", "openai_compat"} else target)
        for local_attempt in range(1, max(1, max_tries) + 1):
            if is_cancelled():
                raise ProviderError("cancelled", "Генерацію скасовано.", retryable=False)
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                last_error = ProviderError("timeout", "Перевищено загальний час очікування.", retryable=True)
                break
            queue_started = time.perf_counter()
            acquired = _semaphore.acquire(timeout=max(0.01, remaining))
            queue_wait = time.perf_counter() - queue_started
            queue_wait_total += queue_wait
            if not acquired:
                last_error = ProviderError("timeout", "Забагато одночасних запитів; час очікування вичерпано.",
                                           retryable=True)
                break
            reservation = None
            attempt_started = time.perf_counter()
            all_attempts += 1
            attempt_number = all_attempts
            on_status({
                "status": "running",
                "attempt": attempt_number,
                "provider": provider.name,
                "model": model,
                "fallback": is_fallback,
                "detail": "Підготовка звернення до моделі",
            })
            attempt_text = ""
            delivered_parts: list[str] = []
            usage = None
            first_token = None
            status = "failed"
            failure_kind = None
            attempt_cost = None
            estimated = False
            try:
                reservation = budget.check(_expected_cost(request, provider.name))
                on_status({"status": "running", "attempt": attempt_number, "provider": provider.name,
                           "model": model, "fallback": is_fallback, "detail": "Модель генерує відповідь"})
                def forward_delta(part: str) -> None:
                    nonlocal delivered_overall, first_token_total
                    delivered_overall = True
                    if first_token_total is None:
                        first_token_total = time.perf_counter() - started
                    delivered_parts.append(part)
                    on_delta(part)

                attempt_text, usage, finish_reason, first_token = _stream_attempt(
                    provider, request, forward_delta, is_cancelled, min(deadline, attempt_started + TIMEOUT)
                )
                if not attempt_text.strip():
                    raise ProviderError("unknown", "Провайдер повернув порожню відповідь.", retryable=False)
                attempt_cost, estimated = costs.estimate(
                    usage, provider=provider.name, model=model, text=attempt_text,
                    prompt_text=json.dumps(request.messages, ensure_ascii=False),
                )
                result = Result(
                    text=attempt_text,
                    provider=provider.name,
                    model=model,
                    usage=usage,
                    finish_reason=finish_reason or "stop",
                    elapsed=time.perf_counter() - attempt_started,
                    cost=attempt_cost,
                    cost_estimated=estimated,
                    cached=False,
                )
                budget.record(attempt_cost, reservation)
                reservation = None
                status = "success"
                result.elapsed = time.perf_counter() - started
                request.metadata["first_token_seconds"] = first_token_total or 0.0
                request.metadata["queue_wait_seconds"] = queue_wait_total
                result_cached_allowed = not fallback_used
                if result_cached_allowed:
                    try:
                        cache.put(key, result)
                    except OSError as exc:
                        _log.warning("cache.write_failed", extra=_log_fields(
                            request, cache_key=key, exception_type=type(exc).__name__,
                        ))
                attempt_fields = _log_fields(
                    request, provider=provider.name, model=model, attempt=attempt_number,
                    fallback=is_fallback, status=status, duration_ms=round((time.perf_counter() - attempt_started) * 1000, 1),
                    first_token_ms=round(first_token * 1000, 1) if first_token is not None else None,
                    queue_wait_ms=round(queue_wait * 1000, 1), usage=usage, cost=attempt_cost,
                    cost_estimated=estimated, cached=False, cache_key=key,
                )
                _log.info("llm.attempt", extra=attempt_fields)
                state = budget.status()
                if state["warning"]:
                    _log.warning("budget.warning", extra=_log_fields(
                        request, spent=state["spent"], limit=state["limit"], remaining=state["remaining"],
                        resets_at=state["resets_at"],
                    ))
                _log.info("llm.result", extra=_log_fields(
                    request, status="success", provider=result.provider, model=result.model,
                    attempts=all_attempts, fallback=fallback_used, cached=False,
                    cost=result.cost, cost_estimated=result.cost_estimated, usage=result.usage,
                    duration_ms=round(result.elapsed * 1000, 1), cache_key=key,
                ))
                return result
            except budget.BudgetExceeded as exc:
                failure_kind = "budget"
                last_error = ProviderError("budget", str(exc), retryable=False, detail=exc.resets_at)
                budget.release(reservation)
                reservation = None
            except ProviderError as exc:
                failure_kind = exc.kind
                last_error = exc
                if exc.kind == "cancelled":
                    budget.release(reservation)
                    reservation = None
                elif reservation:
                    # Once a request may have reached the provider, reserve the
                    # worst-case charge; this prevents retries exceeding the cap.
                    if exc.kind in {"auth", "bad_request"}:
                        budget.release(reservation)
                    else:
                        attempt_cost = _expected_cost(request, provider.name)
                        estimated = True
                        budget.record(attempt_cost, reservation)
                    reservation = None
            except Exception as exc:
                failure_kind = "unknown"
                last_error = ProviderError("unknown", "Під час генерації сталася внутрішня помилка.",
                                           retryable=False, detail=type(exc).__name__)
                if reservation:
                    budget.record(_expected_cost(request, provider.name), reservation)
                    attempt_cost = _expected_cost(request, provider.name)
                    estimated = True
                    reservation = None
            finally:
                if reservation:
                    budget.release(reservation)
                _semaphore.release()

            duration_ms = round((time.perf_counter() - attempt_started) * 1000, 1)
            retrying = bool(last_error and last_error.retryable and local_attempt < max_tries
                            and not delivered_parts and time.perf_counter() < deadline)
            fields = _log_fields(
                request, provider=provider.name, model=model, attempt=attempt_number,
                fallback=is_fallback, status="failed", failure_kind=failure_kind or "unknown",
                duration_ms=duration_ms, first_token_ms=round(first_token * 1000, 1) if first_token is not None else None,
                queue_wait_ms=round(queue_wait * 1000, 1), cost=attempt_cost,
                cost_estimated=estimated, cached=False, cache_key=key, retrying=retrying,
                detail=last_error.detail if last_error else None,
            )
            level = logging.WARNING if retrying or is_fallback else logging.ERROR
            _log.log(level, "llm.attempt", extra=fields)
            if last_error and last_error.kind == "cancelled":
                raise last_error
            if last_error and last_error.kind == "budget":
                _log.error("llm.result", extra=_log_fields(
                    request, status="failed", failure_kind="budget", attempts=all_attempts,
                    duration_ms=round((time.perf_counter() - started) * 1000, 1), cache_key=key,
                ))
                raise last_error
            if retrying:
                delay = min(BACKOFF_MAX, BACKOFF_BASE * (2 ** (local_attempt - 1)))
                if last_error and last_error.retry_after is not None:
                    delay = max(delay, min(BACKOFF_MAX, last_error.retry_after))
                delay *= random.uniform(0.8, 1.2)
                if time.perf_counter() + delay >= deadline:
                    break
                on_status({"status": "running", "attempt": attempt_number, "provider": provider.name,
                           "fallback": is_fallback, "detail": f"Повтор через {delay:.1f} с"})
                time.sleep(delay)
                continue
            # Do not replay a partially delivered response: the browser has
            # already seen those characters and cannot roll them back.
            break
        if is_fallback and last_error:
            break
        if target_index == 0 and last_error and last_error.kind not in _RETRYABLE:
            break

    if last_error is None:
        last_error = ProviderError("unknown", "Не вдалося згенерувати відповідь.", retryable=False)
    _log.error("llm.result", extra=_log_fields(
        request, status="failed", failure_kind=last_error.kind, attempts=all_attempts,
        fallback=fallback_used, duration_ms=round((time.perf_counter() - started) * 1000, 1),
        first_token_ms=round(first_token_total * 1000, 1) if first_token_total is not None else None,
        queue_wait_ms=round(queue_wait_total * 1000, 1), cache_key=key,
    ))
    raise last_error
