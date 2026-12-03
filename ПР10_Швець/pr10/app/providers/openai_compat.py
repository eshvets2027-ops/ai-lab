"""Справжній провайдер: OpenAI-сумісний API — той самий, що в ПР3–ПР9.

Єдиний модуль застосунку, який імпортує SDK `openai`. Його справа —
перетворити наш `Request` на виклик API, а відповідь і збої API — на
`Result`, `Chunk` і `ProviderError` з `base.py`. Що робити зі збоєм —
повторити, зачекати, перейти на запасний варіант — тут не вирішується:
це справа шлюзу.

Клас нижче — заготовка. Рішення з розділу 2 практичної роботи:

* який виняток SDK у який `kind` перетворюється і який із них
  `retryable`: `APITimeoutError`, `RateLimitError` (429),
  `APIConnectionError`, `InternalServerError` (5xx),
  `AuthenticationError` (401), `BadRequestError` (400). Де взяти
  `Retry-After`, якщо провайдер його надіслав;
* таймаут: SDK приймає його при створенні клієнта і на окремий виклик
  (`with_options`). Що передавати — `LLM_TIMEOUT` на спробу чи щось
  інше — і хто рахує таймаут бездіяльності в streaming: SDK такого не
  вміє, це робиться у споживача фрагментів;
* `max_retries` SDK за замовчуванням не нульовий — SDK сам мовчки
  повторює деякі запити. Залишити це йому чи вимкнути й повторювати у
  шлюзі, де видно спроби, бюджет і запасний варіант;
* streaming: `stream=True` віддає обʼєкт, по якому йдуть фрагментами
  (`choices[0].delta.content`). Як закрити його, якщо споживач
  перестав читати (скасування, таймаут бездіяльності), і чи приходить
  `usage` в останньому фрагменті (`stream_options`), а якщо ні —
  що записати;
* що з відповіді потрапляє в `detail` для журналу, а що — у `message`
  для людини. Ключ і повний текст запиту — ні туди, ні туди.

Обробку збоїв із ПР3–ПР9 перенесіть сюди — але тепер вона не підіймає
власний `LLMError`, а зводить усе до `ProviderError`.
"""


from time import perf_counter
from typing import Iterator

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    OpenAI,
    RateLimitError,
)

from .base import Chunk, ProviderError, Request, Result


def _parse_retry_after(exc: APIStatusError) -> float | None:
    response = getattr(exc, "response", None)
    if response is None:
        return None
    raw = response.headers.get("Retry-After") or response.headers.get("retry-after")
    if not raw:
        return None
    try:
        val = float(raw.strip())
        return val if val >= 0 else None
    except ValueError:
        return None


def _extract_usage(usage_obj) -> dict | None:
    if usage_obj is None:
        return None
    prompt_t = getattr(usage_obj, "prompt_tokens", 0) or 0
    compl_t = getattr(usage_obj, "completion_tokens", 0) or 0
    total_t = getattr(usage_obj, "total_tokens", 0) or (prompt_t + compl_t)
    return {
        "prompt_tokens": prompt_t,
        "completion_tokens": compl_t,
        "total_tokens": total_t,
    }


def _map_error(exc: Exception) -> ProviderError:
    if isinstance(exc, AuthenticationError):
        return ProviderError(
            kind="auth",
            message="Помилка авторизації API моделі. Перевірте ключ доступу.",
            retryable=False,
            detail="AuthenticationError (401/403)",
        )
    if isinstance(exc, BadRequestError):
        return ProviderError(
            kind="bad_request",
            message="Провайдер відхилив запит (некоректні параметри або назва моделі).",
            retryable=False,
            detail=f"BadRequestError: {getattr(exc, 'message', str(exc))}",
        )
    if isinstance(exc, RateLimitError):
        retry_after = _parse_retry_after(exc)
        return ProviderError(
            kind="rate_limit",
            message="Провайдер тимчасово обмежив частоту запитів (429).",
            retryable=True,
            retry_after=retry_after,
            detail=f"RateLimitError (retry_after={retry_after})",
        )
    if isinstance(exc, APITimeoutError):
        return ProviderError(
            kind="timeout",
            message="Модель не відповіла в межах відведеного часу.",
            retryable=True,
            detail="APITimeoutError",
        )
    if isinstance(exc, APIConnectionError):
        return ProviderError(
            kind="unavailable",
            message="Не вдалося зʼєднатися із сервісом моделі.",
            retryable=True,
            detail=f"APIConnectionError: {type(exc).__name__}",
        )
    if isinstance(exc, APIStatusError):
        code = getattr(exc, "status_code", 500)
        retry_after = _parse_retry_after(exc)
        if code in {401, 403}:
            return ProviderError(
                kind="auth",
                message="Помилка авторизації API моделі. Перевірте ключ доступу.",
                retryable=False,
                detail=f"HTTP {code}",
            )
        if code == 429:
            return ProviderError(
                kind="rate_limit",
                message="Провайдер тимчасово обмежив частоту запитів (429).",
                retryable=True,
                retry_after=retry_after,
                detail="HTTP 429",
            )
        if code in {408, 500, 502, 503, 504} or code >= 500:
            return ProviderError(
                kind="unavailable",
                message=f"Сервіс моделі тимчасово недоступний (HTTP {code}).",
                retryable=True,
                retry_after=retry_after,
                detail=f"HTTP {code}",
            )
        return ProviderError(
            kind="bad_request",
            message=f"Сервіс моделі відхилив запит (HTTP {code}).",
            retryable=False,
            detail=f"HTTP {code}",
        )
    if isinstance(exc, httpx.TimeoutException):
        return ProviderError(
            kind="timeout",
            message="Перевищено час очікування відповіді моделі.",
            retryable=True,
            detail=type(exc).__name__,
        )
    if isinstance(exc, httpx.HTTPError):
        return ProviderError(
            kind="unavailable",
            message="Помилка мережевого зʼєднання з провайдером.",
            retryable=True,
            detail=type(exc).__name__,
        )
    return ProviderError(
        kind="unknown",
        message="Непередбачена помилка звернення до моделі.",
        retryable=False,
        detail=f"{type(exc).__name__}",
    )


class OpenAICompatProvider:
    """Провайдер поверх OpenAI-сумісного API."""

    name = "openai"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float,
        idle_timeout: float | None = None,
    ) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.idle_timeout = idle_timeout
        read_timeout = min(timeout, idle_timeout) if idle_timeout else timeout
        self._client = (
            OpenAI(
                base_url=base_url,
                api_key=api_key,
                timeout=httpx.Timeout(timeout, connect=min(10.0, timeout), read=read_timeout),
                max_retries=0,
            )
            if (base_url and api_key and model)
            else None
        )

    def _ensure_ready(self) -> OpenAI:
        if not self.api_key:
            raise ProviderError(
                kind="auth",
                message="Не задано LLM_API_KEY у файлі .env.",
                retryable=False,
                detail="missing LLM_API_KEY",
            )
        if not self.base_url:
            raise ProviderError(
                kind="bad_request",
                message="Не задано LLM_BASE_URL у файлі .env.",
                retryable=False,
                detail="missing LLM_BASE_URL",
            )
        if not self.model:
            raise ProviderError(
                kind="bad_request",
                message="Не задано LLM_MODEL у файлі .env.",
                retryable=False,
                detail="missing LLM_MODEL",
            )
        assert self._client is not None
        return self._client

    def complete(self, request: Request) -> Result:
        """Отримати відповідь цілком."""
        client = self._ensure_ready()
        target_model = request.model or self.model
        started = perf_counter()
        try:
            resp = client.with_options(timeout=self.timeout).chat.completions.create(
                model=target_model,
                messages=request.messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )
        except Exception as exc:
            raise _map_error(exc) from exc

        elapsed = round(perf_counter() - started, 3)
        if not resp.choices:
            raise ProviderError(
                kind="unavailable",
                message="Модель не повернула жодного варіанта відповіді.",
                retryable=True,
                detail="empty choices",
            )
        choice = resp.choices[0]
        msg = choice.message
        if getattr(msg, "refusal", None):
            raise ProviderError(
                kind="bad_request",
                message="Модель відмовилася відповідати на цей запит.",
                retryable=False,
                detail="model refusal",
            )
        return Result(
            text=(msg.content or "").strip(),
            provider=self.name,
            model=resp.model or target_model,
            usage=_extract_usage(getattr(resp, "usage", None)),
            finish_reason=choice.finish_reason,
            elapsed=elapsed,
        )

    def stream(self, request: Request) -> Iterator[Chunk]:
        """Віддавати фрагменти відповіді в міру надходження із закриттям потоку."""
        client = self._ensure_ready()
        target_model = request.model or self.model
        kwargs: dict = {
            "model": target_model,
            "messages": request.messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        stream_resp = None
        try:
            try:
                stream_resp = client.chat.completions.create(**kwargs)
            except BadRequestError:
                kwargs.pop("stream_options", None)
                stream_resp = client.chat.completions.create(**kwargs)

            for event in stream_resp:
                usage = _extract_usage(getattr(event, "usage", None))
                choices = getattr(event, "choices", None) or []
                if not choices:
                    if usage is not None:
                        yield Chunk(text="", usage=usage)
                    continue
                choice = choices[0]
                delta = getattr(choice, "delta", None)
                text = (getattr(delta, "content", None) or "") if delta else ""
                finish_reason = getattr(choice, "finish_reason", None)
                if text or usage is not None or finish_reason is not None:
                    yield Chunk(text=text, usage=usage, finish_reason=finish_reason)
        except ProviderError:
            raise
        except Exception as exc:
            raise _map_error(exc) from exc
        finally:
            if stream_resp is not None and hasattr(stream_resp, "close"):
                try:
                    stream_resp.close()
                except Exception:
                    pass