"""Заготовка з ПР10. Замініть цей файл своїм
`pr10/app/providers/openai_compat.py`.

Що перевірити в ПР11: `usage`. Для вартості потрібні токени на вході й
на виході, а в режимі streaming SDK віддає їх лише в останньому
фрагменті й лише з `stream_options={"include_usage": True}` — і не
кожен провайдер це підтримує (скрипт перевірки середовища покаже).
Якщо `usage` в потоці немає, `Chunk.usage` лишається `None`, і вартість
оцінює шлюз через `costs.estimate` за текстом. Кешовані провайдером
вхідні токени — у `usage.prompt_tokens_details.cached_tokens`, якщо є;
передайте їх далі як є. Журнал у провайдері не потрібен: його веде
шлюз.

Нижче — заготовка ПР10 без змін.

Справжній провайдер: OpenAI-сумісний API — той самий, що в ПР3–ПР9.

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

from typing import Iterator

import openai
from openai import OpenAI

from .base import Chunk, ProviderError, Request, Result


def _usage_dict(usage) -> dict | None:
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        return usage.model_dump(exclude_none=True)
    if isinstance(usage, dict):
        return usage
    return {key: value for key, value in vars(usage).items() if value is not None and not key.startswith("_")}


def _provider_error(exc: Exception) -> ProviderError:
    if isinstance(exc, (openai.APITimeoutError, TimeoutError)):
        return ProviderError("timeout", "Не вдалося дочекатися відповіді провайдера.", retryable=True)
    if isinstance(exc, openai.RateLimitError):
        retry_after = None
        try:
            retry_after = float(exc.response.headers.get("retry-after"))
        except (AttributeError, TypeError, ValueError):
            pass
        return ProviderError("rate_limit", "Провайдер тимчасово обмежив кількість запитів.",
                             retryable=True, retry_after=retry_after)
    if isinstance(exc, openai.AuthenticationError):
        return ProviderError("auth", "Провайдер відхилив облікові дані.", retryable=False)
    if isinstance(exc, openai.BadRequestError):
        return ProviderError("bad_request", "Провайдер не прийняв формат запиту.", retryable=False)
    if isinstance(exc, (openai.APIConnectionError, openai.InternalServerError)):
        return ProviderError("unavailable", "Провайдер тимчасово недоступний.", retryable=True)
    if isinstance(exc, openai.APIStatusError):
        status = getattr(exc, "status_code", 0)
        if status >= 500:
            return ProviderError("unavailable", "Провайдер тимчасово недоступний.", retryable=True)
        return ProviderError("unknown", f"Провайдер повернув помилку HTTP {status}.", retryable=False)
    return ProviderError("unknown", "Не вдалося обробити відповідь провайдера.", retryable=False,
                         detail=type(exc).__name__)


class OpenAICompatProvider:
    """Провайдер поверх OpenAI-сумісного API."""

    name = "openai"

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)

    def _kwargs(self, request: Request) -> dict:
        return {
            "model": request.model or self.model,
            "messages": request.messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }

    def complete(self, request: Request) -> Result:
        """Отримати відповідь цілком."""
        try:
            response = self._client.chat.completions.create(**self._kwargs(request))
            choice = response.choices[0]
            return Result(
                text=choice.message.content or "",
                provider=self.name,
                model=response.model or request.model or self.model,
                usage=_usage_dict(response.usage),
                finish_reason=choice.finish_reason,
            )
        except Exception as exc:  # SDK exceptions are translated at the boundary.
            raise _provider_error(exc) from None

    def stream(self, request: Request) -> Iterator[Chunk]:
        """Віддавати фрагменти відповіді в міру надходження."""
        stream = None
        try:
            stream = self._client.chat.completions.create(
                **self._kwargs(request),
                stream=True,
                stream_options={"include_usage": True},
            )
            for chunk in stream:
                choices = getattr(chunk, "choices", None) or []
                text = ""
                finish_reason = None
                if choices:
                    delta = getattr(choices[0], "delta", None)
                    text = getattr(delta, "content", None) or ""
                    finish_reason = getattr(choices[0], "finish_reason", None)
                usage = _usage_dict(getattr(chunk, "usage", None))
                yield Chunk(text=text, usage=usage, finish_reason=finish_reason)
        except ProviderError:
            raise
        except Exception as exc:
            raise _provider_error(exc) from None
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()
