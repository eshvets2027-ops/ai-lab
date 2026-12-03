"""Контракт провайдера: єдине, що решта застосунку знає про моделі.

Усе, що стосується конкретного API — назва SDK, формат повідомлень,
коди помилок, вигляд фрагментів у streaming — лишається в реалізаціях
(`openai_compat.py`, `mock.py`). Шлюз (`app/gateway.py`) працює лише
з тим, що описано тут, і тому може підставити будь-якого провайдера:
справжнього, підставного чи запасного.

Тут лише дані й сигнатури; поведінки немає. Склад полів — відправна
точка: додайте те, чого бракує вашим реалізаціям, але так, щоб шлюз і
далі не залежав від конкретного провайдера.
"""


from dataclasses import dataclass, field
from typing import Iterator, Protocol


@dataclass
class Request:
    """Що просимо згенерувати."""

    messages: list[dict]
    max_tokens: int
    temperature: float
    model: str | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    """Один фрагмент відповіді в режимі streaming."""

    text: str
    usage: dict | None = None
    finish_reason: str | None = None


@dataclass
class Result:
    """Підсумок одного вдалого звертання."""

    text: str
    provider: str
    model: str
    usage: dict | None = None
    finish_reason: str | None = None
    elapsed: float | None = None
    attempts: int = 1
    fallback: bool = False
    first_token_elapsed: float | None = None


class ProviderError(Exception):
    """Збій провайдера, зведений до виду, зрозумілого шлюзу."""

    def __init__(
        self,
        kind: str,
        message: str,
        *,
        retryable: bool = False,
        retry_after: float | None = None,
        detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.retryable = retryable
        self.retry_after = retry_after
        self.detail = detail


class Provider(Protocol):
    """Те, що вміє будь-який провайдер."""

    name: str

    def complete(self, request: Request) -> Result: ...

    def stream(self, request: Request) -> Iterator[Chunk]: ...