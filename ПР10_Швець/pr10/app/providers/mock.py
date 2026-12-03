"""Підставний провайдер: поводиться як справжній, але без мережі й
ключа — і збоїть тоді, коли ви просите.

Навіщо він потрібен:

* застосунок запускається й демонструється без ключа і без доступу до
  провайдера — у поїзді, на захисті, в автоматичних тестах;
* збої відтворюються на вимогу. Дочекатися справжнього 429 чи обриву
  посеред streaming можна довго; тут вони стаються за налаштуванням;
* безкоштовний ліміт ключа не витрачається на перевірку кнопок.

Поводитися він має так само, як справжній: ті самі `Result`, `Chunk`,
`ProviderError`; фрагменти — із затримкою, а не всі одразу, інакше
сторінка не покаже, як виглядає streaming. Текст відповіді не мусить
бути розумним — досить правдоподібного: у `samples/requests.json` для
кожного звернення є `reply_example`, а яке саме звернення зараз
обробляється, видно з `Request.metadata`.

Клас нижче — заготовка. Рішення з розділу 2 практичної роботи:

* звідки текст: `reply_example` за `metadata["request_id"]`, щось
  складене з останнього повідомлення користувача чи сталий рядок — і
  що робити, коли звернення невідоме;
* як відтворити кожен вид збою з `MOCK_FAILURE_KIND`: `timeout` —
  мовчати довше за таймаут чи одразу підняти `ProviderError("timeout")`?
  Перше чесніше, бо перевіряє ваш таймаут, а не лише обробку помилки;
  `rate_limit` — з яким `retry_after`; `mid_stream` — обрив після
  кількох фрагментів, коли частину тексту вже показано;
* випадковість: `MOCK_FAILURE_RATE=0.3` дає різні прогони — зручно для
  демонстрації, незручно для тестів. Чи потрібен спосіб зробити збій
  детермінованим (наприклад, через `metadata`);
* чи має підставний провайдер поважати скасування: якщо споживач
  перестав читати фрагменти, затримки мають припинитися.

Значення нижче читаються з `.env`; їхній зміст описано в
`.env.example`.
"""
import os
import random
from time import perf_counter, sleep
from typing import Iterator

from dotenv import load_dotenv

from .. import samples
from .base import Chunk, ProviderError, Request, Result

load_dotenv()

FIRST_DELAY_MS = int(os.getenv("MOCK_FIRST_DELAY_MS", "600"))
DELAY_MS = int(os.getenv("MOCK_DELAY_MS", "40"))
FAILURE_RATE = float(os.getenv("MOCK_FAILURE_RATE", "0"))
FAILURE_KIND = os.getenv("MOCK_FAILURE_KIND", "unavailable")


class MockProvider:
    """Провайдер без моделі: канонічні тексти, затримки, збої на вимогу."""

    name = "mock"
    model = "mock-1"

    def __init__(self, timeout: float = 20.0, idle_timeout: float | None = None) -> None:
        self.timeout = timeout
        self.idle_timeout = idle_timeout

    def _sleep_cancellable(self, seconds: float, is_cancelled) -> None:
        if seconds <= 0:
            return
        deadline = perf_counter() + seconds
        while True:
            if is_cancelled and is_cancelled():
                raise ProviderError(
                    kind="cancelled",
                    message="Генерацію скасовано.",
                    retryable=False,
                    detail="mock cancelled during sleep",
                )
            rem = deadline - perf_counter()
            if rem <= 0:
                break
            sleep(min(0.05, rem))

    def _pick_text(self, request: Request) -> str:
        req_id = request.metadata.get("request_id")
        if req_id:
            sample = samples.get(req_id)
            if sample and sample.get("reply_example"):
                return sample["reply_example"]
        return (
            "Добрий день! Ми перевірили ваше звернення за наявними даними замовлення "
            "та зафіксували необхідну інформацію. Якщо потрібні додаткові деталі, "
            "будь ласка, повідомте нам. З повагою, служба підтримки «Сузірʼя»."
        )

    def _should_fail(self, request: Request) -> tuple[bool, str]:
        if "mock_failure_kind" in request.metadata:
            kind = str(request.metadata["mock_failure_kind"])
            rate = float(request.metadata.get("mock_failure_rate", 1.0))
        elif request.metadata.get("is_fallback"):
            return False, "none"
        else:
            kind = os.getenv("MOCK_FAILURE_KIND", FAILURE_KIND)
            rate = float(os.getenv("MOCK_FAILURE_RATE", str(FAILURE_RATE)))
        if rate <= 0:
            return False, kind
        if rate >= 1.0:
            return True, kind
        return random.random() < rate, kind

    def _raise_failure(self, kind: str, is_cancelled) -> None:
        if kind == "timeout":
            self._sleep_cancellable(self.timeout + 1.0, is_cancelled)
            raise ProviderError(
                kind="timeout",
                message="Підставний провайдер не відповів вчасно.",
                retryable=True,
                detail="mock timeout",
            )
        if kind == "rate_limit":
            raise ProviderError(
                kind="rate_limit",
                message="Підставний провайдер перевантажений (імітація 429).",
                retryable=True,
                retry_after=1.5,
                detail="mock rate_limit (retry_after=1.5)",
            )
        if kind == "auth":
            raise ProviderError(
                kind="auth",
                message="Помилка авторизації підставного провайдера.",
                retryable=False,
                detail="mock auth failure",
            )
        raise ProviderError(
            kind="unavailable",
            message="Підставний провайдер тимчасово недоступний.",
            retryable=True,
            detail=f"mock {kind}",
        )

    def _chunk_text(self, text: str) -> list[str]:
        words = text.split(" ")
        chunks: list[str] = []
        step = 3
        for idx in range(0, len(words), step):
            part = " ".join(words[idx : idx + step])
            if idx + step < len(words):
                part += " "
            chunks.append(part)
        return chunks

    def complete(self, request: Request) -> Result:
        """Повернути відповідь цілком після тих самих затримок і з можливими збоями."""
        started = perf_counter()
        parts: list[str] = []
        usage = None
        finish_reason = None
        for ch in self.stream(request):
            parts.append(ch.text)
            if ch.usage is not None:
                usage = ch.usage
            if ch.finish_reason is not None:
                finish_reason = ch.finish_reason
        return Result(
            text="".join(parts),
            provider=self.name,
            model=self.model,
            usage=usage,
            finish_reason=finish_reason,
            elapsed=round(perf_counter() - started, 3),
        )

    def stream(self, request: Request) -> Iterator[Chunk]:
        """Віддавати текст фрагментами із затримкою `MOCK_DELAY_MS` між ними."""
        is_cancelled = request.metadata.get("is_cancelled")
        first_delay = int(os.getenv("MOCK_FIRST_DELAY_MS", str(FIRST_DELAY_MS))) / 1000.0
        step_delay = int(os.getenv("MOCK_DELAY_MS", str(DELAY_MS))) / 1000.0

        fail, kind = self._should_fail(request)
        if fail and kind != "mid_stream":
            if kind != "timeout":
                self._sleep_cancellable(min(first_delay, 0.3), is_cancelled)
            self._raise_failure(kind, is_cancelled)

        text = self._pick_text(request)
        chunks = self._chunk_text(text)

        if self.timeout and first_delay > self.timeout:
            self._sleep_cancellable(self.timeout, is_cancelled)
            raise ProviderError(
                kind="timeout",
                message="Модель не відповіла в межах таймауту спроби.",
                retryable=True,
                detail=f"mock first_delay={first_delay:.2f}s > timeout={self.timeout:.2f}s",
            )
        self._sleep_cancellable(first_delay, is_cancelled)

        cut_at = max(1, len(chunks) // 3) if (fail and kind == "mid_stream") else None
        for idx, piece in enumerate(chunks):
            if is_cancelled and is_cancelled():
                raise ProviderError(
                    kind="cancelled",
                    message="Генерацію скасовано.",
                    retryable=False,
                    detail="mock cancelled mid-stream",
                )
            if cut_at is not None and idx >= cut_at:
                raise ProviderError(
                    kind="unavailable",
                    message="Обрив зʼєднання посеред передачі відповіді.",
                    retryable=True,
                    detail="mock mid_stream interruption",
                )

            is_last = idx == len(chunks) - 1
            usage = (
                {
                    "prompt_tokens": 180,
                    "completion_tokens": max(20, len(text) // 4),
                    "total_tokens": 180 + max(20, len(text) // 4),
                }
                if is_last
                else None
            )
            yield Chunk(
                text=piece,
                usage=usage,
                finish_reason="stop" if is_last else None,
            )
            if not is_last:
                if self.idle_timeout and step_delay > self.idle_timeout:
                    self._sleep_cancellable(self.idle_timeout, is_cancelled)
                    raise ProviderError(
                        kind="timeout",
                        message="Перевищено таймаут бездіяльності під час потокової відповіді.",
                        retryable=True,
                        detail=f"mock step_delay={step_delay:.2f}s > idle_timeout={self.idle_timeout:.2f}s",
                    )
                self._sleep_cancellable(step_delay, is_cancelled)