"""Заготовка з ПР10. Замініть цей файл своїм `pr10/app/providers/mock.py`.

Що перевірити в ПР11: підставний провайдер має повертати правдоподібний
`usage` (наприклад, за кількістю слів у запиті й відповіді), інакше
вартість, бюджет і порівняння з кешем не перевірити без ключа. За
замовчуванням він рахується за цінами справжнього (`MOCK_BILLABLE=1`).

Нижче — заготовка ПР10 без змін.

Підставний провайдер: поводиться як справжній, але без мережі й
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
import time
from typing import Iterator

from dotenv import load_dotenv

from .base import Chunk, ProviderError, Request, Result
from .. import samples

load_dotenv()

FIRST_DELAY_MS = int(os.getenv("MOCK_FIRST_DELAY_MS", "600"))
DELAY_MS = int(os.getenv("MOCK_DELAY_MS", "40"))
FAILURE_RATE = float(os.getenv("MOCK_FAILURE_RATE", "0"))
FAILURE_KIND = os.getenv("MOCK_FAILURE_KIND", "unavailable")


class MockProvider:
    """Провайдер без моделі: канонічні тексти, затримки, збої на вимогу."""

    name = "mock"
    model = "mock-1"

    @staticmethod
    def _reply(request: Request) -> str:
        request_id = request.metadata.get("request_id")
        sample = samples.get(str(request_id)) if request_id else None
        if sample and sample.get("reply_example"):
            return sample["reply_example"]
        return "Добрий день! Дякуємо за звернення. Ми перевіримо надану інформацію та повернемося до вас."

    @staticmethod
    def _usage(request: Request, text: str) -> dict:
        prompt_text = " ".join(str(message.get("content", "")) for message in request.messages)
        prompt_tokens = max(1, round(len(prompt_text.split()) * 1.35))
        completion_tokens = max(1, round(len(text.split()) * 1.25))
        return {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens}

    @staticmethod
    def _failure(request: Request) -> str | None:
        forced = request.metadata.get("mock_failure_kind")
        if forced:
            return str(forced)
        if FAILURE_RATE > 0 and random.random() < FAILURE_RATE:
            return FAILURE_KIND
        return None

    @staticmethod
    def _raise_failure(kind: str) -> None:
        if kind == "timeout":
            time.sleep(max(FIRST_DELAY_MS / 1000, 0.1))
            raise ProviderError("timeout", "Не вдалося дочекатися відповіді провайдера.", retryable=True)
        if kind == "rate_limit":
            raise ProviderError("rate_limit", "Провайдер тимчасово обмежив кількість запитів.",
                                retryable=True, retry_after=0.1)
        if kind == "auth":
            raise ProviderError("auth", "Провайдер відхилив облікові дані.", retryable=False)
        if kind == "bad_request":
            raise ProviderError("bad_request", "Провайдер не прийняв запит.", retryable=False)
        if kind == "mid_stream":
            return
        raise ProviderError("unavailable", "Підставний провайдер тимчасово недоступний.", retryable=True)

    def complete(self, request: Request) -> Result:
        """Повернути відповідь цілком — після тих самих затримок і з
        тими самими збоями, що й у `stream`."""
        started = time.perf_counter()
        time.sleep(max(0, FIRST_DELAY_MS / 1000))
        failure = self._failure(request)
        if failure and failure != "mid_stream":
            self._raise_failure(failure)
        text = self._reply(request)
        if failure == "mid_stream":
            raise ProviderError("unavailable", "Потік відповіді перервався.", retryable=True)
        return Result(text=text, provider=self.name, model=self.model, usage=self._usage(request, text),
                      finish_reason="stop", elapsed=time.perf_counter() - started)

    def stream(self, request: Request) -> Iterator[Chunk]:
        """Віддавати текст фрагментами з затримкою `DELAY_MS` між ними."""
        time.sleep(max(0, FIRST_DELAY_MS / 1000))
        failure = self._failure(request)
        if failure and failure not in {"mid_stream"}:
            self._raise_failure(failure)
        text = self._reply(request)
        words = text.split(" ")
        split_at = max(1, len(words) // 2)
        chunks = [" ".join(words[:split_at]), " ".join(words[split_at:])]
        for index, part in enumerate(chunks):
            if index:
                time.sleep(max(0, DELAY_MS / 1000))
            if part:
                yield Chunk(text=part + (" " if index == 0 else ""))
            if failure == "mid_stream" and index == 0:
                raise ProviderError("unavailable", "Потік відповіді перервався.", retryable=True)
        yield Chunk(text="", usage=self._usage(request, text), finish_reason="stop")
