"""Заготовка з ПР8. Замініть цей файл цілком своїм `pr8/app/assistant.py`.

У ПР9 це **агентний підхід**, з яким порівнюється workflow: модель
сама обирає інструменти й порядок, код перевіряє кожен виклик і
обмежує кількість звертань. Змінювати його для порівняння не потрібно —
порівнюється саме те, що ви здали в ПР8. Звернення клієнта агент
отримує як питання.

Нижче — заготовка ПР8 без змін.

Цикл помічника: від питання клієнта до відповіді, спертої на дані
магазину.

Єдине місце, яке знає послідовність: спитати модель з описами
інструментів (`llm.chat`), виконати виклики, які вона запропонувала
(`tools.call`), повернути їй результати і спитати ще раз — доки вона не
відповість текстом або доки не вичерпано обмеження. Учасники одне про
одного не знають: модель — про сервіс магазину, інструменти — про API
моделі, веб-рівень — ні про що з цього.

Функція `answer` — заготовка. Рішення з розділу 2 практичної роботи:

* скільки разів можна повернутися до моделі і що робити, коли ліміт
  вичерпано, а відповіді текстом так і немає;
* що робити, якщо модель запропонувала кілька викликів одразу: виконати
  всі, частину, жодного? Чи залежить це від того, що саме вони роблять?
* як звʼязати результат із викликом, до якого він належить;
* що потрапляє в журнал викликів (`ToolTrace`) і що з нього показувати
  на сторінці;
* що рахувати окремо: час моделі й час інструментів — це різні витрати.
"""


import json
import os
from dataclasses import dataclass, field
from time import perf_counter
from dotenv import load_dotenv
from . import llm, tools

load_dotenv()

MAX_ROUNDS = int(os.getenv("TOOL_MAX_ROUNDS", "3"))


@dataclass
class ToolTrace:
    """Запис про один виклик інструмента для журналу і сторінки."""

    round: int
    name: str
    arguments: str
    status: str
    reason: str | None = None
    result: dict | list | str | None = None
    elapsed: float | None = None


@dataclass
class Answer:
    """Підсумкова відповідь помічника та метадані виконання."""

    text: str
    calls: list[ToolTrace] = field(default_factory=list)
    rounds: int = 0
    stopped: str = "answer"
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict | None = None


def answer(question: str, customer_id: str) -> Answer:
    """Відповісти клієнтові, за потреби виконуючи виклики інструментів у межах MAX_ROUNDS."""
    ctx = tools.Context(customer_id=customer_id)
    tool_specs = tools.specs()
    messages = llm.build_messages(question)
    calls: list[ToolTrace] = []
    model_elapsed = 0.0
    tools_elapsed = 0.0
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    model_name: str | None = None

    max_rounds = max(1, MAX_ROUNDS)
    for round_num in range(1, max_rounds + 1):
        step = llm.chat(messages, tool_specs, tool_choice="auto")
        model_name = step["model"]
        model_elapsed += step["elapsed"]
        for key in total_usage:
            total_usage[key] += step["usage"].get(key, 0)

        tool_calls = step["tool_calls"]
        if not tool_calls:
            text = step["content"] or "Не вдалося сформувати текстову відповідь."
            return Answer(
                text=text,
                calls=calls,
                rounds=round_num,
                stopped="answer",
                model=model_name,
                elapsed={
                    "model": round(model_elapsed, 3),
                    "tools": round(tools_elapsed, 4),
                },
                usage=total_usage,
            )

        messages.append(step["message"])
        for tc in tool_calls:
            started = perf_counter()
            tool_result = tools.call(tc["name"], tc["arguments"], ctx)
            call_elapsed = round(perf_counter() - started, 4)
            tools_elapsed += call_elapsed

            calls.append(
                ToolTrace(
                    round=round_num,
                    name=tc["name"],
                    arguments=tc["arguments"],
                    status=tool_result.status,
                    reason=tool_result.reason,
                    result=tool_result.content,
                    elapsed=call_elapsed,
                )
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": json.dumps(tool_result.content, ensure_ascii=False),
                }
            )

    return Answer(
        text=(
            "Вичерпано ліміт звертань до моделі, перш ніж вдалося сформувати "
            "остаточну відповідь. Перевірте виконані кроки в журналі або уточніть питання."
        ),
        calls=calls,
        rounds=max_rounds,
        stopped="limit",
        model=model_name,
        elapsed={
            "model": round(model_elapsed, 3),
            "tools": round(tools_elapsed, 4),
        },
        usage=total_usage,
    )