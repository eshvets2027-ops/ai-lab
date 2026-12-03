"""Контракт відповіді помічника: що саме модель має повернути і як це
перевіряється.

Окремий модуль навмисно. Схема — це домовленість між моделлю і рештою
застосунку, і вона не залежить від провайдера: змінивши модель або спосіб
виклику, схему ви не змінюєте. Веб-рівень і сторінка працюють лише з тим,
що пройшло перевірку тут.

Що потрібно решті застосунку від відповіді (розділ 2 практичної роботи):

* текст відповіді для клієнта;
* тема звернення з фіксованого переліку — за нею звернення передається
  потрібному відділу;
* чи відповідь ґрунтується на правилах, чи правила про це мовчать;
* чи потрібне уточнення;
* чи передати розмову оператору;
* номер замовлення, якщо клієнт його назвав (формат — у `context.md`).

Як назвати поля, які з них обовʼязкові, які з переліком значень, які
можуть бути порожніми — ваше рішення. Як і те, чим описати схему: JSON
Schema вручну (перевірка — пакет `jsonschema`) або pydantic-модель, з
якої схема генерується (перевірка — та сама модель).

Сторінка каркаса бере текст для клієнта з поля `reply`, а решту полів
показує як картку звернення. Назвете інакше — змініть сторінку.
"""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class AssistantResponse(BaseModel):
    """Дані, які помічник повертає після обробки звернення."""

    model_config = ConfigDict(extra="forbid")

    reply: str = Field(min_length=1)
    topic: Literal[
        "delivery",
        "payment",
        "return",
        "order",
        "product",
        "other"
    ]
    based_on_rules: bool
    needs_clarification: bool
    handoff: bool
    order_number: str | None = Field(
        default=None,
        pattern=r"^[0-9]{6}$"
    )


def output_schema() -> dict:
    """Повернути JSON Schema відповіді."""

    return AssistantResponse.model_json_schema()


def validate(raw: str) -> dict:
    """Перевірити JSON і повернути словник із правильними полями."""

    try:
        response = AssistantResponse.model_validate_json(raw)
        return response.model_dump()

    except ValidationError as error:
        raise ValueError(
            "Відповідь моделі не відповідає схемі: " + str(error)
        )

    except Exception as error:
        raise ValueError(
            "Не вдалося прочитати JSON-відповідь моделі: " + str(error)
        )
