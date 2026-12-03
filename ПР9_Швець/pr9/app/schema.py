"""Контракт кроку розбору: що модель має витягти зі звернення клієнта
і як це перевіряється.

Окремий модуль, як у ПР4, ПР6 і ПР7: схема — домовленість між моделлю
та рештою workflow. Наступні кроки працюють лише з тим, що пройшло
перевірку тут, і не бачать сирого тексту відповіді моделі.

Що має дати розбір (розділ 2 практичної роботи): вид звернення —
повернення товару, скасування замовлення, питання про стан замовлення
або щось інше; номер замовлення, якщо клієнт його назвав; товар, як
клієнт його назвав; причину повернення.

Рішення — ваші:

* які поля й що з них обовʼязкове; як модель каже «номер не названо» і
  «не розумію, про що звернення» — і чи це одне й те саме;
* причина повернення: категорія сервісу (`not_suitable`, `defect`, …),
  слова клієнта чи обидва? Хто вирішує категорію — модель чи ваш код за
  словами клієнта? Згадайте q11 із ПР8;
* що робити зі зверненням, у якому дві дії, — схема це дозволяє чи ні;
* чи просити від моделі щось понад потрібне наступним крокам — і чи буде
  кому цим скористатися;
* що в цій схемі статичне, а що будується з даних: наприклад, вибір
  товару з позицій конкретного замовлення — це окремий крок із власною
  схемою, `enum` якої складається з результату інструмента.

Описати схему можна JSON Schema вручну або pydantic-моделлю.
"""


import json
import re
from jsonschema import ValidationError, validate as js_validate


class SchemaValidationError(ValueError):
    """Помилка структури або значень у відповіді моделі."""


ROUTES = ("return", "cancel", "status", "multi", "other")
RETURN_REASON_ENUM = ("not_suitable", "defect", "wrong_item", "damaged", "unspecified")


def request_schema() -> dict:
    """Повернути JSON Schema результату розбору звернення клієнта."""
    return {
        "type": "object",
        "properties": {
            "route": {
                "type": "string",
                "enum": list(ROUTES),
            },
            "order_id": {
                "type": ["string", "null"],
            },
            "item_query": {
                "type": ["string", "null"],
            },
            "quantity": {
                "type": ["integer", "null"],
            },
            "reason": {
                "type": "string",
                "enum": list(RETURN_REASON_ENUM),
            },
            "reason_text": {
                "type": ["string", "null"],
            },
        },
        "required": ["route", "order_id", "item_query", "quantity", "reason", "reason_text"],
        "additionalProperties": False,
    }


def _normalize_order_id(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned or cleaned.lower() in {"null", "none", "n/a", "невідомо", "не вказано"}:
        return None
    candidate = re.sub(r"[№#\s-]+", "", cleaned)
    if not candidate.isdigit():
        raise SchemaValidationError(
            f"Поле order_id має містити лише цифри або бути null, отримано: {value!r}."
        )
    return candidate


def _normalize_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned or cleaned.lower() in {"null", "none", "n/a"}:
        return None
    return cleaned


def validate(raw: str) -> dict:
    """Перевірити сиру відповідь моделі на кроці розбору й повернути нормалізовані дані."""
    if not isinstance(raw, str) or not raw.strip():
        raise SchemaValidationError("Відповідь моделі порожня.")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(f"Відповідь моделі не є коректним JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise SchemaValidationError("Відповідь моделі має бути JSON-обʼєктом.")

    try:
        js_validate(instance=data, schema=request_schema())
    except ValidationError as exc:
        raise SchemaValidationError(f"Невідповідність JSON Schema: {exc.message}") from exc

    order_id = _normalize_order_id(data["order_id"])
    item_query = _normalize_optional_text(data["item_query"])
    reason_text = _normalize_optional_text(data["reason_text"])

    quantity = data["quantity"]
    if quantity is not None and quantity < 1:
        raise SchemaValidationError(f"Кількість quantity має бути >= 1, отримано: {quantity}.")

    raw_reason = data["reason"]
    reason = None if raw_reason == "unspecified" else raw_reason
    if data["route"] != "return":
        reason = None

    return {
        "route": data["route"],
        "order_id": order_id,
        "item_query": item_query,
        "quantity": quantity,
        "reason": reason,
        "reason_text": reason_text,
    }


def item_selection_schema(skus: list[str]) -> dict:
    """Динамічна JSON Schema для вибору товару зі списку SKU конкретного замовлення."""
    return {
        "type": "object",
        "properties": {
            "sku": {
                "type": "string",
                "enum": [*skus, "unknown"],
            }
        },
        "required": ["sku"],
        "additionalProperties": False,
    }


def validate_item_selection(raw: str, skus: list[str]) -> str | None:
    """Перевірити відповідь вибору SKU; повертає обраний sku або None ('unknown')."""
    if not isinstance(raw, str) or not raw.strip():
        raise SchemaValidationError("Порожня відповідь моделі при виборі товару.")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(f"Некоректний JSON вибору товару: {exc}") from exc
    try:
        js_validate(instance=data, schema=item_selection_schema(skus))
    except ValidationError as exc:
        raise SchemaValidationError(f"Невідповідність схеми вибору товару: {exc.message}") from exc
    return None if data["sku"] == "unknown" else data["sku"]