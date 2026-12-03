"""Контракт відповіді моделі: які поля вона має повернути й як це
перевіряється.

Окремий модуль, як у ПР4 і ПР6: схема — домовленість між моделлю та
рештою застосунку, і від провайдера вона не залежить. `app/rules.py` і
`app/extraction.py` працюють лише з тим, що пройшло перевірку тут.

Набір полів задано (розділ 2 практичної роботи):

* тип документа — рахунок на оплату чи інший документ;
* номер рахунку, дата, строк дії (якщо є);
* постачальник: назва, код (ЄДРПОУ або РНОКПП), IBAN;
* покупець: назва, код;
* позиції: найменування, одиниця, кількість, ціна, сума;
* разом без ПДВ, ПДВ, усього до сплати.

Рішення — ваші:

* як назвати поля й що з них обовʼязкове в схемі;
* у якому вигляді повертати дату, суму, IBAN — як надруковано чи
  нормалізовано, і хто нормалізує: модель чи ваш код;
* як модель позначає значення, якого в документі немає, і значення,
  яке є, але не читається, — і чи це одне й те саме;
* чи просити від моделі щось понад задані поля (упевненість, фрагмент
  тексту, з якого взято значення) — і чи буде кому цим скористатися.

Описати схему можна JSON Schema вручну або pydantic-моделлю.
"""

import json
import re
from datetime import date


class SchemaError(Exception):
    """Відповідь моделі не відповідає очікуваній схемі."""


def output_schema() -> dict:
    """Повертає JSON Schema для вилучених даних рахунку."""
    nullable_string = {"type": ["string", "null"]}
    nullable_number = {"type": ["number", "null"]}

    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "document_type": {
                "type": "string",
                "enum": ["invoice", "delivery_note", "other"],
            },
            "invoice_number": nullable_string,
            "date": nullable_string,
            "valid_until": nullable_string,
            "supplier": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "name": nullable_string,
                    "code": nullable_string,
                    "iban": nullable_string,
                },
                "required": ["name", "code", "iban"],
            },
            "buyer": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "name": nullable_string,
                    "code": nullable_string,
                },
                "required": ["name", "code"],
            },
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "name": nullable_string,
                        "unit": nullable_string,
                        "quantity": nullable_number,
                        "price": nullable_number,
                        "amount": nullable_number,
                    },
                    "required": ["name", "unit", "quantity", "price", "amount"],
                },
            },
            "total_without_vat": nullable_number,
            "vat": nullable_number,
            "total_due": nullable_number,
        },
        "required": [
            "document_type",
            "invoice_number",
            "date",
            "valid_until",
            "supplier",
            "buyer",
            "items",
            "total_without_vat",
            "vat",
            "total_due",
        ],
    }


def _check_string(value, field: str):
    if value is not None and not isinstance(value, str):
        raise SchemaError(f"Поле {field} повинно бути рядком або null.")


def _check_number(value, field: str):
    if value is not None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SchemaError(f"Поле {field} повинно бути числом або null.")
        if value < 0:
            raise SchemaError(f"Поле {field} не може бути відʼємним.")


def validate(raw: str) -> dict:
    """Розбирає JSON та перевіряє відповідність схемі."""
    if not isinstance(raw, str) or not raw.strip():
        raise SchemaError("Модель повернула порожню відповідь.")

    text = raw.strip()
    text = re.sub(r"^\`\`\`(?:json)?\s*", "", text)
    text = re.sub(r"\s*\`\`\`$", "", text)

    try:
        document = json.loads(text)
    except json.JSONDecodeError as error:
        raise SchemaError(f"Модель повернула некоректний JSON: {error}")

    if not isinstance(document, dict):
        raise SchemaError("Відповідь моделі повинна бути JSON-обʼєктом.")

    schema = output_schema()
    for field in schema["required"]:
        if field not in document:
            raise SchemaError(f"Відсутнє обовʼязкове поле: {field}.")

    unknown = set(document) - set(schema["properties"])
    if unknown:
        raise SchemaError("Невідомі поля: " + ", ".join(sorted(unknown)))

    if document["document_type"] not in ("invoice", "delivery_note", "other"):
        raise SchemaError("Невідомий тип документа.")

    for field in ("invoice_number", "date", "valid_until"):
        _check_string(document[field], field)
    for field in ("total_without_vat", "vat", "total_due"):
        _check_number(document[field], field)

    for group in ("supplier", "buyer"):
        value = document[group]
        if not isinstance(value, dict):
            raise SchemaError(f"Поле {group} повинно бути обʼєктом.")
        expected = {"name", "code", "iban"} if group == "supplier" else {"name", "code"}
        if set(value) != expected:
            raise SchemaError(f"Неправильна структура поля {group}.")
        for field, item in value.items():
            _check_string(item, f"{group}.{field}")

    if not isinstance(document["items"], list):
        raise SchemaError("Поле items повинно бути списком.")

    for idx, item in enumerate(document["items"]):
        if not isinstance(item, dict):
            raise SchemaError(f"Позиція {idx + 1} повинна бути обʼєктом.")
        if set(item) != {"name", "unit", "quantity", "price", "amount"}:
            raise SchemaError(f"Неправильна структура позиції {idx + 1}.")
        for field in ("name", "unit"):
            _check_string(item[field], f"items.{idx}.{field}")
        for field in ("quantity", "price", "amount"):
            _check_number(item[field], f"items.{idx}.{field}")

    for field in ("date", "valid_until"):
        value = document[field]
        if value is not None:
            try:
                date.fromisoformat(value)
            except ValueError:
                raise SchemaError(f"Поле {field} повинно мати формат YYYY-MM-DD.")

    return document
