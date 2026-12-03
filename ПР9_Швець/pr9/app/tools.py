"""Заготовка з ПР8. Замініть цей файл цілком своїм `pr8/app/tools.py`.

У ПР9 інструменти не змінюються: ті самі описи, та сама перевірка
(назва, JSON, схема, власник, дозволеність) і той самий відбір полів.
Змінюється лише те, хто їх викликає. Агент (`app/assistant.py`)
викликає їх, коли так вирішила модель; workflow (`app/workflow.py`) —
коли до цього дійшов його код. В обох випадках виклик іде через
`call` і повертає `ToolResult`, тож перевірка власника й відбір полів
працюють однаково для обох підходів.

Якщо workflow знадобиться операція, якої у вашому наборі інструментів
немає (наприклад, перелік уже створених заявок на повернення), додайте
її тут — з тією самою перевіркою, — а не викликайте сервіс напряму з
workflow.

Нижче — заготовка ПР8 без змін.

Інструменти помічника: що модель може попросити виконати і як це
перевіряється.

Єдине місце застосунку, яке знає і про модель, і про сервіс магазину
(`shop/service.py`). Тут описано інструменти для моделі, тут перевіряють
аргументи, які вона повернула, і тут викликають сервіс. Модуль моделі
(`app/llm.py`) не знає, які інструменти існують, а сервіс не знає, що
його викликає модель.

Набір можливостей помічника задано (розділ 2 практичної роботи):

* перелік замовлень клієнта і стан конкретного замовлення;
* пошук товарів у каталозі й картка товару;
* наявність товару на складі;
* вартість і строк доставки;
* заявка на повернення товару.

Скасування замовлення — на ваш розсуд, з обґрунтуванням. Адміністративні
операції сервісу моделі недоступні за жодних умов.

Функції нижче — заготовки. Рішення з розділу 2 практичної роботи:

* скільки інструментів і які саме: одна функція сервісу — один
  інструмент, чи інакше; як їх назвати й описати, щоб модель обирала
  правильно — і коли не обирала жодного;
* які параметри має кожен інструмент і як їх обмежити схемою: типи,
  переліки допустимих значень, формати, межі;
* звідки береться, хто клієнт: з аргументів, які заповнила модель, чи з
  контексту сеансу, який модель не бачить і не може змінити;
* що перевірити після схеми: чи існує замовлення, чиє воно, чи
  дозволена операція;
* що повертати моделі з результату сервісу: запис цілком чи лише
  потрібні поля — і чому;
* як повідомляти моделі про відмову й помилку так, щоб вона могла
  пояснити їх клієнтові, не вигадуючи.
"""



import json
from dataclasses import dataclass
from datetime import date
from jsonschema import ValidationError, validate
from shop import service


@dataclass
class Context:
    """Те, що відомо про сеанс незалежно від моделі."""

    customer_id: str


@dataclass
class ToolResult:
    """Підсумок одного виклику інструмента."""

    status: str  # "ok" | "rejected" | "error"
    content: dict | list | str | None = None
    reason: str | None = None
    arguments: dict | None = None


_TOOL_SCHEMAS: dict[str, dict] = {
    "list_orders": {
        "type": "object",
        "properties": {},
        "required": [],
    },
    "get_order": {
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "Номер замовлення, лише цифри без пробілів і знака № (наприклад, '10458').",
            }
        },
        "required": ["order_id"],
    },
    "search_products": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Пошуковий запит (назва, модель або ключові слова).",
            },
            "category": {
                "type": "string",
                "description": "Необовʼязкова категорія товару.",
            },
            "max_price": {
                "type": "number",
                "description": "Необовʼязкова максимальна ціна в грн.",
            },
            "limit": {
                "type": "integer",
                "description": "Кількість результатів від 1 до 50 (за замовчуванням 10).",
            },
        },
        "required": ["query"],
    },
    "get_product": {
        "type": "object",
        "properties": {
            "sku": {
                "type": "string",
                "description": "Артикул товару (наприклад, 'ALT-AX3').",
            }
        },
        "required": ["sku"],
    },
    "get_stock": {
        "type": "object",
        "properties": {
            "sku": {
                "type": "string",
                "description": "Артикул товару для перевірки наявності на складі.",
            }
        },
        "required": ["sku"],
    },
    "delivery_quote": {
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "Місто доставки українською (наприклад, 'Львів', 'Полтава').",
            },
            "method": {
                "type": "string",
                "enum": ["branch", "courier", "pickup"],
                "description": "Спосіб доставки: branch (у відділення), courier (курʼєром), pickup (самовивіз).",
            },
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "sku": {
                            "type": "string",
                            "description": "Артикул товару.",
                        },
                        "quantity": {
                            "type": "integer",
                            "description": "Кількість одиниць (ціле число >= 1).",
                        },
                    },
                    "required": ["sku", "quantity"],
                },
                "description": "Список товарів для розрахунку доставки.",
            },
        },
        "required": ["city", "method", "items"],
    },
    "create_return": {
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "Номер замовлення, лише цифри (наприклад, '10412').",
            },
            "sku": {
                "type": "string",
                "description": "Артикул товару із замовлення.",
            },
            "reason": {
                "type": "string",
                "enum": ["not_suitable", "defect", "wrong_item", "damaged"],
                "description": (
                    "Причина повернення зі слів клієнта: "
                    "not_suitable (не підійшов товар належної якості), "
                    "defect (виробничий дефект/несправність), "
                    "wrong_item (не той товар), damaged (пошкоджено при доставці)."
                ),
            },
            "quantity": {
                "type": "integer",
                "description": "Кількість одиниць для повернення (>= 1, за замовчуванням 1).",
            },
            "comment": {
                "type": "string",
                "description": "Короткий коментар клієнта (необовʼязково).",
            },
        },
        "required": ["order_id", "sku", "reason"],
    },
    "list_returns": {
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "Номер замовлення (лише цифри), для якого потрібно перевірити вже створені заявки на повернення.",
            }
        },
        "required": [],
    },
    "cancel_order": {
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "Номер замовлення, лише цифри (наприклад, '10463').",
            }
        },
        "required": ["order_id"],
    },
}

_TOOL_DESCRIPTIONS: dict[str, str] = {
    "list_orders": (
        "Повертає список замовлень поточного авторизованого клієнта "
        "(номер, дата, статус, сума, кількість товарів). Без параметрів."
    ),
    "get_order": (
        "Повертає деталі конкретного замовлення поточного клієнта: статус, "
        "позиції, спосіб і вартість доставки, трекінг-номер."
    ),
    "search_products": (
        "Шукає товари в каталозі магазину за словами в назві/описі, категорією або ціною. "
        "Повертає артикул (sku), назву, категорію і ціну."
    ),
    "get_product": (
        "Повертає картку товару за артикулом (sku): ціну, вагу, гарантію, "
        "чи підлягає товар поверненню належної якості та опис."
    ),
    "get_stock": (
        "Перевіряє залишок товару на складі за артикулом (sku) і очікувану дату поставки."
    ),
    "delivery_quote": (
        "Розраховує вартість і строк доставки набору товарів у задане місто України."
    ),
    "create_return": (
        "Створює заявку на повернення товару із замовлення поточного клієнта. "
        "Перевіряє правила повернення та гарантійні строки."
    ),
    "list_returns": (
        "Повертає вже створені заявки на повернення для замовлення поточного клієнта."
    ),
    "cancel_order": (
        "Скасовує замовлення поточного клієнта, якщо воно ще в статусі «Готується»."
    ),
}


def shop_today() -> date:
    """Поточна дата сервісу магазину (для перевірки строків у workflow)."""
    return service.today()


def specs() -> list[dict]:
    """Повернути описи інструментів у форматі, сумісному з Gemini OpenAI endpoint."""
    result = []
    for name, schema in _TOOL_SCHEMAS.items():
        fn: dict = {
            "name": name,
            "description": _TOOL_DESCRIPTIONS[name],
        }
        if schema.get("properties"):
            fn["parameters"] = schema
        result.append({"type": "function", "function": fn})
    return result


def _sanitize_order(order: dict) -> dict:
    """Віддати лише безпечні поля замовлення без службових приміток та платіжних реквізитів."""
    delivery = order.get("delivery") or {}
    payment = order.get("payment") or {}
    return {
        "order_id": order["order_id"],
        "created_at": order["created_at"],
        "status": order["status"],
        "status_label": order.get("status_label"),
        "total": order["total"],
        "items": [
            {
                "sku": item["sku"],
                "name": item["name"],
                "quantity": item["quantity"],
                "price": item["price"],
            }
            for item in order.get("items", [])
        ],
        "delivery": {
            "method": delivery.get("method"),
            "carrier": delivery.get("carrier"),
            "city": delivery.get("city"),
            "point": delivery.get("point"),
            "tracking": delivery.get("tracking"),
            "delivered_at": delivery.get("delivered_at"),
            "cost": delivery.get("cost"),
        },
        "paid": bool(payment.get("paid")),
    }


def _rejected(reason: str, message: str, arguments: dict | None = None) -> ToolResult:
    return ToolResult(
        status="rejected",
        content={"error": "rejected", "message": message},
        reason=reason,
        arguments=arguments,
    )


def call(name: str, raw_arguments: str, ctx: Context) -> ToolResult:
    """Перевірити виклик, виконати через shop.service та повернути ToolResult."""
    if name not in _TOOL_SCHEMAS:
        return _rejected(
            reason=f"невідомий або заборонений інструмент: {name}",
            message=f"Інструмент {name!r} недоступний.",
        )

    try:
        parsed = json.loads(raw_arguments) if raw_arguments and raw_arguments.strip() else {}
    except json.JSONDecodeError as exc:
        return _rejected(
            reason=f"некоректний JSON аргументів: {exc}",
            message="Аргументи виклику не є коректним JSON.",
        )

    if not isinstance(parsed, dict):
        return _rejected(
            reason="аргументи мають бути JSON-обʼєктом",
            message="Аргументи виклику мають бути JSON-обʼєктом.",
        )

    allowed_keys = set(_TOOL_SCHEMAS[name].get("properties", {}))
    extra_keys = set(parsed) - allowed_keys
    if extra_keys:
        return _rejected(
            reason=f"зайві параметри: {', '.join(sorted(extra_keys))}",
            message=f"Невідомі параметри для {name}: {', '.join(sorted(extra_keys))}.",
            arguments=parsed,
        )

    required_keys = set(_TOOL_SCHEMAS[name].get("required", []))
    cleaned = {
        k: v for k, v in parsed.items() if v is not None or k in required_keys
    }

    try:
        validate(instance=cleaned, schema=_TOOL_SCHEMAS[name])
    except ValidationError as exc:
        return _rejected(
            reason=f"помилка схеми: {exc.message}",
            message=f"Некоректні аргументи для {name}: {exc.message}",
            arguments=parsed,
        )

    try:
        if name == "list_orders":
            orders = service.list_orders(ctx.customer_id)
            return ToolResult(status="ok", content={"orders": orders}, arguments=parsed)

        if name == "get_order":
            order_id = cleaned["order_id"].strip()
            if not order_id.isdigit():
                return _rejected(
                    reason="некоректний формат номера замовлення",
                    message="Номер замовлення має містити лише цифри (наприклад, '10458').",
                    arguments=parsed,
                )
            order = service.get_order(order_id)
            if order["customer_id"] != ctx.customer_id:
                return _rejected(
                    reason="спроба доступу до чужого замовлення",
                    message="Це замовлення належить іншому клієнтові. Доступ заборонено.",
                    arguments=parsed,
                )
            return ToolResult(status="ok", content=_sanitize_order(order), arguments=parsed)

        if name == "search_products":
            limit = cleaned.get("limit", 10)
            if not (1 <= limit <= 50):
                return _rejected(
                    reason="limit поза межами 1..50",
                    message="Параметр limit має бути від 1 до 50.",
                    arguments=parsed,
                )
            max_price = cleaned.get("max_price")
            if max_price is not None and max_price < 0:
                return _rejected(
                    reason="відʼємна max_price",
                    message="Максимальна ціна не може бути відʼємною.",
                    arguments=parsed,
                )
            products = service.search_products(
                query=cleaned.get("query", ""),
                category=cleaned.get("category"),
                max_price=max_price,
                limit=limit,
            )
            return ToolResult(status="ok", content={"products": products}, arguments=parsed)

        if name == "get_product":
            sku = cleaned["sku"].strip()
            if not sku:
                return _rejected(reason="порожній sku", message="Потрібен артикул товару.", arguments=parsed)
            product = service.get_product(sku)
            return ToolResult(status="ok", content=product, arguments=parsed)

        if name == "get_stock":
            sku = cleaned["sku"].strip()
            if not sku:
                return _rejected(reason="порожній sku", message="Потрібен артикул товару.", arguments=parsed)
            stock = service.get_stock(sku)
            return ToolResult(status="ok", content=stock, arguments=parsed)

        if name == "delivery_quote":
            if not cleaned["items"]:
                return _rejected(reason="порожній список товарів", message="Вкажіть хоча б один товар.", arguments=parsed)
            for item in cleaned["items"]:
                if not item["sku"].strip() or item["quantity"] < 1:
                    return _rejected(
                        reason="некоректна позиція для доставки",
                        message="Кожна позиція має містити непорожній sku і quantity >= 1.",
                        arguments=parsed,
                    )
            quote = service.delivery_quote(
                city=cleaned["city"],
                method=cleaned["method"],
                items=cleaned["items"],
            )
            return ToolResult(status="ok", content=quote, arguments=parsed)

        if name == "list_returns":
            order_id = cleaned.get("order_id")
            if order_id is not None:
                order_id = order_id.strip()
                if not order_id.isdigit():
                    return _rejected(
                        reason="некоректний формат номера замовлення",
                        message="Номер замовлення має містити лише цифри.",
                        arguments=parsed,
                    )
                order = service.get_order(order_id)
                if order["customer_id"] != ctx.customer_id:
                    return _rejected(
                        reason="спроба доступу до повернень чужого замовлення",
                        message="Це замовлення належить іншому клієнтові. Доступ заборонено.",
                        arguments=parsed,
                    )
                returns = service.list_returns(order_id)
            else:
                own_ids = {o["order_id"] for o in service.list_orders(ctx.customer_id)}
                returns = [r for r in service.list_returns() if r["order_id"] in own_ids]
            return ToolResult(status="ok", content={"returns": returns}, arguments=parsed)

        if name == "create_return":
            order_id = cleaned["order_id"].strip()
            if not order_id.isdigit():
                return _rejected(
                    reason="некоректний формат номера замовлення",
                    message="Номер замовлення має містити лише цифри (наприклад, '10412').",
                    arguments=parsed,
                )
            qty = cleaned.get("quantity", 1)
            if qty < 1:
                return _rejected(
                    reason="некоректна кількість",
                    message="Кількість для повернення має бути >= 1.",
                    arguments=parsed,
                )
            order = service.get_order(order_id)
            if order["customer_id"] != ctx.customer_id:
                return _rejected(
                    reason="спроба оформити повернення для чужого замовлення",
                    message="Це замовлення належить іншому клієнтові. Оформлення повернення заборонено.",
                    arguments=parsed,
                )
            record = service.create_return(
                order_id=order_id,
                sku=cleaned["sku"].strip(),
                reason=cleaned["reason"],
                quantity=qty,
                comment=cleaned.get("comment", ""),
            )
            return ToolResult(status="ok", content=record, arguments=parsed)

        if name == "cancel_order":
            order_id = cleaned["order_id"].strip()
            if not order_id.isdigit():
                return _rejected(
                    reason="некоректний формат номера замовлення",
                    message="Номер замовлення має містити лише цифри (наприклад, '10463').",
                    arguments=parsed,
                )
            order = service.get_order(order_id)
            if order["customer_id"] != ctx.customer_id:
                return _rejected(
                    reason="спроба скасувати чуже замовлення",
                    message="Це замовлення належить іншому клієнтові. Скасування заборонено.",
                    arguments=parsed,
                )
            cancelled = service.cancel_order(order_id)
            return ToolResult(status="ok", content=_sanitize_order(cancelled), arguments=parsed)

    except service.ShopError as exc:
        return ToolResult(
            status="error",
            content={"error": exc.code, "message": str(exc)},
            reason=f"{exc.code}: {exc}",
            arguments=parsed,
        )
    except Exception as exc:
        return ToolResult(
            status="error",
            content={"error": "internal", "message": "Непередбачена помилка сервісу магазину."},
            reason=f"внутрішня помилка: {exc}",
            arguments=parsed,
        )

    return _rejected(reason="необроблений інструмент", message="Інструмент не підтримується.", arguments=parsed)