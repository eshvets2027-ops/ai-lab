"""Конвеєр обробки документа: від байтів файлу до рішення, що з ним робити.

Єдине місце, яке знає всі кроки послідовно: підготувати зображення
(`images.prepare`), вилучити поля (`llm.extract`), перевірити їх
правилами (`rules.check`) і вирішити долю документа. Учасники одне про
одного не знають: модуль зображень — про модель, модель — про правила,
правила — про веб-рівень.

Рішення про документ — одне з трьох:

* `auto` — дані можна передати в реєстр платежів без людини;
* `review` — дані є, але їх має переглянути людина: причини перелічено;
* `reject` — це не рахунок на оплату або з документа нічого не взяти.

Рішення ухвалює код за результатами перевірок, а не модель. Функції
нижче — заготовки:

* які перевірки мають бути пройдені для `auto` і чи всі проблеми
  однаково важкі: неправильна одиниця виміру і неправильний IBAN
  коштують по-різному;
* що робити з полем, якого модель не прочитала, і з полем, яке вона
  прочитала, але про яке сама сказала, що не впевнена;
* що вимірювати окремо: підготовку, вилучення, перевірки.
"""


from dataclasses import dataclass, field
from time import perf_counter
from app.images import prepare
from app.llm import extract
from app.rules import check


@dataclass
class Result:
    decision: str
    reasons: list
    document: dict | None
    issues: list = field(default_factory=list)
    image: dict = field(default_factory=dict)
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)


def decide(document: dict | None, issues: list) -> tuple[str, list[str]]:
    """Визначає остаточне рішення: auto / review / reject."""
    if not document:
        return "reject", ["Не вдалося отримати дані документа."]

    if document.get("document_type") != "invoice":
        return "reject", ["Документ не є рахунком на оплату (накладна або інший тип)."]

    supplier = document.get("supplier") or {}
    buyer = document.get("buyer") or {}
    items = document.get("items") or []

    if not supplier.get("name") and not buyer.get("name") and not items:
        return "reject", ["Не вдалося розпізнати основні реквізити документа."]

    if issues:
        return "review", [issue.message for issue in issues]

    required_values = [
        document.get("invoice_number"),
        document.get("date"),
        supplier.get("name"),
        supplier.get("code"),
        supplier.get("iban"),
        buyer.get("name"),
        buyer.get("code"),
        document.get("total_without_vat"),
        document.get("vat"),
        document.get("total_due"),
    ]
    if any(v is None or v == "" for v in required_values) or not items:
        return "review", ["Не всі обовʼязкові поля або позиції заповнені."]

    return "auto", ["Документ пройшов усі програмні перевірки."]


def process(content: bytes) -> Result:
    """Повний цикл обробки зображення рахунку."""
    elapsed = {}

    t0 = perf_counter()
    prepared = prepare(content)
    elapsed["image"] = round(perf_counter() - t0, 3)

    t1 = perf_counter()
    llm_result = extract(prepared)
    elapsed["model"] = round(perf_counter() - t1, 3)

    document = llm_result.get("document")

    t2 = perf_counter()
    issues = check(document)
    decision, reasons = decide(document, issues)
    elapsed["validation"] = round(perf_counter() - t2, 3)

    return Result(
        decision=decision,
        reasons=reasons,
        document=document,
        issues=issues,
        image={"original": prepared.original, "sent": prepared.sent},
        model=llm_result.get("model"),
        elapsed=elapsed,
        usage=llm_result.get("usage", {}),
    )
