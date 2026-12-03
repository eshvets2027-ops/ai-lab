"""Програмні правила: перевірка змісту вилучених даних.

Схема (`app/schema.py`) каже, що IBAN — рядок, а сума — число. Чи це
справжній IBAN і чи сходиться сума з позиціями, схема не знає. Це знає
документ: у рахунку багато надлишковості — контрольні розряди в кодах,
підсумки, що мають дорівнювати сумі рядків, ПДВ, що має дорівнювати
п'ятій частині. Модель, яка прочитала 8 замість 3, цю надлишковість
порушує, і код це бачить. Правила тут не знають ні про модель, ні про
веб-рівень: на вході — перевірений за схемою словник, на виході — перелік
знайдених проблем.

Набір правил задано (розділ 2 практичної роботи):

* IBAN: формат і контрольне число за ISO 13616 (залишок mod 97);
* код постачальника й покупця: 8 цифр ЄДРПОУ з контрольним розрядом
  або 10 цифр РНОКПП;
* арифметика: кількість × ціна = сума в кожному рядку; сума рядків =
  разом без ПДВ; ПДВ = 20 % (або нуль для неплатника); разом + ПДВ =
  до сплати — з допуском на округлення, який ви оберете й обґрунтуєте;
* дати: існують, не з майбутнього, строк дії не раніше дати рахунку;
* покупець — ваша компанія (`reference/company.json`);
* постачальник відомий, і IBAN збігається з довідником
  (`reference/suppliers.json`);
* обовʼязкові поля присутні.

Рішення — ваші: які правила дають помилку, а які — попередження; чи
перевіряти правило, якщо потрібного поля немає; як рахувати гроші, щоб
0,1 + 0,2 не дало 0,30000000000000004.
"""


import json
import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

REFERENCE_DIR = Path(__file__).resolve().parent.parent / "reference"
MONEY_TOLERANCE = Decimal("0.01")


@dataclass
class Issue:
    field: str
    rule: str
    message: str
    severity: str = "error"


def load_reference() -> tuple[dict, list[dict]]:
    company_path = REFERENCE_DIR / "company.json"
    suppliers_path = REFERENCE_DIR / "suppliers.json"
    if not company_path.exists():
        raise FileNotFoundError("Не знайдено reference/company.json.")
    if not suppliers_path.exists():
        raise FileNotFoundError("Не знайдено reference/suppliers.json.")

    company = json.loads(company_path.read_text(encoding="utf-8"))
    suppliers = json.loads(suppliers_path.read_text(encoding="utf-8"))
    if not isinstance(suppliers, list):
        raise ValueError("Довідник постачальників повинен бути списком.")
    return company, suppliers


def clean_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value)
    for ch in ("ʼ", "’", "‘", "`", "ʹ"):
        text = text.replace(ch, "'")
    for ch in ("«", "»", "„", "“", "”"):
        text = text.replace(ch, '"')
    text = re.sub(r"\s+", " ", text)
    return text.strip().casefold()


def compact(value: object) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", "", str(value))


def decimal_value(value: object) -> Decimal:
    if value is None:
        raise InvalidOperation
    normalized = compact(value).replace(",", ".")
    number = Decimal(normalized)
    if not number.is_finite():
        raise InvalidOperation
    return number


def valid_iban(value: object) -> bool:
    iban = compact(value).upper()
    if not re.fullmatch(r"UA[0-9]{27}", iban):
        return False
    rearranged = iban[4:] + iban[:4]
    remainder = 0
    for character in rearranged:
        expanded = str(ord(character) - ord("A") + 10) if character.isalpha() else character
        for digit in expanded:
            remainder = (remainder * 10 + int(digit)) % 97
    return remainder == 1


def valid_edrpou(value: object) -> bool:
    code = compact(value)
    if not re.fullmatch(r"[0-9]{8}", code):
        return False
    weights = [7, 1, 2, 3, 4, 5, 6] if code[0] in "345" else [1, 2, 3, 4, 5, 6, 7]
    total = sum(w * int(d) for w, d in zip(weights, code[:7]))
    check_digit = total % 11
    if check_digit == 10:
        total = sum((w + 2) * int(d) for w, d in zip(weights, code[:7]))
        check_digit = total % 11 % 10
    return int(code[-1]) == check_digit


def valid_rnokpp(value: object) -> bool:
    code = compact(value)
    if not re.fullmatch(r"[0-9]{10}", code):
        return False
    weights = [-1, 5, 7, 9, 4, 6, 10, 5, 7]
    total = sum(w * int(d) for w, d in zip(weights, code[:9]))
    check_digit = (total % 11) % 10
    return int(code[-1]) == check_digit


def valid_tax_code(value: object) -> bool:
    code = compact(value)
    if len(code) == 8:
        return valid_edrpou(code)
    if len(code) == 10:
        return valid_rnokpp(code)
    return False


def add_issue(issues: list[Issue], field: str, rule: str, message: str, severity: str = "error"):
    issues.append(Issue(field=field, rule=rule, message=message, severity=severity))


def check(document: dict) -> list[Issue]:
    """Перевіряє вилучені дані за програмними правилами."""
    issues: list[Issue] = []
    if not isinstance(document, dict):
        add_issue(issues, "document", "structure", "Дані документа мають неправильну структуру.")
        return issues

    company, suppliers = load_reference()

    if document.get("document_type") != "invoice":
        add_issue(issues, "document_type", "document_type", "Документ не є рахунком на оплату.")
        return issues

    for field in ("invoice_number", "date", "total_without_vat", "vat", "total_due"):
        val = document.get(field)
        if val is None or val == "":
            add_issue(issues, field, "missing_required", f"Обовʼязкове поле {field} відсутнє або не прочитане.")

    supplier = document.get("supplier") or {}
    buyer = document.get("buyer") or {}

    for field in ("name", "code", "iban"):
        if not supplier.get(field):
            add_issue(issues, f"supplier.{field}", "missing_required", f"Відсутнє поле supplier.{field}.")

    for field in ("name", "code"):
        if not buyer.get(field):
            add_issue(issues, f"buyer.{field}", "missing_required", f"Відсутнє поле buyer.{field}.")

    invoice_date = None
    if document.get("date"):
        try:
            invoice_date = date.fromisoformat(document["date"])
            if invoice_date > date.today():
                add_issue(issues, "date", "future_date", "Дата рахунку знаходиться в майбутньому.")
        except (ValueError, TypeError):
            add_issue(issues, "date", "date_format", "Дата рахунку має неправильний формат.")

    if document.get("valid_until"):
        try:
            exp_date = date.fromisoformat(document["valid_until"])
            if invoice_date and exp_date < invoice_date:
                add_issue(issues, "valid_until", "date_order", "Строк дії раніше дати рахунку.")
        except (ValueError, TypeError):
            add_issue(issues, "valid_until", "date_format", "Неправильний формат строку дії.")

    buyer_name = buyer.get("name")
    buyer_code = buyer.get("code")
    if buyer_code:
        if not valid_tax_code(buyer_code):
            add_issue(issues, "buyer.code", "tax_code", "Код покупця має неправильний контрольний розряд.")
        if compact(buyer_code) != compact(company.get("code")):
            add_issue(issues, "buyer.code", "buyer", "Код покупця не збігається з реквізитами нашої компанії.")
    if buyer_name and clean_text(buyer_name) != clean_text(company.get("name")):
        add_issue(issues, "buyer.name", "buyer", "Покупцем у рахунку вказана інша компанія.")

    supplier_name = supplier.get("name")
    supplier_code = supplier.get("code")
    supplier_iban = supplier.get("iban")

    if supplier_code and not valid_tax_code(supplier_code):
        add_issue(issues, "supplier.code", "tax_code", "Код постачальника має неправильний контрольний розряд.")
    if supplier_iban and not valid_iban(supplier_iban):
        add_issue(issues, "supplier.iban", "iban_checksum", "IBAN має неправильний формат або контрольне число.")

    found_supplier = None
    for item in suppliers:
        if (supplier_code and compact(supplier_code) == compact(item.get("code"))) or (
            supplier_name and clean_text(supplier_name) == clean_text(item.get("name"))
        ):
            found_supplier = item
            break

    if found_supplier is None:
        if supplier_name or supplier_code:
            add_issue(issues, "supplier", "supplier_unknown", "Постачальника не знайдено у довіднику.")
    else:
        if supplier_code and compact(supplier_code) != compact(found_supplier.get("code")):
            add_issue(issues, "supplier.code", "supplier_code_mismatch", "Код постачальника не збігається з довідником.")
        if supplier_iban and compact(supplier_iban).upper() != compact(found_supplier.get("iban")).upper():
            add_issue(issues, "supplier.iban", "iban_registry", "IBAN не збігається з довідником постачальників.")

    items = document.get("items") or []
    if not items:
        add_issue(issues, "items", "missing_required", "У документі відсутні товарні позиції.")

    total_items = Decimal("0")
    all_items_valid = bool(items)
    for idx, item in enumerate(items):
        for field in ("name", "unit", "quantity", "price", "amount"):
            val = item.get(field)
            if val is None or val == "":
                all_items_valid = False
                add_issue(issues, f"items.{idx}.{field}", "missing_required", "Значення позиції відсутнє.")
        try:
            qty = decimal_value(item.get("quantity"))
            price = decimal_value(item.get("price"))
            amount = decimal_value(item.get("amount")).quantize(Decimal("0.01"))
            expected_amount = (qty * price).quantize(Decimal("0.01"))
            if abs(expected_amount - amount) > MONEY_TOLERANCE:
                add_issue(
                    issues,
                    f"items.{idx}.amount",
                    "arithmetic_line",
                    f"Кількість × ціна ({expected_amount}) не дорівнює сумі позиції ({amount}).",
                )
            total_items += amount
        except (InvalidOperation, TypeError, ValueError):
            all_items_valid = False

    total_without_vat = decimal_value(document["total_without_vat"]) if document.get("total_without_vat") is not None else None
    vat = decimal_value(document["vat"]) if document.get("vat") is not None else None
    total_due = decimal_value(document["total_due"]) if document.get("total_due") is not None else None

    if all_items_valid and total_without_vat is not None:
        if abs(total_items.quantize(Decimal("0.01")) - total_without_vat.quantize(Decimal("0.01"))) > MONEY_TOLERANCE:
            add_issue(issues, "total_without_vat", "arithmetic_subtotal", "Сума позицій не дорівнює сумі без ПДВ.")

    if found_supplier is not None and total_without_vat is not None and vat is not None:
        expected_vat = (total_without_vat * Decimal("0.20")).quantize(Decimal("0.01")) if found_supplier.get("vat_payer") else Decimal("0.00")
        if abs(vat.quantize(Decimal("0.01")) - expected_vat) > MONEY_TOLERANCE:
            add_issue(issues, "vat", "arithmetic_vat", "Сума ПДВ не відповідає статусу платника ПДВ.")

    if total_without_vat is not None and vat is not None and total_due is not None:
        expected_total = (total_without_vat + vat).quantize(Decimal("0.01"))
        if abs(total_due.quantize(Decimal("0.01")) - expected_total) > MONEY_TOLERANCE:
            add_issue(issues, "total_due", "arithmetic_total", "Разом без ПДВ + ПДВ не дорівнює сумі до сплати.")

    return issues
