"""Денний ліміт витрат: скільки застосунок може витратити за добу.

Обмеження частоти з ПР10 рахує запити за хвилину і не завадить
витратити місячний бюджет рівномірним потоком. Тут рахуються гроші за
день на весь застосунок. Ліній дві: мʼяка — попередження на частці
`WARN_AT` (оператор бачить, журнал отримує `WARNING`), жорстка —
відмова після вичерпання.

Модуль знає лише суму, ліміт і день. Шлюз (`app/gateway.py`) викликає
`check()` перед платним звертанням до провайдера і `record(cost)`
після нього; веб-рівень показує `status()` на сторінці.

Функції нижче — заготовки. Рішення з розділу 2 практичної роботи:

* де перевіряти: перед кожним платним викликом у шлюзі — обовʼязково
  (влучання в кеш безкоштовне й перевірки не потребує); чи ще й до
  запуску фонової роботи, щоб оператор дізнався одразу, а не подією
  через секунду;
* що з двома одночасними викликами на залишок бюджету: обидва пройдуть
  перевірку. Резервувати очікувану вартість наперед і уточнювати після
  — чи змиритися з невеликим перевищенням;
* стан на диску: лічильник у памʼяті обнулюється з перезапуском — і
  перезапуск «поповнює» бюджет. Файл у `state/` з датою і сумою,
  атомарний запис, як у ПР9;
* межа доби: за яким часом — локальним чи UTC; коли саме відновлюється
  ліміт і як це сказати операторові (`resets_at`);
* чернетка, яка вже генерується, коли бюджет вичерпався посеред неї:
  дати завершити чи перервати;
* вартість `None` (не визначено): рахувати як нуль, як оцінку, чи
  відмовляти, бо не знаємо, скільки витратили.
"""

import os
import json
import threading
import uuid
from datetime import datetime, time as datetime_time, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DAILY_USD = float(os.getenv("BUDGET_DAILY_USD", "1.00"))
WARN_AT = float(os.getenv("BUDGET_WARN_AT", "0.8"))
BUDGET_FILE = os.getenv("BUDGET_FILE", "state/budget.json")
_lock = threading.RLock()
_reserved = Decimal("0")
_reservations: dict[str, Decimal] = {}
_state: dict = {}


def _today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _read() -> dict:
    try:
        value = json.loads(Path(BUDGET_FILE).read_text(encoding="utf-8"))
        if value.get("day") == _today():
            return {"day": value["day"], "spent": str(Decimal(str(value.get("spent", 0))))}
    except (OSError, ValueError, TypeError, InvalidOperation, AttributeError):
        pass
    return {"day": _today(), "spent": "0"}


def _write() -> None:
    if not BUDGET_FILE:
        return
    path = Path(BUDGET_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_state, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def _refresh_day() -> None:
    global _state, _reserved, _reservations
    if not _state or _state.get("day") != _today():
        _state = {"day": _today(), "spent": "0"}
        _reserved = Decimal("0")
        _reservations = {}
        _write()


def _spent() -> Decimal:
    try:
        return Decimal(str(_state.get("spent", "0")))
    except InvalidOperation:
        return Decimal("0")


def _money(value: Decimal) -> float:
    return round(float(value), 9)


def _resets_at() -> str:
    tomorrow = datetime.now(timezone.utc).date() + timedelta(days=1)
    return datetime.combine(tomorrow, datetime_time.min, tzinfo=timezone.utc).isoformat()


class BudgetExceeded(Exception):
    """Денний ліміт вичерпано. `spent`, `limit` — у доларах; `resets_at` —
    коли ліміт відновиться, у форматі ISO."""

    def __init__(self, spent: float, limit: float, resets_at: str) -> None:
        super().__init__(f"денний ліміт витрат {limit:.2f} $ вичерпано (витрачено {spent:.4f} $); "
                         f"відновиться {resets_at}")
        self.spent = spent
        self.limit = limit
        self.resets_at = resets_at


def settings() -> dict:
    """Чинні налаштування — для сторінки."""
    return {"daily_usd": DAILY_USD, "warn_at": WARN_AT, "file": BUDGET_FILE}


def check(expected_cost: float | None = None) -> str:
    """Переконатися, що платний виклик ще дозволений; інакше підняти
    `BudgetExceeded`. `expected_cost` — очікувана вартість, якщо ви
    вирішите резервувати її наперед."""
    global _reserved
    with _lock:
        _refresh_day()
        expected = max(Decimal("0"), Decimal(str(expected_cost or 0)))
        spent = _spent()
        limit = Decimal(str(DAILY_USD))
        if spent + _reserved + expected > limit:
            raise BudgetExceeded(_money(spent + _reserved), _money(limit), _resets_at())
        reservation = uuid.uuid4().hex
        _reserved += expected
        _reservations[reservation] = expected
        return reservation


def record(cost: float | None, reservation: str | None = None) -> None:
    """Зарахувати вартість виконаного звертання до витрат дня."""
    global _reserved
    with _lock:
        _refresh_day()
        if reservation:
            _reserved = max(Decimal("0"), _reserved - _reservations.pop(reservation, Decimal("0")))
        if cost is not None:
            try:
                amount = max(Decimal("0"), Decimal(str(cost)))
                _state["spent"] = str(_spent() + amount)
                _write()
            except InvalidOperation:
                pass


def status() -> dict:
    """Стан для `GET /api/usage` і сторінки: наприклад,
    `{"day": "2026-10-23", "spent": 0.1234, "limit": 1.0, "remaining": 0.8766,
    "warning": False, "exceeded": False, "resets_at": "2026-10-24T00:00:00+03:00"}`."""
    with _lock:
        _refresh_day()
        spent = _spent()
        limit = Decimal(str(DAILY_USD))
        remaining = max(Decimal("0"), limit - spent)
        warning = limit > 0 and spent >= limit * Decimal(str(WARN_AT))
        return {
            "day": _state["day"],
            "spent": _money(spent),
            "limit": _money(limit),
            "remaining": _money(remaining),
            "warning": warning,
            "exceeded": spent >= limit,
            "resets_at": _resets_at(),
            "reserved": _money(_reserved),
        }


def release(reservation: str | None) -> None:
    """Звільнити резерв, якщо запит не дійшов до платного API."""
    global _reserved
    if not reservation:
        return
    with _lock:
        _reserved = max(Decimal("0"), _reserved - _reservations.pop(reservation, Decimal("0")))


with _lock:
    _state = _read()
