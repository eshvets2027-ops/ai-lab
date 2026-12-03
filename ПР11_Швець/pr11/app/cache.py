"""Кеш відповідей: однакове питання — одна оплата.

Повтори беруться звідусіль: «Повторити» без правок, пʼять натискань
поспіль, двоє операторів над одним зверненням. Кеш повертає готовий
результат, не звертаючись до провайдера, — і це видно операторові,
журналу й бюджету.

Модуль знає `Request` і `Result` з контракту провайдера і більше
нічого: ані хто питає, ані навіщо. Шлюз (`app/gateway.py`) перед
першою спробою питає `get(make_key(...))`, після вдалої генерації
кладе `put`; прапорець `fresh` у `Request.metadata` каже кеш оминути.

Функції нижче — заготовки. Рішення з розділу 2 практичної роботи:

* що входить у ключ: усе, що впливає на відповідь (провайдер, модель,
  версія prompt, повідомлення, температура, `max_tokens`), і нічого з
  того, що не впливає (клієнт, номер чернетки, час). Канонічне подання
  — `json.dumps(..., sort_keys=True)` → `hashlib.sha256`;
* термін життя: факти звернення змінюються; що таке «застаріло» для
  чернетки — година, день? Коли видаляти прострочене — при читанні чи
  окремо;
* сховище: словник у памʼяті (зникає з перезапуском) чи файл JSON у
  `state/` (переживає, але потребує обмеження розміру й атомарного
  запису). Що робити, коли записів більше за `MAX_ENTRIES`;
* що кешувати: результат запасного варіанту? підставного провайдера?
  відповідь, у якій `finish_reason` не `stop`;
* `fresh` оминає читання — а запис? Нова чернетка після «Повторити»
  має замінити стару в кеші чи ні;
* пʼять однакових запитів одночасно промахнуться всі — чи має другий
  чекати на перший (обʼєднання запитів у польоті) і скільки;
* лічильники для `stats`: влучання, промахи, обходи, записів зараз;
  чи скидати їх із перезапуском.
"""

import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path

from dotenv import load_dotenv

from .providers.base import Request, Result

load_dotenv()

ENABLED = os.getenv("CACHE_ENABLED", "1") == "1"
TTL_SECONDS = float(os.getenv("CACHE_TTL_SECONDS", "3600"))
MAX_ENTRIES = int(os.getenv("CACHE_MAX_ENTRIES", "500"))
# Порожнє значення — кеш лише в памʼяті процесу.
CACHE_FILE = os.getenv("CACHE_FILE", "state/cache.json")
_lock = threading.RLock()
_entries: OrderedDict[str, dict] = OrderedDict()
_hits = 0
_misses = 0
_bypassed = 0


def _load() -> None:
    if not CACHE_FILE:
        return
    try:
        raw = json.loads(Path(CACHE_FILE).read_text(encoding="utf-8"))
        now = time.time()
        rows = raw.get("entries", {})
        for key, value in rows.items():
            if float(value.get("expires_at", 0)) > now:
                _entries[key] = value
    except (OSError, ValueError, TypeError, AttributeError):
        return


def _save() -> None:
    if not CACHE_FILE:
        return
    path = Path(CACHE_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps({"entries": _entries}, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def _purge_expired(now: float | None = None) -> None:
    now = time.time() if now is None else now
    expired = [key for key, value in _entries.items() if float(value.get("expires_at", 0)) <= now]
    for key in expired:
        _entries.pop(key, None)


def settings() -> dict:
    """Чинні налаштування — для сторінки й журналу."""
    return {
        "enabled": ENABLED,
        "ttl_seconds": TTL_SECONDS,
        "max_entries": MAX_ENTRIES,
        "file": CACHE_FILE or None,
    }


def make_key(request: Request, prompt_version: str) -> str:
    """Ключ кешу для запиту: однакові запити — однаковий ключ, будь-яка
    відмінність у тому, що впливає на відповідь, — інший."""
    payload = {
        "provider": request.metadata.get("provider") or os.getenv("LLM_PROVIDER", "openai"),
        "model": request.metadata.get("model") or request.model or os.getenv("LLM_MODEL", ""),
        "prompt_version": prompt_version,
        "messages": request.messages,
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def get(key: str) -> Result | None:
    """Результат за ключем, якщо він є й не прострочений; інакше `None`.
    Коли кеш вимкнено — завжди `None`."""
    global _hits, _misses
    with _lock:
        _purge_expired()
        if not ENABLED:
            _misses += 1
            return None
        value = _entries.get(key)
        if value is None:
            _misses += 1
            return None
        _entries.move_to_end(key)
        _hits += 1
        data = value["result"]
        return Result(
            text=data["text"],
            provider=data["provider"],
            model=data["model"],
            usage=data.get("usage"),
            finish_reason=data.get("finish_reason"),
            elapsed=data.get("elapsed"),
            cost=data.get("cost"),
            cost_estimated=bool(data.get("cost_estimated", False)),
            cached=True,
        )


def bypass() -> None:
    """Зарахувати явне оминання кешу (наприклад, кнопкою «Повторити»)."""
    global _bypassed
    with _lock:
        _bypassed += 1


def put(key: str, result: Result) -> None:
    """Зберегти результат. Коли кеш вимкнено — нічого не робити."""
    if not ENABLED or TTL_SECONDS <= 0 or MAX_ENTRIES <= 0:
        return
    data = {
        "text": result.text,
        "provider": result.provider,
        "model": result.model,
        "usage": result.usage,
        "finish_reason": result.finish_reason,
        "elapsed": result.elapsed,
        "cost": result.cost,
        "cost_estimated": result.cost_estimated,
    }
    with _lock:
        _purge_expired()
        _entries[key] = {"expires_at": time.time() + TTL_SECONDS, "result": data}
        _entries.move_to_end(key)
        while len(_entries) > MAX_ENTRIES:
            _entries.popitem(last=False)
        _save()


def stats() -> dict:
    """Лічильники для `GET /api/usage` і сторінки: наприклад,
    `{"hits": 3, "misses": 7, "bypassed": 1, "entries": 6}`."""
    with _lock:
        _purge_expired()
        return {
            "enabled": ENABLED,
            "hits": _hits,
            "misses": _misses,
            "bypassed": _bypassed,
            "entries": len(_entries) if ENABLED else 0,
        }


_load()
