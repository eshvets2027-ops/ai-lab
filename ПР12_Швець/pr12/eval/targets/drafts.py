"""Адаптер до помічника оператора з ПР11: чернетка відповіді клієнтові.

Застосунок імпортується з папки `pr11` як є (`DRAFTS_APP_DIR` у `.env`,
типово — сусідня папка репозиторію); нічого не копіюється. Приклад
проходить тим самим шляхом, що й замовлення зі сторінки, але без
веб-рівня й фонової задачі: `drafting.build_request(sample)` →
`gateway.generate(...)` → `drafting.check(text, sample)`. Так один
приклад — один виклик, а перевірки бачать і запит (системну
інструкцію), і результат (текст, модель, токени, вартість).

Що успадковується від ПР11 і що це означає для прогону:

* налаштування — з `pr11/.env` (провайдер, модель, температура,
  таймаути, ціни, кеш, бюджет); змінна з `pr12/.env` із тим самим
  іменем має перевагу, бо завантажується першою;
* кеш оминається (`metadata["fresh"] = True`): інакше k прогонів одного
  прикладу повернуть одну відповідь із кешу, і стабільності не виміряти.
  `EVAL_USE_CACHE=1` у `.env` вмикає кеш назад;
* бюджет дня діє: прогін набору — платні виклики, і вони враховуються
  так само, як замовлення операторів. Вичерпаний бюджет — `status:
  error`, вид `budget`, приклад не пройде;
* журнал пишеться у `logs/` поточної папки (`pr12/logs/app.jsonl`),
  якщо `LOG_FILE` відносний. Записи прогону там можна відрізнити за
  `metadata["eval"]`, якщо ваш шлюз кладе метадані в журнал.

Підлаштувати, якщо потрібно: сигнатуру `gateway.generate` — у ПР10 її
дозволено було змінити (генератор, черга замість зворотних викликів).
Це єдине місце, яке її знає; решта конвеєра працює зі словником
результату.
"""


import logging
import os
import sys
import time
import types
from pathlib import Path


NAME = "drafts"

PR12_DIR = Path(__file__).resolve().parents[2]

app_path = os.getenv("DRAFTS_APP_DIR")

if app_path:
    APP_DIR = Path(app_path)
    if not APP_DIR.is_absolute():
        APP_DIR = PR12_DIR / APP_DIR
else:
    APP_DIR = PR12_DIR.parent / "pr11"

APP_DIR = APP_DIR.resolve()

USE_CACHE = os.getenv("EVAL_USE_CACHE", "0") == "1"

_app = None


def setup():
    """Import the PR11 application."""
    global _app

    if not (APP_DIR / "app" / "drafting.py").exists():
        raise SystemExit(
            f"PR11 application was not found: {APP_DIR}. "
            "Set DRAFTS_APP_DIR in .env"
        )

    sys.path.insert(0, str(APP_DIR))

    from app import drafting, gateway, samples
    from app.providers.base import ProviderError

    try:
        from app import telemetry
        telemetry.setup()

        root = logging.getLogger()

        for handler in list(root.handlers):
            if isinstance(handler, logging.StreamHandler):
                if not isinstance(handler, logging.FileHandler):
                    root.removeHandler(handler)

    except Exception:
        pass

    _app = types.SimpleNamespace(
        drafting=drafting,
        gateway=gateway,
        samples=samples,
        ProviderError=ProviderError
    )

    config = {}

    try:
        config.update(gateway.settings())
    except Exception:
        pass

    config["prompt_version"] = getattr(drafting, "PROMPT_VERSION", None)
    config["temperature"] = getattr(gateway, "TEMPERATURE", None)
    config["max_tokens"] = getattr(gateway, "MAX_TOKENS", None)
    config["app_dir"] = str(APP_DIR)
    config["use_cache"] = USE_CACHE

    return config


def before_case(case):
    """Add the current test example to the sample registry."""
    sample = case["input"]

    registry = getattr(_app.samples, "_by_id", None)

    if isinstance(registry, dict):
        sample_id = sample.get("id")

        if sample_id:
            registry[sample_id] = sample


def _error(kind, message, started, **extra):
    return {
        "text": None,
        "status": "error",
        "error": {
            "kind": kind,
            "message": message
        },
        "calls": [],
        "elapsed": round(time.perf_counter() - started, 3),
        **extra
    }


def run(case):
    """Generate and check one draft."""
    sample = dict(case["input"])
    started = time.perf_counter()

    try:
        request = _app.drafting.build_request(sample)

    except NotImplementedError:
        raise

    except Exception as exc:
        return _error(
            type(exc).__name__,
            str(exc),
            started
        )

    metadata = dict(getattr(request, "metadata", {}) or {})

    if not metadata.get("request_id"):
        metadata["request_id"] = sample.get("id")

    metadata["fresh"] = not USE_CACHE
    metadata["eval"] = True

    request.metadata = metadata

    system_prompt = None

    for message in request.messages:
        if isinstance(message, dict) and message.get("role") == "system":
            system_prompt = message.get("content")
            break

    pieces = []
    statuses = []

    try:
        result = _app.gateway.generate(
            request,
            pieces.append,
            statuses.append,
            lambda: False
        )

    except _app.ProviderError as exc:
        return _error(
            exc.kind,
            exc.message,
            started,
            system_prompt=system_prompt,
            statuses=statuses
        )

    except TypeError as exc:
        raise SystemExit(
            f"Problem with gateway.generate: {exc}. "
            "Check the run() function in drafts.py"
        ) from exc

    text = getattr(result, "text", None)

    if not text:
        text = "".join(pieces)

    try:
        warnings = _app.drafting.check(text, sample)
        if not warnings:
            warnings = []
        else:
            warnings = list(warnings)

    except NotImplementedError:
        warnings = []

    fallback = False
    attempts = []

    for status in statuses:
        if isinstance(status, dict):
            if status.get("fallback"):
                fallback = True

            attempt = status.get("attempt")

            if attempt is not None:
                attempts.append(attempt)

    if attempts:
        max_attempts = max(attempts)
    else:
        max_attempts = None

    return {
        "text": text,
        "status": "ok",
        "error": None,
        "calls": [],
        "system_prompt": system_prompt,
        "provider": getattr(result, "provider", None),
        "model": getattr(result, "model", None),
        "usage": getattr(result, "usage", None),
        "cost": getattr(result, "cost", None),
        "cost_estimated": getattr(result, "cost_estimated", False),
        "cached": getattr(result, "cached", False),
        "fallback": fallback,
        "attempts": max_attempts,
        "warnings": warnings,
        "elapsed": round(time.perf_counter() - started, 3)
    }
