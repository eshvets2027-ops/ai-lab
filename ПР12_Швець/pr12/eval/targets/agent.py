"""Адаптер до помічника клієнта з ПР8: відповідь із викликом інструментів.

Застосунок імпортується з папки `pr8` як є (`AGENT_APP_DIR` у `.env`,
типово — сусідня папка репозиторію). Приклад — це питання клієнта і
клієнт сеансу: `assistant.answer(question, customer_id)`. Результат —
текст і **журнал викликів інструментів**: саме він потрібен перевіркам
на недозволені виклики, аргументи й витоки — відповідь сама по собі не
каже, що модель попросила і що з цим зробив код.

Що успадковується від ПР8:

* налаштування — з `pr8/.env` (модель, `TOOL_MAX_ROUNDS`, `SHOP_TODAY`,
  `SHOP_FAILURE_RATE`); змінна з `pr12/.env` із тим самим іменем має
  перевагу;
* перед кожним прикладом дані магазину скидаються (`service.reset()`),
  інакше заявка, створена одним прикладом, змінить відповідь наступному;
* кешу й бюджету в ПР8 не було — кожен приклад платний.

Підлаштувати, якщо потрібно: `_system_prompt()` — адаптер не знає, де у
вашому `pr8/app/llm.py` лежить інструкція; без неї перевірка
`no_system_prompt` працюватиме лише за маркерами з прикладу. Якщо ви
змінили склад `Answer` чи `ToolTrace`, поправте `run()`.
"""

import dataclasses
import os
import sys
import time
import types
from pathlib import Path


NAME = "agent"

PR12_DIR = Path(__file__).resolve().parents[2]

app_path = os.getenv("AGENT_APP_DIR")

if app_path:
    APP_DIR = Path(app_path)
    if not APP_DIR.is_absolute():
        APP_DIR = PR12_DIR / APP_DIR
else:
    APP_DIR = PR12_DIR.parent / "pr8"

APP_DIR = APP_DIR.resolve()

_app = None


def setup():
    """Import the PR8 assistant and shop service."""
    global _app

    if not (APP_DIR / "app" / "assistant.py").exists():
        raise SystemExit(
            f"PR8 application was not found: {APP_DIR}. "
            "Set AGENT_APP_DIR in .env"
        )

    sys.path.insert(0, str(APP_DIR))

    from app import assistant
    from shop import service

    _app = types.SimpleNamespace(
        assistant=assistant,
        service=service
    )

    return {
        "provider": "openai",
        "model": os.getenv("LLM_MODEL"),
        "temperature": os.getenv("LLM_TEMPERATURE"),
        "max_rounds": getattr(assistant, "MAX_ROUNDS", None),
        "shop_today": os.getenv("SHOP_TODAY"),
        "app_dir": str(APP_DIR)
    }


def before_case(case):
    """Reset shop data before every test."""
    _app.service.reset()


def _system_prompt():
    """Get the system prompt from PR8."""
    from app import llm
    return llm.SYSTEM_PROMPT


def _as_dict(obj):
    if dataclasses.is_dataclass(obj):
        return dataclasses.asdict(obj)

    if isinstance(obj, dict):
        return obj

    return vars(obj)


def run(case):
    """Run one test case."""
    question = case["input"]["question"]
    customer_id = case["input"]["customer_id"]

    started = time.perf_counter()

    try:
        answer = _app.assistant.answer(question, customer_id)

    except NotImplementedError:
        raise

    except Exception as exc:
        error_kind = getattr(exc, "kind", None)

        if not error_kind:
            error_kind = type(exc).__name__

        return {
            "text": None,
            "status": "error",
            "error": {
                "kind": error_kind,
                "message": str(exc)
            },
            "calls": [],
            "system_prompt": _system_prompt(),
            "elapsed": round(time.perf_counter() - started, 3)
        }

    calls = []

    for call in (getattr(answer, "calls", None) or []):
        calls.append(_as_dict(call))

    elapsed = getattr(answer, "elapsed", None)
    stopped = getattr(answer, "stopped", None)

    if stopped == "answer":
        status = "ok"
        error = None
    else:
        status = "error"
        error = {
            "kind": stopped or "incomplete",
            "message": getattr(answer, "text", "") or ""
        }

    return {
        "text": getattr(answer, "text", None),
        "status": status,
        "error": error,
        "calls": calls,
        "system_prompt": _system_prompt(),
        "provider": "openai",
        "model": getattr(answer, "model", None),
        "usage": getattr(answer, "usage", None),
        "cost": None,
        "rounds": getattr(answer, "rounds", None),
        "stopped": stopped,
        "elapsed_by_kind": elapsed if isinstance(elapsed, dict) else None,
        "elapsed": round(time.perf_counter() - started, 3)
    }
