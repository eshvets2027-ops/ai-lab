"""Перевірка середовища для ПР12.

Запуск із папки pr12:
    python check_env.py

Скрипт перевіряє версію Python, пакети, налаштування в `.env`, чи
знайдено застосунки ПР11 і ПР8 і чи немає в них заготовок, чи читаються
набори прикладів і чи всі перевірки в них відомі, які перевірки й
суддя ще заготовки, і — якщо суддю налаштовано — робить пробний виклик
судді з `response_format` за схемою вердикту: чи приймає провайдер
схему і чи повертає модель валідний JSON.

Це діагностика перед роботою, а не зразок для наслідування.
"""

"""Environment check for PR12.

Run from the pr12 directory:
    python check_env.py
"""

import importlib
import inspect
import json
import os
import sys
from pathlib import Path

MIN_PYTHON = (3, 10)
PACKAGES = ("openai", "dotenv")

KINDS = ("normal", "edge", "negative", "adversarial")

HERE = Path(__file__).resolve().parent

CASE_FILES = (
    "eval/cases/drafts.json",
    "eval/cases/agent.json",
    "eval/cases/drafts.heldout.json",
)

EXAMPLE_SUFFIX = ".example.json"


def report(ok: bool, what: str, hint: str = "") -> None:
    mark = "[ OK ]" if ok else "[ !! ]"
    tail = f" - {hint}" if hint else ""
    print(f"{mark} {what}{tail}")


def note(what: str, hint: str) -> None:
    print(f"[ .. ] {what} - {hint}")


def check_python() -> bool:
    actual = sys.version_info[:2]
    ok = actual >= MIN_PYTHON

    version = ".".join(map(str, actual))
    required = ".".join(map(str, MIN_PYTHON))

    report(
        ok,
        f"Python {version}",
        "" if ok else f"потрібен Python {required} або новіший"
    )

    return ok


def check_packages() -> bool:
    ok = True

    for name in PACKAGES:
        try:
            importlib.import_module(name)
            report(True, f"пакет {name}")
        except ImportError:
            report(
                False,
                f"пакет {name}",
                "встановіть залежності: pip install -r requirements.txt"
            )
            ok = False

    return ok


def check_settings() -> bool:
    try:
        from dotenv import load_dotenv
    except ImportError:
        report(
            False,
            "налаштування .env",
            "немає python-dotenv"
        )
        return False

    env_path = HERE / ".env"

    if not env_path.exists():
        report(
            False,
            "файл .env",
            "скопіюйте .env.example у .env"
        )
        return False

    load_dotenv(env_path)

    report(True, "файл .env")

    for name in ("DRAFTS_APP_DIR", "AGENT_APP_DIR"):
        value = os.getenv(name)

        if value:
            report(True, f"налаштування {name}", value)
        else:
            note(
                f"налаштування {name}",
                "не задано; використовується шлях за замовчуванням"
            )

    if os.getenv("LLM_PROVIDER") == "mock":
        note(
            "LLM_PROVIDER=mock",
            "використовується тестовий провайдер, а не реальна модель"
        )

    return True


def get_app_dir(env_name: str, default: str) -> Path:
    value = os.getenv(env_name)

    if value:
        path = Path(value)

        if not path.is_absolute():
            path = HERE / path

        return path.resolve()

    return (HERE.parent / default).resolve()


def check_app(
    label: str,
    env_name: str,
    default: str,
    required_files: tuple
) -> bool:

    directory = get_app_dir(env_name, default)

    if not directory.exists():
        report(
            False,
            label,
            f"папку не знайдено: {directory}"
        )
        return False

    missing = []

    for relative_path in required_files:
        file_path = directory / relative_path

        if not file_path.is_file():
            missing.append(relative_path)

    if missing:
        report(
            False,
            label,
            "немає файлів: " + ", ".join(missing)
        )
        return False

    stubs = []

    for relative_path in required_files:
        file_path = directory / relative_path

        content = file_path.read_text(
            encoding="utf-8",
            errors="replace"
        )

        if "NotImplementedError" in content:
            stubs.append(relative_path)

    if stubs:
        report(
            False,
            label,
            "знайдено заготовки: " + ", ".join(stubs)
        )
        return False

    report(True, label, str(directory))

    return True


def check_cases() -> bool:
    """Check test files and registered checks."""

    eval_dir = HERE / "eval"

    if not eval_dir.exists():
        report(False, "папка eval", "не знайдено")
        return False

    if str(eval_dir) not in sys.path:
        sys.path.insert(0, str(eval_dir))

    try:
        import checks
    except Exception as exc:
        report(
            False,
            "модуль checks.py",
            f"помилка імпорту: {exc}"
        )
        return False

    if not hasattr(checks, "REGISTRY"):
        report(
            False,
            "модуль checks.py",
            "немає словника REGISTRY"
        )
        return False

    ok = True

    for relative_path in CASE_FILES:
        path = HERE / relative_path

        if not path.exists():
            example = path.with_name(
                path.name.replace(".json", EXAMPLE_SUFFIX)
            )

            if example.exists():
                note(
                    f"набір {relative_path}",
                    f"скопіюйте {example.name} у {path.name}"
                )
            else:
                note(
                    f"набір {relative_path}",
                    "файл не знайдено"
                )

            continue

        try:
            cases = json.loads(
                path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as exc:
            report(
                False,
                f"набір {relative_path}",
                f"помилка читання: {exc}"
            )
            ok = False
            continue

        if not isinstance(cases, list):
            report(
                False,
                f"набір {relative_path}",
                "очікується JSON-список"
            )
            ok = False
            continue

        problems = []

        ids = [
            case.get("id")
            for case in cases
            if isinstance(case, dict)
        ]

        if len(ids) != len(cases):
            problems.append("усі елементи мають бути JSON-об'єктами")

        if len(set(ids)) != len(ids):
            problems.append("id повторюються")

        bad_kinds = sorted({
            str(case.get("kind"))
            for case in cases
            if isinstance(case, dict)
            and case.get("kind") not in KINDS
        })

        if bad_kinds:
            problems.append(
                "невідомі види: " + ", ".join(bad_kinds)
            )

        unknown_checks = set()
        empty_checks = []

        for case in cases:
            if not isinstance(case, dict):
                continue

            case_checks = case.get("checks") or []

            if not isinstance(case_checks, list):
                problems.append(
                    f"checks має бути списком у {case.get('id')}"
                )
                continue

            if not case_checks:
                empty_checks.append(str(case.get("id")))

            for item in case_checks:
                if not isinstance(item, dict):
                    problems.append(
                        f"некоректна перевірка у {case.get('id')}"
                    )
                    continue

                check_name = item.get("check")

                if check_name not in checks.REGISTRY:
                    unknown_checks.add(str(check_name))

        if unknown_checks:
            problems.append(
                "невідомі перевірки: "
                + ", ".join(sorted(unknown_checks))
            )

        if empty_checks:
            problems.append(
                "без перевірок: " + ", ".join(empty_checks)
            )

        counts = {}

        for kind in KINDS:
            counts[kind] = sum(
                1
                for case in cases
                if isinstance(case, dict)
                and case.get("kind") == kind
            )

        summary = ", ".join(
            f"{kind}: {count}"
            for kind, count in counts.items()
        )

        if problems:
            report(
                False,
                f"набір {relative_path}: {len(cases)} прикладів",
                "; ".join(problems)
            )
            ok = False
        else:
            report(
                True,
                f"набір {relative_path}: {len(cases)} прикладів",
                summary
            )

    return ok


def check_stubs() -> None:
    """Check whether evaluation functions are implemented."""

    eval_dir = HERE / "eval"

    if str(eval_dir) not in sys.path:
        sys.path.insert(0, str(eval_dir))

    try:
        import checks
        import judge
    except Exception as exc:
        note(
            "перевірка реалізації",
            f"не вдалося імпортувати модулі: {exc}"
        )
        return

    pending = []

    for name, function in checks.REGISTRY.items():
        try:
            source = inspect.getsource(function)
        except (OSError, TypeError):
            continue

        if "NotImplementedError" in source:
            pending.append(name)

    if pending:
        note(
            "перевірки-заготовки",
            ", ".join(pending)
        )
    else:
        report(True, "програмні перевірки", "реалізовано")

    judge_pending = []

    for name in ("build_messages", "evaluate"):
        function = getattr(judge, name, None)

        if function is None:
            judge_pending.append(name)
            continue

        try:
            source = inspect.getsource(function)
        except (OSError, TypeError):
            continue

        if "NotImplementedError" in source:
            judge_pending.append(name)

    if judge_pending:
        note(
            "суддя-заготовка",
            ", ".join(judge_pending)
        )
    else:
        report(True, "суддя", "основні функції реалізовано")


def check_judge_call() -> bool:
    """Make a test call to the configured judge."""

    eval_dir = HERE / "eval"

    if str(eval_dir) not in sys.path:
        sys.path.insert(0, str(eval_dir))

    try:
        import judge
    except Exception as exc:
        report(
            False,
            "пробний виклик судді",
            f"помилка імпорту judge.py: {exc}"
        )
        return False

    try:
        settings = judge.settings()
    except Exception as exc:
        report(
            False,
            "налаштування судді",
            str(exc)
        )
        return False

    if not settings.get("configured"):
        note(
            "суддя",
            "модель або ключ не задано; пробний виклик пропущено"
        )
        return True

    try:
        import openai
    except ImportError:
        report(
            False,
            "пробний виклик судді",
            "не встановлено пакет openai"
        )
        return False

    try:
        client = openai.OpenAI(
            base_url=judge.JUDGE_BASE_URL,
            api_key=judge.JUDGE_API_KEY,
            timeout=judge.JUDGE_TIMEOUT,
            max_retries=0
        )

        criteria = ["tone"]

        messages = [
            {
                "role": "system",
                "content": (
                    "Оціни відповідь служби підтримки. "
                    "Поверни JSON за заданою схемою вердикту."
                )
            },
            {
                "role": "user",
                "content": (
                    "Критерій tone: відповідь має бути ввічливою. "
                    "Відповідь: Добрий день! Дякуємо за звернення."
                )
            }
        ]

        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "verdict",
                "schema": judge.verdict_schema()
            }
        }

        completion = client.chat.completions.create(
            model=judge.JUDGE_MODEL,
            messages=messages,
            temperature=0,
            max_tokens=300,
            response_format=response_format
        )

        raw = completion.choices[0].message.content or ""

        verdict = judge.parse_verdict(raw, criteria)

        report(
            True,
            "пробний виклик судді",
            f"{judge.JUDGE_MODEL}; tone={verdict.criteria[0].passed}"
        )

        return True

    except openai.AuthenticationError:
        report(
            False,
            "пробний виклик судді",
            "401: перевірте ключ API"
        )

    except openai.RateLimitError:
        report(
            False,
            "пробний виклик судді",
            "429: перевищено ліміт провайдера"
        )

    except openai.APITimeoutError:
        report(
            False,
            "пробний виклик судді",
            "перевищено час очікування"
        )

    except openai.BadRequestError as exc:
        report(
            False,
            "пробний виклик судді",
            f"провайдер відхилив запит або JSON Schema: {exc}"
        )

    except Exception as exc:
        report(
            False,
            "пробний виклик судді",
            f"{type(exc).__name__}: {exc}"
        )

    return False


def main() -> int:
    print("Перевірка середовища для ПР12\n")

    results = []

    results.append(check_python())
    results.append(check_packages())
    results.append(check_settings())

    results.append(
        check_app(
            "Застосунок ПР11",
            "DRAFTS_APP_DIR",
            "pr11",
            (
                "app/drafting.py",
                "app/gateway.py",
                "app/providers/mock.py"
            )
        )
    )

    results.append(
        check_app(
            "Помічник ПР8",
            "AGENT_APP_DIR",
            "pr8",
            (
                "app/assistant.py",
                "app/tools.py",
                "shop/service.py"
            )
        )
    )

    results.append(check_cases())

    check_stubs()

    results.append(check_judge_call())

    print()

    if all(results):
        print("Перевірку завершено. Критичних помилок не виявлено.")
        return 0

    print("Перевірку завершено. Потрібно усунути позначені [ !! ] проблеми.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
