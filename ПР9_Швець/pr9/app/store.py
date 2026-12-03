"""Сховище стану звернень: зберегти, прочитати, перелічити.

Стан живе поза памʼяттю процесу, бо звернення чекає на оператора
довше, ніж живе один процес застосунку. Модуль не знає ані про модель,
ані про магазин, ані про кроки workflow: він зберігає `Run` і
повертає його таким, яким зберіг.

Каталог — `RUNS_DIR` з `.env` (за замовчуванням `runs/` у папці
роботи). До репозиторію він не потрапляє: там тексти звернень клієнтів.

Функції нижче — заготовки. Рішення з розділу 2 практичної роботи:

* у чому зберігати: JSON-файл на звернення чи SQLite (`sqlite3` зі
  стандартної бібліотеки) — і що це змінює для переліку за статусом;
* як записувати, щоб збій посередині запису не лишив зіпсованого файлу;
* як перетворити `Run` на JSON і назад, разом зі списком `Step`;
* що робити, якщо два запити одночасно змінюють те саме звернення —
  наприклад, оператор двічі натиснув «підтвердити». Чи це справа
  сховища, чи workflow?
"""


import json
import os
import re
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from dotenv import load_dotenv
from .state import Run, Step

load_dotenv()

RUNS_DIR = Path(os.getenv("RUNS_DIR", "runs"))

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_LOCKS_GUARD = threading.Lock()
_RUN_LOCKS: dict[str, threading.RLock] = {}


def _get_lock(run_id: str) -> threading.RLock:
    with _LOCKS_GUARD:
        lock = _RUN_LOCKS.get(run_id)
        if lock is None:
            lock = threading.RLock()
            _RUN_LOCKS[run_id] = lock
        return lock


@contextmanager
def lock_run(run_id: str):
    """Ексклюзивне блокування для операцій читання-перевірки-запису одного Run."""
    _validate_run_id(run_id)
    lock = _get_lock(run_id)
    lock.acquire()
    try:
        yield
    finally:
        lock.release()


def _validate_run_id(run_id: str) -> None:
    if not isinstance(run_id, str) or not _RUN_ID_RE.match(run_id):
        raise ValueError(f"Некоректний ідентифікатор звернення: {run_id!r}")


def _run_path(run_id: str) -> Path:
    _validate_run_id(run_id)
    return RUNS_DIR / f"{run_id}.json"


def _deserialize_run(payload: dict) -> Run:
    steps = [Step(**step) for step in payload.get("steps", [])]
    return Run(
        run_id=payload["run_id"],
        customer_id=payload["customer_id"],
        text=payload["text"],
        status=payload.get("status", "running"),
        route=payload.get("route"),
        steps=steps,
        data=payload.get("data") or {},
        pending=payload.get("pending"),
        decision=payload.get("decision"),
        reply=payload.get("reply"),
        stopped=payload.get("stopped"),
        usage=payload.get("usage") or {},
        elapsed=payload.get("elapsed") or {},
        created_at=payload.get("created_at"),
        updated_at=payload.get("updated_at"),
    )


def save(run: Run) -> None:
    """Атомарно зберегти стан звернення на диск, замінивши попередній."""
    target = _run_path(run.run_id)
    with lock_run(run.run_id):
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        content = json.dumps(asdict(run), ensure_ascii=False, indent=2)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{run.run_id}-",
            suffix=".tmp",
            dir=str(RUNS_DIR),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(content)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise


def load(run_id: str) -> Run | None:
    """Прочитати стан звернення; `None`, якщо такого немає або ідентифікатор некоректний."""
    if not isinstance(run_id, str) or not _RUN_ID_RE.match(run_id):
        return None
    target = _run_path(run_id)
    with lock_run(run_id):
        if not target.exists():
            return None
        raw = target.read_text(encoding="utf-8")
        return _deserialize_run(json.loads(raw))


def list_runs(status: str | None = None) -> list[Run]:
    """Усі звернення, за потреби — лише з певним статусом; нові першими."""
    if not RUNS_DIR.exists():
        return []
    runs: list[Run] = []
    for path in RUNS_DIR.iterdir():
        if not path.is_file() or path.name.startswith(".") or path.suffix != ".json":
            continue
        run_id = path.stem
        try:
            run = load(run_id)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
        if run is None:
            continue
        if status is not None and run.status != status:
            continue
        runs.append(run)
    runs.sort(
        key=lambda r: (r.updated_at or r.created_at or "", r.run_id),
        reverse=True,
    )
    return runs