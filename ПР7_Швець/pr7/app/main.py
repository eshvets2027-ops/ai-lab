"""Веб-рівень застосунку: сторінка розбору рахунків і JSON-ендпоінти.

Цей файл не знає ані як готується зображення, ані якою моделлю й за
якою інструкцією вилучено поля, ані якими правилами їх перевірено — усе
це в `app/images.py`, `app/llm.py`, `app/schema.py`, `app/rules.py` і
поєднується в `app/extraction.py`. Тут вирішується інше: що застосунок
приймає від сторінки, що віддає їй і з яким HTTP-статусом.

Запуск із папки pr7:

    uvicorn app.main:app --reload

Далі відкрийте http://127.0.0.1:8000
"""

from dataclasses import asdict
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from app.extraction import Result, process
from app.images import ImageError, UPLOAD_MAX_BYTES
from app.llm import LLMError

BASE_DIR = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
SAMPLES_DIR = BASE_DIR / "samples"
ALLOWED_EXT = {".png", ".jpg", ".jpeg", ".webp"}

app = FastAPI(title="Сузірʼя — перевірка рахунків (ПР7)", version="1.0.0")

if SAMPLES_DIR.exists():
    app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")


def result_to_dict(result: Result) -> dict:
    return {
        "decision": result.decision,
        "reasons": result.reasons,
        "document": result.document,
        "issues": [asdict(i) for i in result.issues],
        "image": result.image,
        "model": result.model,
        "elapsed": result.elapsed,
        "usage": result.usage,
    }


@app.get("/", response_class=HTMLResponse)
async def index():
    index_file = TEMPLATES_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=500, detail=f"Файл не знайдено: {index_file}")
    return index_file.read_text(encoding="utf-8")


@app.get("/api/samples")
async def get_samples():
    """Повертає згруповані тестові зразки для випадаючого списку."""
    if not SAMPLES_DIR.exists():
        return {}
    groups: dict[str, list[str]] = {}
    for group_name in ("clean", "degraded", "own"):
        group_dir = SAMPLES_DIR / group_name
        if group_dir.is_dir():
            files = [
                f.name
                for f in sorted(group_dir.iterdir())
                if f.is_file() and f.suffix.lower() in ALLOWED_EXT
            ]
            if files:
                groups[group_name] = files
    return groups


@app.post("/api/extract")
async def api_extract(image: UploadFile = File(...)):
    ext = Path(image.filename or "").suffix.lower()
    try:
        if ext and ext not in ALLOWED_EXT:
            raise HTTPException(status_code=415, detail="Підтримуються лише PNG, JPG, JPEG та WEBP.")
        content = await image.read(UPLOAD_MAX_BYTES + 1)
        if not content:
            raise HTTPException(status_code=400, detail="Завантажений файл порожній.")
        if len(content) > UPLOAD_MAX_BYTES:
            raise HTTPException(status_code=413, detail="Розмір файлу перевищує ліміт.")
        return result_to_dict(process(content))
    except HTTPException:
        raise
    except ImageError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except LLMError as error:
        raise HTTPException(status_code=502, detail=str(error))
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    except Exception:
        raise HTTPException(status_code=500, detail="Внутрішня помилка під час обробки документа.")
    finally:
        await image.close()
