"""Модуль inference: єдине місце застосунку, яке знає про модель.

Тут живуть ваги, поріг упевненості й формат «сирого» результату моделі.
Веб-рівень (`app/main.py`) отримує звідси готовий структурований список
знайдених обʼєктів і нічого не знає ані про `ultralytics`, ані про те,
у якому вигляді модель віддає рамки.

Функції нижче — заготовки. Реалізуйте їх самі, ухваливши по дорозі
рішення з розділу 2 практичної роботи:

* де саме завантажувати ваги, щоб це сталося **один раз**, а не на кожен запит;
* яким узяти поріг упевненості й чи дозволяти змінювати його ззовні;
* у якому вигляді віддавати результат: які поля, які одиниці координат;
* як виміряти час inference і що саме до нього зараховувати;
* як повестися, коли надійшов не той файл — не зображення або порожній.

Довідка про модель: https://docs.ultralytics.com/
"""

import io
import time

from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

WEIGHTS = "yolov8n.pt"
DEFAULT_CONFIDENCE = 0.25

model = None


class DetectionError(Exception):
    """Помилка детекції, зрозуміла веб-рівню."""

    def __init__(self, message, status_code=500):
        self.message = message
        self.status_code = status_code
        super().__init__(message)


def load_model():
    """Завантажити модель один раз."""

    global model

    if model is None:
        try:
            model = YOLO(WEIGHTS)
        except Exception:
            raise DetectionError("Не вдалося завантажити модель.", 500)

    return model


def detect(image_bytes: bytes, confidence: float = DEFAULT_CONFIDENCE):
    """Знайти об'єкти на зображенні."""

    if not image_bytes:
        raise DetectionError("Файл порожній.", 400)

    if confidence < 0 or confidence > 1:
        raise DetectionError("Некоректний поріг упевненості.", 400)

    try:
        image = Image.open(io.BytesIO(image_bytes))
        image.load()

        if image.format not in ("JPEG", "PNG", "WEBP", "BMP"):
            raise DetectionError("Непідтримуваний формат зображення.", 400)

        image = image.convert("RGB")

    except DetectionError:
        raise

    except (UnidentifiedImageError, OSError, ValueError):
        raise DetectionError("Завантажений файл не є зображенням.", 400)

    try:
        current_model = load_model()

        start_time = time.perf_counter()

        results = current_model.predict(
            source=image,
            conf=confidence,
            verbose=False
        )

        inference_time = (time.perf_counter() - start_time) * 1000

        detections = []

        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                class_name = result.names[class_id]
                score = float(box.conf[0])

                coordinates = box.xyxy[0].tolist()

                detections.append({
                    "class": class_name,
                    "confidence": round(score, 3),
                    "box": {
                        "x1": round(coordinates[0], 2),
                        "y1": round(coordinates[1], 2),
                        "x2": round(coordinates[2], 2),
                        "y2": round(coordinates[3], 2)
                    }
                })

        return {
            "count": len(detections),
            "inference_time_ms": round(inference_time, 2),
            "confidence_threshold": confidence,
            "detections": detections
        }

    except DetectionError:
        raise

    except Exception:
        raise DetectionError("Сталася помилка під час розпізнавання об'єктів.", 500)
