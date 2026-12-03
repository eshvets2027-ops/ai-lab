"""Контракт відповіді моделі: що саме вона має повернути і як це
перевіряється.

Окремий модуль, як у ПР4, і з тієї самої причини: схема — домовленість
між моделлю та рештою застосунку, і вона не залежить від провайдера.
`app/rag.py` працює лише з тим, що пройшло перевірку тут.

Що потрібно решті застосунку від відповіді (розділ 2 практичної роботи):

* текст відповіді для клієнта;
* на які фрагменти контексту відповідь спирається — номери з позначок,
  які ви поставили в `retrieval.build_context`;
* чи знайдено відповідь у наданих фрагментах, чи їх для відповіді не
  вистачило.

Як назвати поля, які з них обовʼязкові, чи потрібні ще якісь — ваше
рішення. Як і те, чим описати схему: JSON Schema вручну або
pydantic-модель. Реалізацію з ПР4 можна взяти за основу.

Сторінка каркаса бере текст відповіді з поля `answer` результату
`rag.answer`, а не з відповіді моделі напряму — тож назви полів у схемі
ні до чого не привʼязані, крім вашого коду.
"""


"""JSON contract returned by the language model."""
import json


def output_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "found": {"type": "boolean"},
            "source_refs": {
                "type": "array",
                "items": {"type": "integer"},
                "uniqueItems": True
            }
        },
        "required": ["answer", "found", "source_refs"],
        "additionalProperties": False
    }


def validate(raw: str) -> dict:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Модель повернула не JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Відповідь моделі має бути JSON-об'єктом.")
    if not isinstance(data.get("answer"), str) or not data["answer"].strip():
        raise ValueError("Поле answer має бути непорожнім текстом.")
    if not isinstance(data.get("found"), bool):
        raise ValueError("Поле found має бути логічним значенням.")
    refs = data.get("source_refs")
    if not isinstance(refs, list) or any(type(x) is not int or x < 1 for x in refs):
        raise ValueError("Поле source_refs має бути списком додатних цілих чисел.")
    if len(refs) != len(set(refs)):
        raise ValueError("У source_refs не повинно бути повторних номерів.")
    extra = set(data) - {"answer", "found", "source_refs"}
    if extra:
        raise ValueError("Зайві поля у відповіді: " + ", ".join(extra))
    return data
