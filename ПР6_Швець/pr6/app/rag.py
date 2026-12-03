"""Конвеєр відповіді за базою знань: від питання до відповіді з джерелами.

Це єдине місце, яке знає всі кроки послідовно: знайти фрагменти
(`retrieval.retrieve`), зібрати з них контекст (`retrieval.build_context`),
спитати модель (`llm.ask`), перевірити те, що вона повернула, і скласти
результат для веб-рівня. Модулі-учасники одне про одного не знають:
пошук не знає про модель, модель — про індекс, веб-рівень — ні про що з
цього.

Функція `answer` — заготовка. Порядок кроків очевидний; рішення — ні:

* що робити, коли пошук не повернув нічого придатного: не викликати
  модель і відповісти наперед заданим текстом, чи викликати все одно —
  і чому;
* чи довіряти полю «відповідь знайдено», яке заповнила сама модель, і
  чим його перевірити: наприклад, чи існують названі нею номери джерел
  серед показаних, чи не порожній їх перелік;
* що показувати як джерела: лише ті фрагменти, на які модель послалася,
  чи всі, які їй показали;
* що потрапляє в `retrieved` — те, що бачила модель, — і чи віддавати
  це користувачеві чи лише вам для налагодження;
* що рахувати окремо: час пошуку і час генерації — це різні витрати, і
  на сторінці вони показуються окремо.
"""

"""RAG pipeline: retrieve, build context, ask the model, verify citations."""
import time
from dataclasses import dataclass, field

from .index import Hit, SearchIndex
from .keyword import KeywordIndex
from .retrieval import Source, retrieve, build_context
from . import llm


@dataclass
class Answer:
    text: str
    found: bool
    sources: list[Source] = field(default_factory=list)
    retrieved: list[Hit] = field(default_factory=list)
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict | None = None


def answer(question: str, index: SearchIndex | None, keyword_index: KeywordIndex | None,
           filters: dict | None = None) -> Answer:
    if not question or not question.strip():
        raise ValueError("Введіть питання.")
    if index is None:
        raise FileNotFoundError("Індекс не збудовано. Виконайте команду: python ingest.py")

    start = time.perf_counter()
    hits = retrieve(question.strip(), index, keyword_index, filters)
    retrieval_time = time.perf_counter() - start

    if not hits:
        return Answer(
            text="На жаль, у базі знань магазину «Сузір'я» не знайдено інформації, "
                 "яка дозволяє відповісти на це питання.",
            found=False,
            elapsed={"retrieval": retrieval_time, "generation": 0.0},
            usage={}
        )

    context, sources = build_context(hits)
    if not sources:
        return Answer(
            text="У знайдених документах недостатньо інформації для відповіді.",
            found=False, retrieved=hits,
            elapsed={"retrieval": retrieval_time, "generation": 0.0},
            usage={}
        )

    result = llm.ask(question.strip(), context)
    data = result["data"]
    source_by_ref = {source.ref: source for source in sources}
    refs = data["source_refs"]

    # Model cannot cite a chunk that was not included in its context.
    if any(ref not in source_by_ref for ref in refs):
        raise llm.LLMError("Модель послалася на джерело, якого не було в контексті.", 502)

    if data["found"] and not refs:
        raise llm.LLMError("Модель позначила відповідь як знайдену, але не вказала джерела.", 502)
    if not data["found"] and refs:
        raise llm.LLMError("Модель вказала джерела, але позначила відповідь як не знайдену.", 502)

    selected_sources = [source_by_ref[ref] for ref in refs]
    text = data["answer"]
    if not data["found"]:
        text = "У наданих документах немає достатньої інформації для відповіді. " + text

    return Answer(
        text=text,
        found=data["found"],
        sources=selected_sources,
        retrieved=hits,
        model=result["model"],
        elapsed={"retrieval": retrieval_time, "generation": result["elapsed"]},
        usage=result["usage"]
    )
