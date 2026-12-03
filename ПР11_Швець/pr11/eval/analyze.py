"""Аналіз журналу: повільні, невдалі й повторні виклики, витрати, кеш.

Запуск із папки pr11:

    python eval/analyze.py                       # logs/app.jsonl, усі розділи
    python eval/analyze.py logs/app.jsonl --since 2026-10-23 --section slow

Читання файлу, відбір за датою і допоміжні функції готові. Розділи
звіту — заготовки: поля, за якими вони працюють, — ваші, бо назви
подій і полів ви обрали, коли писали записи в шлюзі й фонових задачах.
`summary` працює на будь-якому журналі й показує, що в ньому взагалі є.

Орієнтир для кожного розділу — питання, на яке він відповідає; воно в
докстрінгу. Відповідь — числа й кілька рядків журналу, а не переказ.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


def load(path: Path, since: str | None = None) -> list[dict]:
    """Прочитати JSON lines. Рядки, які не розбираються, рахуються й
    пропускаються; `since` — дата або час у форматі ISO, від якого брати
    записи (порівнюється з полем `ts` як рядок)."""
    records: list[dict] = []
    broken = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                broken += 1
                continue
            if since and str(record.get("ts", "")) < since:
                continue
            records.append(record)
    if broken:
        print(f"(пропущено рядків, що не розбираються: {broken})", file=sys.stderr)
    return records


def percentile(values: list[float], p: float) -> float | None:
    """p-й процентиль (0 ≤ p ≤ 1) за найближчим рангом; `None` для
    порожнього списку."""
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * p)))
    return ordered[index]


def group(records: list[dict], key: str) -> dict:
    """Згрупувати записи за значенням поля."""
    groups: dict = defaultdict(list)
    for record in records:
        groups[record.get(key)].append(record)
    return groups


def summary(records: list[dict]) -> None:
    """Що взагалі є в журналі: скільки записів, за який час, яких подій і
    рівнів скільки. Працює на будь-якому журналі."""
    if not records:
        print("записів немає")
        return
    stamps = [r.get("ts", "") for r in records]
    print(f"записів: {len(records)}; від {min(stamps)} до {max(stamps)}")
    print("рівні:", dict(Counter(r.get("level") for r in records)))
    print("події:")
    for event, count in Counter(r.get("event") for r in records).most_common():
        print(f"  {count:>6}  {event}")


def slow(records: list[dict]) -> None:
    """Які виклики найповільніші й що таке «повільно» в цих числах?

    Розподіл тривалості звертань до провайдера (медіана, p95, максимум),
    а не середнє; десятка найдовших із ідентифікаторами, провайдером,
    моделлю, спробою; де пройшов час — у черзі, до першого фрагмента чи
    в генерації; розріз за провайдером і годиною.
    """
    attempts = [r for r in records if r.get("event") == "llm.attempt" and isinstance(r.get("duration_ms"), (int, float))]
    if not attempts:
        print("записів llm.attempt із duration_ms немає")
        return
    durations = [float(r["duration_ms"]) / 1000 for r in attempts]
    print(f"спроб: {len(attempts)}; медіана {percentile(durations, .5):.3f} с; "
          f"p95 {percentile(durations, .95):.3f} с; максимум {max(durations):.3f} с")
    print("найдовші:")
    for row in sorted(attempts, key=lambda r: float(r["duration_ms"]), reverse=True)[:10]:
        print(
            f"  {float(row['duration_ms']) / 1000:7.3f} с | {row.get('provider', '?')}/{row.get('model', '?')} "
            f"| спроба {row.get('attempt', '?')} | черга {row.get('queue_wait_ms', 0) or 0:.0f} мс "
            f"| перший фрагмент {row.get('first_token_ms', '—')} мс "
            f"| draft {row.get('draft_id', '—')} | trace {row.get('request_id', '—')}"
        )
    by_provider: dict[str, list[float]] = defaultdict(list)
    by_hour: dict[str, list[float]] = defaultdict(list)
    for row in attempts:
        by_provider[str(row.get("provider", "unknown"))].append(float(row["duration_ms"]) / 1000)
        try:
            hour = datetime.fromisoformat(str(row.get("ts"))).strftime("%Y-%m-%d %H:00")
            by_hour[hour].append(float(row["duration_ms"]) / 1000)
        except ValueError:
            continue
    print("за провайдером:")
    for name, values in sorted(by_provider.items()):
        print(f"  {name}: n={len(values)}, медіана {percentile(values, .5):.3f} с, p95 {percentile(values, .95):.3f} с")
    busiest = sorted(by_hour.items(), key=lambda item: (len(item[1]), max(item[1])), reverse=True)[:5]
    if busiest:
        print("години з найбільшою кількістю викликів:")
        for hour, values in busiest:
            print(f"  {hour}: n={len(values)}, p95 {percentile(values, .95):.3f} с")


def failed(records: list[dict]) -> None:
    """Що й чому не вдалося?

    Невдалі спроби за видом збою; остаточні збої чернеток; частка
    чернеток із невдалою першою спробою, які все ж завершилися успіхом
    (чи окупилися повтори); вартість спроб, які нічого не дали.
    """
    attempts = [r for r in records if r.get("event") == "llm.attempt"]
    failures = [r for r in attempts if r.get("status") == "failed"]
    drafts_failed = [r for r in records if r.get("event") == "draft.failed"]
    if not failures and not drafts_failed:
        print("невдалих спроб і чернеток немає")
        return
    kinds = Counter(str(r.get("failure_kind", "unknown")) for r in failures)
    terminal_kinds = Counter(str(r.get("failure_kind", "unknown")) for r in drafts_failed)
    print(f"невдалі спроби: {len(failures)}; остаточно невдалих чернеток: {len(drafts_failed)}")
    print("невдалі спроби за видом:", dict(kinds) if kinds else "немає")
    print("остаточні збої за видом:", dict(terminal_kinds) if terminal_kinds else "немає")
    by_draft: dict[str, list[dict]] = defaultdict(list)
    for row in attempts:
        if row.get("draft_id"):
            by_draft[str(row["draft_id"])].append(row)
    recovered = [rows for rows in by_draft.values()
                 if any(r.get("status") == "failed" for r in rows)
                 and any(r.get("status") == "success" for r in rows)]
    failed_cost = sum(float(r.get("cost") or 0) for r in failures)
    print(f"чернеток, де збій першої спроби подолано повтором: {len(recovered)}")
    print(f"оцінена/зафіксована вартість невдалих спроб: {failed_cost:.6f} $")
    for kind, count in kinds.most_common():
        print(f"  {kind}: {count}")


def repeated(records: list[dict]) -> None:
    """Що ми робили двічі?

    Той самий ключ кешу кілька разів за короткий час (кандидати на кеш
    і питання «чому»); чернетки з кількома спробами (повтори шлюзу);
    клієнти з серіями замовлень за хвилину.
    """
    lookups = [r for r in records if r.get("event") == "cache.lookup" and r.get("cache_key")]
    by_key: dict[str, list[dict]] = defaultdict(list)
    for row in lookups:
        by_key[str(row["cache_key"])].append(row)
    repeated_keys = [(key, rows) for key, rows in by_key.items() if len(rows) > 1]
    print(f"ключів кешу з кількома зверненнями: {len(repeated_keys)}")
    for key, rows in sorted(repeated_keys, key=lambda item: len(item[1]), reverse=True)[:10]:
        statuses = Counter(str(r.get("cache_status", "?")) for r in rows)
        print(f"  {key[:12]}…: {len(rows)} звернень, {dict(statuses)}")
    attempts_by_draft: dict[str, list[dict]] = defaultdict(list)
    for row in records:
        if row.get("event") == "llm.attempt" and row.get("draft_id"):
            attempts_by_draft[str(row["draft_id"])].append(row)
    retried = [(draft_id, rows) for draft_id, rows in attempts_by_draft.items()
               if len(rows) > 1]
    print(f"чернеток із кількома спробами: {len(retried)}")
    for draft_id, rows in sorted(retried, key=lambda item: len(item[1]), reverse=True)[:10]:
        print(f"  draft {draft_id}: {len(rows)} спроб, статуси "
              f"{', '.join(str(r.get('status')) for r in rows)}")
    minute_groups: dict[tuple[str, str], int] = Counter()
    for row in records:
        if row.get("event") != "draft.created":
            continue
        try:
            minute = datetime.fromisoformat(str(row["ts"])).strftime("%Y-%m-%d %H:%M")
        except (KeyError, ValueError):
            continue
        minute_groups[(str(row.get("client", "unknown")), minute)] += 1
    bursts = [(key, count) for key, count in minute_groups.items() if count > 1]
    print(f"серій замовлень від одного клієнта за хвилину: {len(bursts)}")
    for (client, minute), count in sorted(bursts, key=lambda item: item[1], reverse=True)[:5]:
        print(f"  {minute}: клієнт {client}, {count} замовлень")


def spend(records: list[dict]) -> None:
    """Скільки це коштувало?

    Вартість і токени за день, за модель, за клієнта; середня вартість
    чернетки; частка вартості, яка припала на спроби зі збоєм і на
    запасний варіант; скільки записів без вартості або з оцінкою.
    """
    attempts = [r for r in records if r.get("event") == "llm.attempt"]
    priced = [r for r in attempts if isinstance(r.get("cost"), (int, float))]
    if not priced:
        print("у спробах немає полів cost")
        return
    by_day: dict[str, float] = defaultdict(float)
    by_model: dict[str, float] = defaultdict(float)
    by_client: dict[str, float] = defaultdict(float)
    for row in priced:
        value = float(row["cost"])
        day = str(row.get("ts", ""))[:10] or "unknown"
        by_day[day] += value
        by_model[str(row.get("model", "unknown"))] += value
        by_client[str(row.get("client", "unknown"))] += value
    total = sum(float(r["cost"]) for r in priced)
    failures = sum(float(r.get("cost") or 0) for r in attempts if r.get("status") == "failed")
    fallback = sum(float(r.get("cost") or 0) for r in attempts if r.get("fallback"))
    estimated = sum(1 for r in priced if r.get("cost_estimated"))
    missing = sum(1 for r in attempts if r.get("cost") is None)
    drafts = [r for r in records if r.get("event") == "draft.done"]
    done_costs = [float(r["cost"]) for r in drafts if isinstance(r.get("cost"), (int, float))]
    print(f"сума викликів провайдера: {total:.6f} $; вартість невдалих спроб {failures:.6f} $; "
          f"запасний варіант {fallback:.6f} $")
    print(f"з оцінкою: {estimated}/{len(priced)}; без відомої вартості: {missing}; "
          f"середня вартість завершеної чернетки: "
          f"{(sum(done_costs) / len(done_costs)) if done_costs else 0:.6f} $")
    for heading, mapping in (("за днем", by_day), ("за моделлю", by_model), ("за клієнтом", by_client)):
        print(f"{heading}:")
        for key, value in sorted(mapping.items(), key=lambda item: item[1], reverse=True):
            print(f"  {key}: {value:.6f} $")
    token_in = sum(int((r.get("usage") or {}).get("prompt_tokens", 0) or 0) for r in attempts)
    token_out = sum(int((r.get("usage") or {}).get("completion_tokens", 0) or 0) for r in attempts)
    print(f"токени спроб: вхід {token_in}, вихід {token_out}")


def cache_report(records: list[dict]) -> None:
    """Що дав кеш?

    Влучання, промахи, обходи (`fresh`) і частка влучань; скільки
    звертань до провайдера й грошей заощаджено; які звернення
    повторювалися найчастіше.
    """
    lookups = [r for r in records if r.get("event") == "cache.lookup"]
    counts = Counter(str(r.get("cache_status", "unknown")) for r in lookups)
    hits = counts.get("hit", 0)
    misses = counts.get("miss", 0)
    bypassed = counts.get("bypassed", 0)
    evaluated = hits + misses
    print(f"влучання {hits}; промахи {misses}; обходи fresh {bypassed}; "
          f"частка влучань {hits / evaluated * 100:.1f} %" if evaluated
          else f"влучання {hits}; промахи {misses}; обходи fresh {bypassed}; частка влучань —")
    attempts = [r for r in records if r.get("event") == "llm.attempt"]
    print(f"викликів провайдера: {len(attempts)}; кешованих результатів: {hits}")
    first_cost: dict[str, float] = {}
    for row in attempts:
        key = row.get("cache_key")
        if key and key not in first_cost and isinstance(row.get("cost"), (int, float)):
            first_cost[str(key)] = float(row["cost"])
    saved = 0.0
    for row in lookups:
        if row.get("cache_status") == "hit":
            saved += first_cost.get(str(row.get("cache_key")), 0.0)
    print(f"орієнтовно уникнена вартість: {saved:.6f} $ (оцінка за першою вартістю кожного ключа)")
    repeated = Counter(str(r.get("cache_key")) for r in lookups if r.get("cache_key"))
    if repeated:
        print("найчастіші ключі:")
        for key, count in repeated.most_common(5):
            print(f"  {key[:12]}…: {count}")


SECTIONS = {
    "summary": summary,
    "slow": slow,
    "failed": failed,
    "repeated": repeated,
    "spend": spend,
    "cache": cache_report,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", nargs="?", default="logs/app.jsonl")
    parser.add_argument("--since", help="брати записи від цієї дати/часу (ISO), наприклад 2026-10-23")
    parser.add_argument("--section", choices=["all", *SECTIONS], default="all")
    args = parser.parse_args()

    path = Path(args.log)
    if not path.exists():
        print(f"журналу немає: {path}", file=sys.stderr)
        return 1
    records = load(path, args.since)

    names = list(SECTIONS) if args.section == "all" else [args.section]
    for name in names:
        print(f"\n=== {name}")
        try:
            SECTIONS[name](records)
        except NotImplementedError as exc:
            print(f"(заготовка: {exc})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
