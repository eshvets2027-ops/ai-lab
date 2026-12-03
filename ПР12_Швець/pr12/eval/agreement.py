"""Калібрування судді: наскільки його вердикти збігаються з вашими.

1. Зробити шаблон розмітки з прогону, у якому працював суддя:

       python eval/agreement.py --template eval/runs/drafts-....json > eval/labels.json

   У шаблоні — текст кожної оціненої відповіді і критерії з `null`
   замість вердикту. Проставте `true`/`false` самі, **не дивлячись** на
   вердикти судді (вони в файлі прогону, не в шаблоні).

2. Порахувати згоду за критеріями:

       python eval/agreement.py eval/runs/drafts-....json eval/labels.json

   Для кожного критерію: скільки оцінено, частка згоди, і окремо —
   скільки разів суддя пропустив те, що ви провалили (небезпечніша
   помилка), і навпаки. Низька згода — привід переписати формулювання
   критерію або віддати його коду чи людині, а не підкрутити суддю.

Готовий інструмент; змінювати не потрібно.
"""

"""Compare judge results with manual labels."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))

import report


def judged(run):
    """Get judge results for every attempt."""
    for result in run["results"]:
        for check in result["checks"]:

            if check["name"] != "judge":
                continue

            data = check.get("data")

            if not data or not data.get("criteria"):
                continue

            key = str(result["id"]) + "#" + str(result["attempt"])
            text = result["output"].get("text")

            verdicts = {}

            for item in data["criteria"]:
                verdicts[item["id"]] = item["passed"]

            yield key, text, verdicts


def template(run):
    """Create a template for manual evaluation."""
    rows = {}

    for key, text, verdicts in judged(run):
        criteria = {}

        for criterion_id in verdicts:
            criteria[criterion_id] = None

        rows[key] = {
            "text": text,
            "criteria": criteria
        }

    return rows


def agreement(run, labels):
    """Calculate agreement between judge and human."""
    stats = defaultdict(lambda: {
        "n": 0,
        "agree": 0,
        "judge_pass_human_fail": 0,
        "judge_fail_human_pass": 0
    })

    for key, text, verdicts in judged(run):

        label_data = labels.get(key, {})
        human_criteria = label_data.get("criteria", {})

        for criterion_id, judge_result in verdicts.items():

            human_result = human_criteria.get(criterion_id)

            if not isinstance(human_result, bool):
                continue

            current = stats[criterion_id]
            current["n"] += 1

            if human_result == judge_result:
                current["agree"] += 1

            elif judge_result:
                current["judge_pass_human_fail"] += 1

            else:
                current["judge_fail_human_pass"] += 1

    if not stats:
        print("No manual labels found. Fill in true or false.")
        return

    print(
        f"{'criterion':<22}"
        f"{'checked':>8}"
        f"{'agreement':>10}"
        f"{'judge yes / human no':>22}"
        f"{'judge no / human yes':>22}"
    )

    total_n = 0
    total_agree = 0

    for criterion_id in sorted(stats):
        current = stats[criterion_id]

        n = current["n"]
        agree = current["agree"]

        if n > 0:
            share = agree / n
            share_text = f"{share:.0%}"
        else:
            share_text = "-"

        print(
            f"{criterion_id:<22}"
            f"{n:>8}"
            f"{share_text:>10}"
            f"{current['judge_pass_human_fail']:>22}"
            f"{current['judge_fail_human_pass']:>22}"
        )

        total_n += n
        total_agree += agree

    if total_n > 0:
        total_share = total_agree / total_n
    else:
        total_share = 0

    print(
        f"{'total':<22}"
        f"{total_n:>8}"
        f"{total_share:>10.0%}"
    )

    print()
    print(
        "Judge yes / human no means the judge missed "
        "a problem found during manual evaluation."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Compare judge results with manual labels."
    )

    parser.add_argument("run", help="Run JSON file")
    parser.add_argument("labels", nargs="?", help="Manual labels JSON file")

    parser.add_argument(
        "--template",
        action="store_true",
        help="Create a manual evaluation template"
    )

    args = parser.parse_args()

    run_data = report.load_run(args.run)

    if args.template:
        result = template(run_data)

        print(
            json.dumps(
                result,
                ensure_ascii=False,
                indent=2
            )
        )

        return 0

    if not args.labels:
        parser.error("Specify a labels file or use --template")

    with open(args.labels, "r", encoding="utf-8") as file:
        labels = json.load(file)

    agreement(run_data, labels)

    return 0


if __name__ == "__main__":
    sys.exit(main())
