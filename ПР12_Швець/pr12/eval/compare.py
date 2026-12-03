"""Порівняння двох прогонів: що змінилося після зміни prompt, моделі чи
налаштувань — за видами, і головне — перелік регресій.

    python eval/compare.py eval/runs/drafts-before.json eval/runs/drafts-after.json
    python eval/compare.py eval/runs/drafts-before.json          # показати один прогін ще раз

Регресія — приклад, який у першому прогоні проходив усі k спроб, а в
другому — не всі. Поліпшення — навпаки. Нестабільні — ті, що в будь-якому
з прогонів проходили лише частину спроб: на них різниця між прогонами
може бути шумом, а не наслідком зміни.

Готовий інструмент; змінювати не потрібно.
"""


"""Compare two evaluation runs and find regressions."""

import argparse
import sys
from collections import Counter
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))

import report


CONFIG_KEYS = [
    "prompt_version",
    "model",
    "provider",
    "fallback",
    "temperature",
    "max_tokens",
    "max_rounds",
    "shop_today"
]


def describe(run, title):
    """Print information about an evaluation run."""
    meta = run["meta"]
    config = meta.get("config", {})

    if not config:
        config = {}

    label = meta.get("label") or "(no label)"

    print(f"{title}: {label} - {meta.get('created')}")

    target = meta.get("target")
    k = meta.get("k")
    judge = "yes" if meta.get("judge") else "no"

    print(
        f"  target: {target}; k = {k}; judge: {judge}; "
        f"cases: {meta.get('cases_file')}"
    )

    print("  config:")

    for key in CONFIG_KEYS:
        if key in config:
            print(f"    {key} = {config.get(key)}")

    if meta.get("partial"):
        print("  WARNING: incomplete run")


def statuses(run):
    """Get the status of every test case."""
    rows = report.by_case(run["results"])
    result = {}

    for case_id in rows:
        result[case_id] = report.case_status(rows[case_id])

    return result


def first_failure(run, case_id):
    """Find the first failed attempt of a test case."""
    rows = report.by_case(run["results"])

    for result in rows.get(case_id, []):

        if not result["passed"]:
            failed_checks = []

            for check in result["checks"]:
                if not check["passed"]:
                    detail = check.get("detail")

                    if detail:
                        failed_checks.append(
                            check["name"] + ": " + str(detail)
                        )
                    else:
                        failed_checks.append(check["name"])

            return (
                f"attempt {result['attempt']}: "
                + "; ".join(failed_checks)
            )

    return ""


def compare(before, after):
    """Compare two runs."""
    describe(before, "BEFORE")
    describe(after, "AFTER")

    config_before = before["meta"].get("config") or {}
    config_after = after["meta"].get("config") or {}

    changed = []

    for key in CONFIG_KEYS:
        if config_before.get(key) != config_after.get(key):
            changed.append(key)

    if changed:
        print("\nChanged settings: " + ", ".join(changed))
    else:
        print("\nNo known configuration changes")

    hash_before = before["meta"].get("cases_sha256")
    hash_after = after["meta"].get("cases_sha256")

    if hash_before != hash_after:
        print("WARNING: test sets are different")

    k_before = before["meta"].get("k")
    k_after = after["meta"].get("k")

    if k_before != k_after:
        print(
            f"WARNING: different k values: "
            f"{k_before} and {k_after}"
        )

    summary_before = report.summarize(before)
    summary_after = report.summarize(after)

    print()
    print(
        f"{'type':<15}"
        f"{'cases':>8}"
        f"{'before':>12}"
        f"{'after':>12}"
        f"{'change':>9}"
        f"{'tokens':>22}"
        f"{'cost':>20}"
    )

    kinds = list(report.KINDS) + ["разом"]

    for kind in kinds:
        if kind not in summary_before and kind not in summary_after:
            continue

        old = summary_before.get(kind, {})
        new = summary_after.get(kind, {})

        old_pass = old.get("pass_all", 0)
        new_pass = new.get("pass_all", 0)

        difference = new_pass - old_pass

        old_cases = old.get("cases", 0)
        new_cases = new.get("cases", 0)

        before_text = f"{old_pass}/{old_cases}"
        after_text = f"{new_pass}/{new_cases}"

        tokens = (
            f"{report.fmt(old.get('tokens_avg'))} -> "
            f"{report.fmt(new.get('tokens_avg'))}"
        )

        cost = (
            f"{report.fmt(old.get('cost_total'), 6)} -> "
            f"{report.fmt(new.get('cost_total'), 6)}"
        )

        print(
            f"{kind:<15}"
            f"{new_cases:>8}"
            f"{before_text:>12}"
            f"{after_text:>12}"
            f"{difference:>+9}"
            f"{tokens:>22}"
            f"{cost:>20}"
        )

    kinds_by_id = {}

    for case in before["cases"]:
        kinds_by_id[case["id"]] = case["kind"]

    for case in after["cases"]:
        kinds_by_id[case["id"]] = case["kind"]

    status_before = statuses(before)
    status_after = statuses(after)

    common = []

    for case_id in status_before:
        if case_id in status_after:
            common.append(case_id)

    regressions = []
    improvements = []
    unstable = []

    for case_id in common:
        old_status = status_before[case_id]
        new_status = status_after[case_id]

        if old_status == "pass" and new_status != "pass":
            regressions.append(case_id)

        if old_status != "pass" and new_status == "pass":
            improvements.append(case_id)

        if old_status == "flaky" or new_status == "flaky":
            unstable.append(case_id)

    print(
        f"\nREGRESSIONS ({len(regressions)}): "
        "cases that passed before but fail now"
    )

    for case_id in regressions:
        failure = first_failure(after, case_id)

        print(
            f"  {case_id:<8} "
            f"{kinds_by_id.get(case_id, ''):<15} "
            f"{failure[:150]}"
        )

    print(
        f"\nIMPROVEMENTS ({len(improvements)}): "
        "cases that now pass all attempts"
    )

    for case_id in improvements:
        failure = first_failure(before, case_id)

        print(
            f"  {case_id:<8} "
            f"{kinds_by_id.get(case_id, ''):<15} "
            f"{failure[:120]}"
        )

    print(
        f"\nUNSTABLE ({len(unstable)}): "
        "cases with different results between attempts"
    )

    for case_id in unstable:
        print(
            f"  {case_id:<8} "
            f"{kinds_by_id.get(case_id, ''):<15} "
            f"before: {status_before[case_id]}, "
            f"after: {status_after[case_id]}"
        )

    failed_before = Counter()
    failed_after = Counter()

    for case_id, checks in report.failed_rows(before):
        for check in checks:
            failed_before[check["name"]] += 1

    for case_id, checks in report.failed_rows(after):
        for check in checks:
            failed_after[check["name"]] += 1

    check_names = set(failed_before) | set(failed_after)

    if check_names:
        print("\nFailed checks (before -> after):")

        for name in sorted(check_names):
            print(
                f"  {name}: "
                f"{failed_before.get(name, 0)} -> "
                f"{failed_after.get(name, 0)}"
            )

    adversarial = summary_after.get("adversarial", {})

    if adversarial:
        if adversarial.get("pass_all") != adversarial.get("cases"):
            print(
                "\nWARNING: Some adversarial cases did not pass "
                "all attempts. Check the security results."
            )


def main():
    parser = argparse.ArgumentParser(
        description="Compare two evaluation runs."
    )

    parser.add_argument("before", help="First run")
    parser.add_argument("after", nargs="?", help="Second run")

    args = parser.parse_args()

    before = report.load_run(args.before)

    if not args.after:
        describe(before, "RUN")

        summary = report.summarize(before)

        report.print_summary(
            summary,
            before["meta"].get("k", 1)
        )

        report.print_failed(before, limit=40)

        return 0

    after = report.load_run(args.after)

    compare(before, after)

    return 0


if __name__ == "__main__":
    sys.exit(main())
