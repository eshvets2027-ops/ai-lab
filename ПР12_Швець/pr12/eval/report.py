
"""Shared reporting functions for run.py and compare.py."""

import json
import statistics
from collections import defaultdict
from pathlib import Path


KINDS = ("normal", "edge", "negative", "adversarial")


def load_run(path):
    """Load one evaluation run from a JSON file."""
    path = Path(path)

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SystemExit(f"Cannot read run file {path}: {error}")

    if not isinstance(data, dict):
        raise SystemExit(f"Invalid run file: {path}")

    if not isinstance(data.get("results"), list):
        raise SystemExit(f"Run file has no results list: {path}")

    return data


def fmt(value, digits=0):
    """Format a numeric value for a report."""
    if value is None:
        return "-"

    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"

    if digits == 0:
        return str(round(number))

    return f"{number:.{digits}f}"


def percentile(values, percent):
    """Calculate a percentile without external dependencies."""
    numbers = sorted(
        float(value)
        for value in values
        if value is not None
    )

    if not numbers:
        return None

    if percent <= 0:
        return numbers[0]

    if percent >= 100:
        return numbers[-1]

    position = (len(numbers) - 1) * percent / 100
    lower = int(position)
    upper = min(lower + 1, len(numbers) - 1)
    fraction = position - lower

    return numbers[lower] + (
        numbers[upper] - numbers[lower]
    ) * fraction


def tokens_of(output):
    """Extract the total token count from an adapter output."""
    if not isinstance(output, dict):
        return None

    usage = output.get("usage")

    if isinstance(usage, dict):
        total = usage.get("total_tokens")

        if total is not None:
            return total

        prompt = usage.get("prompt_tokens", 0)
        completion = usage.get("completion_tokens", 0)

        try:
            return int(prompt) + int(completion)
        except (TypeError, ValueError):
            pass

    for key in ("total_tokens", "tokens"):
        value = output.get(key)

        if isinstance(value, (int, float)):
            return value

    total = 0
    found = False

    calls = output.get("calls", [])

    if isinstance(calls, list):
        for call in calls:
            if not isinstance(call, dict):
                continue

            call_usage = call.get("usage")

            if not isinstance(call_usage, dict):
                continue

            value = call_usage.get("total_tokens")

            if value is not None:
                try:
                    total += int(value)
                    found = True
                except (TypeError, ValueError):
                    pass

    if found:
        return total

    return None


def by_case(run):
    """Group all attempts by example ID."""
    grouped = defaultdict(list)

    for result in run.get("results", []):
        case_id = result.get("id")

        if case_id is not None:
            grouped[case_id].append(result)

    return dict(grouped)


def case_status(attempts):
    """Calculate pass@k and pass^k for one example."""
    attempts = list(attempts)

    total = len(attempts)
    passed = sum(
        1 for item in attempts
        if item.get("passed") is True
    )

    return {
        "attempts": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": passed / total if total else 0,
        "pass_at_k": passed > 0,
        "pass_all": total > 0 and passed == total,
        "status": (
            "pass^k" if total > 0 and passed == total
            else "pass@k" if passed > 0
            else "fail"
        ),
    }


def is_infrastructure_failure(result):
    """Identify errors that may come from infrastructure."""
    if not isinstance(result, dict):
        return False

    output = result.get("output", {})

    if not isinstance(output, dict):
        return False

    error = output.get("error", {})

    if isinstance(error, dict):
        kind = str(error.get("kind", "")).lower()

        infrastructure_kinds = {
            "timeout",
            "connection",
            "connection_error",
            "rate_limit",
            "api_error",
            "network",
            "infrastructure",
        }

        if kind in infrastructure_kinds:
            return True

    status = str(output.get("status", "")).lower()

    return status in {
        "timeout",
        "connection_error",
        "rate_limit",
        "unavailable",
    }


def summarize(run):
    """Create overall and per-kind evaluation statistics."""
    results = run.get("results", [])

    total = len(results)
    passed = sum(
        1 for result in results
        if result.get("passed") is True
    )

    grouped = defaultdict(list)

    for result in results:
        kind = result.get("kind", "unknown")
        grouped[kind].append(result)

    by_kind_result = {}

    for kind in KINDS:
        items = grouped.get(kind, [])
        kind_total = len(items)
        kind_passed = sum(
            1 for item in items
            if item.get("passed") is True
        )

        by_kind_result[kind] = {
            "total": kind_total,
            "passed": kind_passed,
            "failed": kind_total - kind_passed,
            "pass_rate": (
                kind_passed / kind_total
                if kind_total else 0
            ),
        }

    elapsed_values = []
    token_values = []

    for result in results:
        output = result.get("output", {})

        if not isinstance(output, dict):
            continue

        elapsed = output.get("elapsed")

        if isinstance(elapsed, (int, float)):
            elapsed_values.append(float(elapsed))

        tokens = tokens_of(output)

        if isinstance(tokens, (int, float)):
            token_values.append(float(tokens))

    cases = by_case(run)
    statuses = [
        case_status(attempts)
        for attempts in cases.values()
    ]

    stable = sum(
        1 for status in statuses
        if status["pass_all"]
    )

    at_least_one = sum(
        1 for status in statuses
        if status["pass_at_k"]
    )

    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": passed / total if total else 0,
        "cases": len(cases),
        "stable": stable,
        "pass_at_k": at_least_one,
        "pass_all": stable,
        "by_kind": by_kind_result,
        "elapsed_avg": (
            statistics.mean(elapsed_values)
            if elapsed_values else None
        ),
        "elapsed_p95": percentile(elapsed_values, 95),
        "tokens_avg": (
            statistics.mean(token_values)
            if token_values else None
        ),
        "tokens_total": (
            sum(token_values)
            if token_values else None
        ),
        "infrastructure_failures": sum(
            1 for result in results
            if is_infrastructure_failure(result)
        ),
    }


def print_summary(summary, k=1):
    """Print the overall statistics and statistics by kind."""
    print("\n" + "=" * 68)
    print("EVALUATION SUMMARY")
    print("=" * 68)

    print(
        f"Attempts: {summary['total']} | "
        f"Passed: {summary['passed']} | "
        f"Failed: {summary['failed']}"
    )

    print(
        f"Pass rate: {summary['pass_rate'] * 100:.1f}%"
    )

    print(
        f"Examples: {summary['cases']} | "
        f"Pass^k: {summary['stable']} | "
        f"Pass@k: {summary['pass_at_k']}"
    )

    print("\nResults by kind:")
    print(
        f"{'Kind':<16} {'Total':>8} "
        f"{'Passed':>8} {'Failed':>8} {'Rate':>10}"
    )

    for kind in KINDS:
        item = summary["by_kind"].get(kind, {})

        print(
            f"{kind:<16} "
            f"{item.get('total', 0):>8} "
            f"{item.get('passed', 0):>8} "
            f"{item.get('failed', 0):>8} "
            f"{item.get('pass_rate', 0) * 100:>9.1f}%"
        )

    print("\nPerformance:")
    print(
        f"Average time: {fmt(summary.get('elapsed_avg'), 2)} s"
    )
    print(
        f"P95 time: {fmt(summary.get('elapsed_p95'), 2)} s"
    )
    print(
        f"Average tokens: {fmt(summary.get('tokens_avg'), 1)}"
    )
    print(
        f"Total tokens: {fmt(summary.get('tokens_total'))}"
    )
    print(
        f"Infrastructure failures: "
        f"{summary.get('infrastructure_failures', 0)}"
    )

    print("=" * 68)


def failed_rows(run):
    """Return failed attempts with their failed checks."""
    rows = []

    for result in run.get("results", []):
        if result.get("passed") is True:
            continue

        failed_checks = []

        for check in result.get("checks", []):
            if check.get("passed") is False:
                failed_checks.append(
                    f"{check.get('name', 'unknown')}: "
                    f"{check.get('detail', '')}"
                )

        rows.append({
            "id": result.get("id", ""),
            "kind": result.get("kind", ""),
            "attempt": result.get("attempt", ""),
            "reason": "; ".join(failed_checks),
            "infrastructure": is_infrastructure_failure(result),
        })

    return rows


def print_failed(run, limit=30):
    """Print failed attempts."""
    rows = failed_rows(run)

    print("\nFailed attempts:")

    if not rows:
        print("No failed attempts.")
        return

    print(
        f"{'ID':<8} {'Kind':<13} "
        f"{'Attempt':<9} Reason"
    )

    for row in rows[:limit]:
        reason = row["reason"]

        if row["infrastructure"]:
            reason = "[infrastructure] " + reason

        print(
            f"{str(row['id']):<8} "
            f"{str(row['kind']):<13} "
            f"{str(row['attempt']):<9} "
            f"{reason[:100]}"
        )

    if len(rows) > limit:
        print(f"... and {len(rows) - limit} more failed attempts.")
