"""Прогін усіх зразків через extraction.process і порівняння з expected.json."""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.extraction import process

SAMPLES_DIR = ROOT / "samples"
EXPECTED_PATH = SAMPLES_DIR / "expected.json"
OUTPUT_PATH = Path(__file__).resolve().parent / "results.json"


def norm_text(v):
    if v is None:
        return None
    s = str(v)
    for ch in ("ʼ", "’", "‘", "`", "ʹ"):
        s = s.replace(ch, "'")
    for ch in ("«", "»", "„", "“", "”"):
        s = s.replace(ch, '"')
    s = re.sub(r"\s+", " ", s).strip().casefold()
    return s or None


def norm_money(v):
    if v is None or v == "":
        return None
    return f"{float(str(v).replace(' ', '').replace(',', '.')):.2f}"


def norm_code(v):
    if v is None:
        return None
    s = re.sub(r"\s+", "", str(v)).upper().strip()
    return s or None


def norm_doc_type(v):
    if v is None:
        return None
    t = str(v).strip().lower()
    if t in ("рахунок", "invoice"):
        return "invoice"
    if t in ("видаткова накладна", "delivery_note"):
        return "delivery_note"
    return "other"


def classify(exp_norm, act_norm):
    if exp_norm is None and act_norm is None:
        return "correct"
    if exp_norm is None and act_norm is not None:
        return "hallucinated"
    if exp_norm is not None and act_norm is None:
        return "missed"
    return "correct" if exp_norm == act_norm else "error"


def main():
    expected = json.loads(EXPECTED_PATH.read_text(encoding="utf-8"))
    results = {}
    by_variant = defaultdict(lambda: {
        "files": 0, "correct": 0, "error": 0, "missed": 0, "hallucinated": 0,
        "caught": 0, "silent": 0, "decision_ok": 0, "prompt_tokens": 0,
    })

    for key, spec in expected.items():
        img_path = SAMPLES_DIR / key
        if not img_path.exists():
            continue
        print(f"Processing {key}...")
        res = process(img_path.read_bytes())
        doc = res.document or {}
        exp = spec["fields"]

        pairs = [
            ("document_type", norm_doc_type(exp["document_type"]), norm_doc_type(doc.get("document_type"))),
            ("invoice_number", norm_text(exp["number"]), norm_text(doc.get("invoice_number"))),
            ("date", norm_text(exp["date"]), norm_text(doc.get("date"))),
            ("valid_until", norm_text(exp["valid_until"]), norm_text(doc.get("valid_until"))),
            ("supplier.name", norm_text(exp["supplier"]["name"]), norm_text((doc.get("supplier") or {}).get("name"))),
            ("supplier.code", norm_code(exp["supplier"]["code"]), norm_code((doc.get("supplier") or {}).get("code"))),
            ("supplier.iban", norm_code(exp["supplier"]["iban"]), norm_code((doc.get("supplier") or {}).get("iban"))),
            ("buyer.name", norm_text(exp["buyer"]["name"]), norm_text((doc.get("buyer") or {}).get("name"))),
            ("buyer.code", norm_code(exp["buyer"]["code"]), norm_code((doc.get("buyer") or {}).get("code"))),
            ("total_without_vat", norm_money(exp["total_without_vat"]), norm_money(doc.get("total_without_vat"))),
            ("vat", norm_money(exp["vat"]), norm_money(doc.get("vat"))),
            ("total_due", norm_money(exp["total"]), norm_money(doc.get("total_due"))),
        ]

        statuses = [classify(e, a) for _, e, a in pairs]
        err_count = sum(1 for s in statuses if s in ("error", "hallucinated"))
        silent = err_count if res.decision == "auto" else 0
        caught = err_count if (err_count > 0 and res.decision != "auto") else 0

        v = by_variant[spec["variant"]]
        v["files"] += 1
        v["correct"] += statuses.count("correct")
        v["error"] += statuses.count("error")
        v["missed"] += statuses.count("missed")
        v["hallucinated"] += statuses.count("hallucinated")
        v["caught"] += caught
        v["silent"] += silent
        v["decision_ok"] += int(res.decision == spec["expected_decision"])
        v["prompt_tokens"] += res.usage.get("prompt_tokens", 0)

        results[key] = {
            "decision": res.decision,
            "expected_decision": spec["expected_decision"],
            "issues": [i.rule for i in res.issues],
            "document": doc,
            "usage": res.usage,
            "silent_errors": silent,
        }

    OUTPUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SUMMARY BY VARIANT ===")
    for variant, s in by_variant.items():
        print(f"{variant:8s} | files={s['files']} ok={s['correct']} err={s['error']} miss={s['missed']} hall={s['hallucinated']} silent={s['silent']} dec={s['decision_ok']}/{s['files']} tokens={s['prompt_tokens']}")


if __name__ == "__main__":
    main()
