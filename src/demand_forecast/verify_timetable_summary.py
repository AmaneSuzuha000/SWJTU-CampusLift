"""Optional local provenance check of the aggregated timetable summary.

The raw timetable export is intentionally excluded from Git (privacy boundary).
When a local raw export is available, this script recomputes the aggregate wave
shares and verifies that the committed zero-PII summary matches. It never copies
raw rows or personal fields into the result artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

from demand_forecast import dorm_tidal_demand as dtd

REPO = Path(__file__).resolve().parents[2]
OUT_PATH = REPO / "results" / "baseline" / "data_provenance_check.json"
COMPARE_KEYS = (
    "n_rows",
    "morning_departure",
    "lunch_return_waves",
    "afternoon_departure",
    "evening_waves",
    "dorm_to_academic_walk_times",
    "dorm_walk_times",
)


def verify_committed_summary(raw_path: Path | None = None) -> dict[str, Any]:
    raw = Path(raw_path) if raw_path is not None else dtd.TIMETABLE_PATH
    committed_path = dtd.OUT_SUMMARY
    committed = json.loads(committed_path.read_text(encoding="utf-8"))
    payload: dict[str, Any] = {
        "committed_summary": str(committed_path.relative_to(REPO)).replace("\\", "/"),
        "committed_n_rows": int(committed.get("n_rows", 0)),
        "raw_export_available_locally": bool(raw.is_file()),
        "raw_export_committed_to_git": False,
        "privacy_note": (
            "Raw timetable exports remain outside version control. This audit records only "
            "aggregate counts, hashes, and field-agreement booleans."
        ),
    }
    if raw.is_file():
        digest = hashlib.sha256(raw.read_bytes()).hexdigest()
        old_tt, old_out = dtd.TIMETABLE_PATH, dtd.OUT_SUMMARY
        tmp_path = Path(tempfile.gettempdir()) / "campuslift_tidal_summary_verify.json"
        try:
            dtd.TIMETABLE_PATH = raw
            dtd.OUT_SUMMARY = tmp_path
            recomputed = dtd.extract_tidal_summary(week=int(committed.get("week", 6)))
        finally:
            dtd.TIMETABLE_PATH = old_tt
            dtd.OUT_SUMMARY = old_out
        mismatches = [k for k in COMPARE_KEYS if recomputed.get(k) != committed.get(k)]
        payload.update({
            "raw_export_filename": raw.name,
            "raw_export_sha256": digest,
            "recomputed_n_rows": int(recomputed.get("n_rows", 0)),
            "recomputed_fields_match_committed": bool(not mismatches),
            "mismatched_fields": mismatches,
            "checked_fields": list(COMPARE_KEYS),
            "status": "verified_match" if not mismatches else "mismatch",
        })
    else:
        payload.update({
            "raw_export_filename": None,
            "raw_export_sha256": None,
            "recomputed_n_rows": None,
            "recomputed_fields_match_committed": None,
            "mismatched_fields": [],
            "checked_fields": [],
            "status": "raw_absent_using_committed_summary",
        })
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Preserve an existing verified audit when the raw export is absent in a fresh clone.
    if raw.is_file() or not OUT_PATH.exists():
        OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify committed tidal summary against an optional local raw export")
    ap.add_argument("--raw", type=Path, default=None, help="Optional local raw timetable JSONL path")
    args = ap.parse_args()
    payload = verify_committed_summary(args.raw)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"written -> {OUT_PATH}")


if __name__ == "__main__":
    main()
