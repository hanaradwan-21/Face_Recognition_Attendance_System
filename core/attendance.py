"""Attendance logging: write recognized students to CSV and prevent duplicates."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Optional

from core.config import ATTENDANCE_COLUMNS, ATTENDANCE_COOLDOWN_SECONDS
from core.paths import ATTENDANCE_FILE, ensure_directories

DATE_FORMAT = "%Y-%m-%d"
TIME_FORMAT = "%H:%M:%S"

# student_id -> datetime of the last saved record (avoids re-reading the CSV
# on every video frame)
_LAST_MARKED: dict[str, datetime] = {}


def _ensure_file(path: Path) -> None:
    """Create the CSV with its header row if it does not exist yet."""
    ensure_directories()
    if not path.exists():
        # utf-8-sig so Excel displays Arabic names correctly
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow(ATTENDANCE_COLUMNS)


def read_attendance(
    path: Path = ATTENDANCE_FILE,
    name_filter: Optional[str] = None,
    date: Optional[str] = None,
) -> list[dict[str, str]]:
    """Read attendance records, newest first.

    name_filter: case-insensitive substring match on the student name.
    date: exact date string in YYYY-MM-DD format.
    """
    _ensure_file(path)
    with open(path, "r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    if name_filter:
        needle = name_filter.strip().lower()
        rows = [r for r in rows if needle in r.get("name", "").lower()]
    if date:
        rows = [r for r in rows if r.get("date") == date]

    return list(reversed(rows))


def _get_last_marked(student_id: str, path: Path) -> Optional[datetime]:
    """Last time this student was recorded (cache first, then the CSV)."""
    if student_id in _LAST_MARKED:
        return _LAST_MARKED[student_id]

    # read_attendance returns newest first, so the first match is the latest
    for row in read_attendance(path):
        if row.get("student_id") == student_id:
            try:
                last = datetime.strptime(
                    f"{row['date']} {row['time']}",
                    f"{DATE_FORMAT} {TIME_FORMAT}",
                )
            except (KeyError, ValueError):
                return None
            _LAST_MARKED[student_id] = last
            return last
    return None


def is_on_cooldown(
    student_id: str,
    cooldown_seconds: int = ATTENDANCE_COOLDOWN_SECONDS,
    path: Path = ATTENDANCE_FILE,
    now: Optional[datetime] = None,
) -> bool:
    """True if the student was recorded recently (no new record allowed yet)."""
    now = now or datetime.now()
    last = _get_last_marked(student_id, path)
    return last is not None and (now - last).total_seconds() < cooldown_seconds


def mark_attendance(
    student_id: str,
    name: str,
    similarity: float,
    cooldown_seconds: int = ATTENDANCE_COOLDOWN_SECONDS,
    path: Path = ATTENDANCE_FILE,
    now: Optional[datetime] = None,
) -> bool:
    """Record attendance unless the student was already recorded recently.

    Returns True if a new record was written, False if skipped (cooldown).
    """
    now = now or datetime.now()
    _ensure_file(path)

    last = _get_last_marked(student_id, path)
    if last is not None and (now - last).total_seconds() < cooldown_seconds:
        return False

    row = {
        "student_id": student_id,
        "name": name,
        "date": now.strftime(DATE_FORMAT),
        "time": now.strftime(TIME_FORMAT),
        "similarity": f"{similarity:.3f}",
    }
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        csv.DictWriter(f, fieldnames=ATTENDANCE_COLUMNS).writerow(row)

    _LAST_MARKED[student_id] = now
    return True


def reset_cooldown_cache() -> None:
    """Clear the in-memory cooldown cache (useful after deleting the CSV)."""
    _LAST_MARKED.clear()