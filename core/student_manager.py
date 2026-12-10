import json
import shutil
from pathlib import Path
from typing import Any, Optional

from core.config import MIN_ENROLLMENT_IMAGES, SUPPORTED_IMAGE_EXTENSIONS
from core.paths import ENROLLED_DIR, STUDENTS_FILE, ensure_directories


def load_students(students_file: Path = STUDENTS_FILE) -> dict[str, dict[str, Any]]:
    """Load registered students keyed by student_id from JSON storage."""
    ensure_directories()

    if not students_file.exists():
        return {}

    raw_text = students_file.read_text(encoding="utf-8").strip()
    if not raw_text:
        return {}

    data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError("Invalid students database format: expected a JSON object.")

    return data


def save_students(
    students: dict[str, dict[str, Any]],
    students_file: Path = STUDENTS_FILE,
) -> None:
    """Persist students dictionary to JSON storage."""
    ensure_directories()
    students_file.write_text(
        json.dumps(students, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def get_student_images_dir(
    student_id: str,
    enrolled_dir: Path = ENROLLED_DIR,
) -> Path:
    """Return the dedicated enrollment image folder for a given student_id."""
    clean_id = student_id.strip()
    if not clean_id:
        raise ValueError("student_id cannot be empty.")
    return enrolled_dir / clean_id


def list_student_images(
    student_id: str,
    enrolled_dir: Path = ENROLLED_DIR,
    extensions: tuple[str, ...] = SUPPORTED_IMAGE_EXTENSIONS,
) -> list[Path]:
    """List valid enrollment image files for a student sorted by filename."""
    student_dir = get_student_images_dir(student_id, enrolled_dir=enrolled_dir)
    if not student_dir.exists():
        return []

    allowed_ext = {ext.lower() for ext in extensions}
    images = [
        path
        for path in student_dir.iterdir()
        if path.is_file() and path.suffix.lower() in allowed_ext
    ]
    return sorted(images, key=lambda p: p.name.lower())


def add_student(
    student_id: str,
    name: str,
    extra_info: Optional[dict[str, Any]] = None,
    students_file: Path = STUDENTS_FILE,
    enrolled_dir: Path = ENROLLED_DIR,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Add a new student record and create their enrollment image directory."""
    clean_id = student_id.strip()
    clean_name = name.strip()

    if not clean_id:
        raise ValueError("student_id cannot be empty.")
    if not clean_name:
        raise ValueError("Student name cannot be empty.")

    students = load_students(students_file=students_file)
    if clean_id in students and not overwrite:
        raise KeyError(f"Student '{clean_id}' already exists.")

    student_dir = get_student_images_dir(clean_id, enrolled_dir=enrolled_dir)
    student_dir.mkdir(parents=True, exist_ok=True)

    record: dict[str, Any] = {
        "student_id": clean_id,
        "name": clean_name,
        "images_dir": str(student_dir),
    }
    if extra_info:
        record.update(extra_info)

    students[clean_id] = record
    save_students(students, students_file=students_file)
    return record


def get_student(
    student_id: str,
    students_file: Path = STUDENTS_FILE,
) -> Optional[dict[str, Any]]:
    """Return a student record by student_id, or None if not found."""
    clean_id = student_id.strip()
    if not clean_id:
        return None
    students = load_students(students_file=students_file)
    return students.get(clean_id)


def is_student_ready_for_enrollment(
    student_id: str,
    min_images: int = MIN_ENROLLMENT_IMAGES,
    students_file: Path = STUDENTS_FILE,
    enrolled_dir: Path = ENROLLED_DIR,
) -> bool:
    """Check whether a student exists and has at least min_images valid photos."""
    if get_student(student_id, students_file=students_file) is None:
        return False
    return len(list_student_images(student_id, enrolled_dir=enrolled_dir)) >= min_images


# ---------------------------------------------------------------------------
# Added: saving images and deleting students
# ---------------------------------------------------------------------------

def save_student_image(
    student_id: str,
    image_bytes: bytes,
    extension: str = ".jpg",
    enrolled_dir: Path = ENROLLED_DIR,
) -> Path:
    """Save one enrollment image into the student's folder and return its path.

    Files are named img_001.jpg, img_002.jpg, ... without overwriting old ones.
    """
    student_dir = get_student_images_dir(student_id, enrolled_dir=enrolled_dir)
    student_dir.mkdir(parents=True, exist_ok=True)

    ext = extension.lower()
    if not ext.startswith("."):
        ext = f".{ext}"

    index = len(list_student_images(student_id, enrolled_dir=enrolled_dir)) + 1
    path = student_dir / f"img_{index:03d}{ext}"
    while path.exists():
        index += 1
        path = student_dir / f"img_{index:03d}{ext}"

    path.write_bytes(image_bytes)
    return path


def delete_student(
    student_id: str,
    students_file: Path = STUDENTS_FILE,
    enrolled_dir: Path = ENROLLED_DIR,
) -> bool:
    """Delete a student record and their image folder. Returns False if unknown."""
    clean_id = student_id.strip()
    students = load_students(students_file=students_file)
    if clean_id not in students:
        return False

    del students[clean_id]
    save_students(students, students_file=students_file)

    student_dir = get_student_images_dir(clean_id, enrolled_dir=enrolled_dir)
    shutil.rmtree(student_dir, ignore_errors=True)
    return True