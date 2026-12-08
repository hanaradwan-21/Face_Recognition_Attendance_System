from pathlib import Path

# Project root directory (core/paths.py -> core/ -> project root)
BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Main project directories
CORE_DIR: Path = BASE_DIR / "core"
APP_DIR: Path = BASE_DIR / "app"
TOOLS_DIR: Path = BASE_DIR / "tools"
DATA_DIR: Path = BASE_DIR / "data"
DOCS_DIR: Path = BASE_DIR / "docs"
TESTS_DIR: Path = BASE_DIR / "tests"

# Data subdirectories
ENROLLED_DIR: Path = DATA_DIR / "enrolled"
EMBEDDINGS_DIR: Path = DATA_DIR / "embeddings"
SAMPLES_DIR: Path = DATA_DIR / "samples"

# Core runtime data files
STUDENTS_FILE: Path = DATA_DIR / "students.json"
ATTENDANCE_FILE: Path = DATA_DIR / "attendance.csv"
FACE_DB_FILE: Path = EMBEDDINGS_DIR / "face_db.pkl"


def ensure_directories() -> None:
    """Create required local runtime directories if they do not exist."""
    for directory in (
        DATA_DIR,
        ENROLLED_DIR,
        EMBEDDINGS_DIR,
        SAMPLES_DIR,
        DOCS_DIR,
        TESTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)