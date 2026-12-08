# Face model and detection settings
DEFAULT_MODEL_NAME: str = "buffalo_l"
MODEL_PROVIDERS: list[str] = ["CPUExecutionProvider"]
DETECTION_SIZE: tuple[int, int] = (640, 640)
DETECTION_SCORE_THRESHOLD: float = 0.5

# Face matching and recognition settings
SIMILARITY_THRESHOLD: float = 0.45
UNKNOWN_LABEL: str = "Unknown"

# Camera and image enrollment settings
DEFAULT_CAMERA_INDEX: int = 0
MIN_ENROLLMENT_IMAGES: int = 3
SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp")

# Attendance logging settings
ATTENDANCE_COOLDOWN_SECONDS: int = 60
ATTENDANCE_COLUMNS: list[str] = ["student_id", "name", "date", "time", "similarity"]