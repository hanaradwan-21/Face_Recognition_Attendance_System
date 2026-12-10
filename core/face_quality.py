"""Image quality checks for face enrollment.

Bad enrollment photos (blurry, tiny, side-view, several people) directly lower
recognition accuracy, so each photo is checked before it is saved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from core.model_provider import get_face_analyzer

# Tunable thresholds
MIN_DET_SCORE: float = 0.6      # detector confidence
MIN_FACE_WIDTH: int = 80        # face box width in pixels
MIN_SHARPNESS: float = 60.0     # variance of Laplacian on a normalized crop
MAX_ABS_YAW: float = 30.0       # degrees away from facing the camera

_SHARPNESS_SIZE = (160, 160)


@dataclass
class QualityResult:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    det_score: float = 0.0
    face_width: int = 0
    sharpness: float = 0.0
    yaw: Optional[float] = None


def _sharpness(image_bgr: np.ndarray, bbox) -> float:
    """Blur measure on the face crop (higher = sharper)."""
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in bbox)
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(cv2.resize(crop, _SHARPNESS_SIZE), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def assess_image(image_bgr: np.ndarray) -> QualityResult:
    """Check whether an image is good enough to enroll a student."""
    faces = get_face_analyzer().get(image_bgr)
    if not faces:
        return QualityResult(False, ["No face detected"])
    if len(faces) > 1:
        return QualityResult(
            False, [f"{len(faces)} faces detected (only one person allowed)"]
        )

    face = faces[0]
    x1, _, x2, _ = face.bbox
    width = int(x2 - x1)
    score = float(face.det_score)
    sharp = _sharpness(image_bgr, face.bbox)
    pose = getattr(face, "pose", None)
    yaw = float(pose[1]) if pose is not None else None

    reasons: list[str] = []
    if score < MIN_DET_SCORE:
        reasons.append(f"Low face confidence ({score:.2f})")
    if width < MIN_FACE_WIDTH:
        reasons.append(f"Face too small ({width}px, need {MIN_FACE_WIDTH}px+)")
    if sharp < MIN_SHARPNESS:
        reasons.append("Image is blurry")
    if yaw is not None and abs(yaw) > MAX_ABS_YAW:
        reasons.append("Face is not looking at the camera")

    return QualityResult(
        ok=not reasons,
        reasons=reasons,
        det_score=score,
        face_width=width,
        sharpness=sharp,
        yaw=yaw,
    )


def assess_image_bytes(data: bytes) -> QualityResult:
    """Same as assess_image, for raw bytes (uploaded file or camera photo)."""
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return QualityResult(False, ["Could not read the image"])
    return assess_image(image)