"""Face engine: embedding extraction, face database, and matching.

Face DB format (saved to FACE_DB_FILE as a pickle):
    {
        "<student_id>": {
            "name": str,
            "embedding": np.ndarray,   # shape (512,), L2-normalized
            "num_images": int,         # number of images actually used
        },
        ...
    }
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np

from core.config import (
    MIN_ENROLLMENT_IMAGES,
    SIMILARITY_THRESHOLD,
    SUPPORTED_IMAGE_EXTENSIONS,
    UNKNOWN_LABEL,
)
from core.model_provider import get_face_analyzer
from core.paths import FACE_DB_FILE, ensure_directories
from core.student_manager import list_student_images, load_students

FaceDB = dict[str, dict]


@dataclass
class FaceMatch:
    """Result of recognizing one face in a frame."""

    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    student_id: Optional[str]  # None when the face is unknown
    name: str
    similarity: float
    landmarks_68: Optional[np.ndarray] = None  # (68, 3) points, used by liveness
    yaw: Optional[float] = None  # head yaw in degrees, used by liveness

    @property
    def is_known(self) -> bool:
        return self.student_id is not None


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def read_image(path: Path) -> Optional[np.ndarray]:
    """Read an image as BGR. Works with non-ASCII (e.g. Arabic) Windows paths."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        return None


def list_image_files(folder: Path) -> list[Path]:
    """Return supported image files inside a folder, sorted by name."""
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )


# ---------------------------------------------------------------------------
# Embedding extraction
# ---------------------------------------------------------------------------

def _face_area(face) -> float:
    x1, y1, x2, y2 = face.bbox
    return float((x2 - x1) * (y2 - y1))


def extract_embedding(image_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Return the normalized embedding of the largest face, or None if no face."""
    faces = get_face_analyzer().get(image_bgr)
    if not faces:
        return None
    face = max(faces, key=_face_area)
    return np.asarray(face.normed_embedding, dtype=np.float32)


def build_student_embedding(
    image_paths: Iterable[Path],
) -> tuple[Optional[np.ndarray], int]:
    """Average the embeddings of a student's images into one normalized vector.

    Returns (embedding, valid_image_count). The embedding is None when fewer
    than MIN_ENROLLMENT_IMAGES images contain a detectable face.
    """
    embeddings: list[np.ndarray] = []
    for path in image_paths:
        image = read_image(Path(path))
        if image is None:
            continue
        emb = extract_embedding(image)
        if emb is not None:
            embeddings.append(emb)

    if len(embeddings) < MIN_ENROLLMENT_IMAGES:
        return None, len(embeddings)

    mean = np.mean(embeddings, axis=0)
    norm = np.linalg.norm(mean)
    if norm == 0:
        return None, len(embeddings)
    return (mean / norm).astype(np.float32), len(embeddings)


# ---------------------------------------------------------------------------
# Face database
# ---------------------------------------------------------------------------

def build_face_db(
    students: dict[str, dict],
) -> tuple[FaceDB, dict[str, int]]:
    """Build the face DB from enrolled students.

    `students` maps student_id -> {"name": str, "images": [Path, ...]}.
    Returns (face_db, skipped) where `skipped` maps student_id -> number of
    valid images found, for students that did not reach MIN_ENROLLMENT_IMAGES.
    """
    face_db: FaceDB = {}
    skipped: dict[str, int] = {}

    for student_id, info in students.items():
        embedding, valid_count = build_student_embedding(info["images"])
        if embedding is None:
            skipped[student_id] = valid_count
            continue
        face_db[student_id] = {
            "name": info["name"],
            "embedding": embedding,
            "num_images": valid_count,
        }
    return face_db, skipped


def rebuild_face_db() -> tuple[FaceDB, dict[str, int]]:
    """Rebuild the face DB from every student in students.json and save it.

    Returns (face_db, skipped) like build_face_db().
    """
    students = {
        student_id: {
            "name": record["name"],
            "images": list_student_images(student_id),
        }
        for student_id, record in load_students().items()
    }
    face_db, skipped = build_face_db(students)
    save_face_db(face_db)
    return face_db, skipped


def save_face_db(face_db: FaceDB, path: Path = FACE_DB_FILE) -> None:
    ensure_directories()
    with open(path, "wb") as f:
        pickle.dump(face_db, f)


def load_face_db(path: Path = FACE_DB_FILE) -> FaceDB:
    """Load the face DB, or return an empty dict if it does not exist yet."""
    if not path.exists():
        return {}
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

def match_embedding(
    embedding: np.ndarray,
    face_db: FaceDB,
    threshold: float = SIMILARITY_THRESHOLD,
) -> tuple[Optional[str], str, float]:
    """Find the closest student by cosine similarity.

    Returns (student_id, name, similarity). If the best similarity is below
    the threshold, student_id is None and name is UNKNOWN_LABEL.
    """
    if not face_db:
        return None, UNKNOWN_LABEL, 0.0

    ids = list(face_db.keys())
    matrix = np.stack([face_db[i]["embedding"] for i in ids])  # (N, 512)
    similarities = matrix @ embedding  # both sides are L2-normalized
    best = int(np.argmax(similarities))
    best_sim = float(similarities[best])

    if best_sim >= threshold:
        return ids[best], face_db[ids[best]]["name"], best_sim
    return None, UNKNOWN_LABEL, best_sim


def recognize_frame(
    frame_bgr: np.ndarray,
    face_db: FaceDB,
    threshold: float = SIMILARITY_THRESHOLD,
) -> list[FaceMatch]:
    """Detect all faces in a frame and match each one against the face DB."""
    results: list[FaceMatch] = []
    for face in get_face_analyzer().get(frame_bgr):
        emb = np.asarray(face.normed_embedding, dtype=np.float32)
        student_id, name, sim = match_embedding(emb, face_db, threshold)
        x1, y1, x2, y2 = (int(v) for v in face.bbox)

        landmarks = getattr(face, "landmark_3d_68", None)
        pose = getattr(face, "pose", None)  # [pitch, yaw, roll] in degrees
        yaw = float(pose[1]) if pose is not None else None

        results.append(
            FaceMatch(
                (x1, y1, x2, y2), student_id, name, sim,
                landmarks_68=landmarks, yaw=yaw,
            )
        )
    return results


def draw_matches(frame_bgr: np.ndarray, matches: list[FaceMatch]) -> np.ndarray:
    """Draw boxes and labels on a frame (green = known, red = unknown).

    Note: cv2.putText cannot render Arabic, so Arabic names show as '?'.
    Show Arabic names in the Streamlit UI instead of on the frame.
    """
    for m in matches:
        color = (0, 200, 0) if m.is_known else (0, 0, 255)
        x1, y1, x2, y2 = m.bbox
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)
        label = f"{m.name} {m.similarity:.2f}"
        cv2.putText(frame_bgr, label, (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return frame_bgr