from pathlib import Path
from typing import Optional
from insightface.app import FaceAnalysis

from core.config import (
    DEFAULT_MODEL_NAME,
    DETECTION_SCORE_THRESHOLD,
    DETECTION_SIZE,
    MODEL_PROVIDERS,
)
from core.paths import BASE_DIR

# Default local directory for downloaded model weights (avoids filling C: drive)
DEFAULT_MODELS_ROOT: Path = BASE_DIR / ".insightface"

# Cached instance so the model is initialized once and reused
_FACE_ANALYZER: Optional[FaceAnalysis] = None


def get_face_analyzer(
    model_name: str = DEFAULT_MODEL_NAME,
    providers: Optional[list[str]] = None,
    det_size: tuple[int, int] = DETECTION_SIZE,
    det_thresh: float = DETECTION_SCORE_THRESHOLD,
    models_root: Path = DEFAULT_MODELS_ROOT,
    force_reload: bool = False,
) -> FaceAnalysis:
    """Initialize and return a ready-to-use InsightFace FaceAnalysis instance."""
    global _FACE_ANALYZER

    if _FACE_ANALYZER is not None and not force_reload:
        return _FACE_ANALYZER

    models_root.mkdir(parents=True, exist_ok=True)
    active_providers = providers if providers is not None else MODEL_PROVIDERS

    analyzer = FaceAnalysis(
        name=model_name,
        root=str(models_root),
        providers=active_providers,
    )
    analyzer.prepare(ctx_id=0, det_size=det_size, det_thresh=det_thresh)

    _FACE_ANALYZER = analyzer
    return _FACE_ANALYZER