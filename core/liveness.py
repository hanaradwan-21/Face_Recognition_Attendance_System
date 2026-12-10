"""Active liveness check (challenge-response) against presentation attacks.

Before attendance is recorded, the system asks the person to do something a
printed photo or a still image on a phone cannot do:
  - "blink": detected with the Eye Aspect Ratio (EAR) on 68 facial landmarks
  - "turn_head": detected by a change in head yaw

The challenge is picked at random, and progress only counts while the SAME
recognized student stays in front of the camera.

Limitation: this stops photo attacks, but a good video replay of the person
doing the right action could still pass. Document this in your report as a
known limitation (see ISO/IEC 30107 on presentation attack detection).
"""

from __future__ import annotations

import random
import time
from typing import Optional

import numpy as np

from core.face_engine import FaceMatch

CHALLENGE_TIMEOUT_S: float = 10.0
CHALLENGES: tuple[str, ...] = ("blink", "turn_head")

# Blink detection
MIN_EAR_SAMPLES: int = 5        # frames needed before judging "open" level
EAR_CLOSED_RATIO: float = 0.7   # eye counts as closed below 70% of open level

# Head turn detection
YAW_DELTA_DEG: float = 20.0     # required change from the starting yaw
YAW_BASELINE_SAMPLES: int = 3


def _eye_ear(eye: np.ndarray) -> float:
    """EAR for 6 eye points: (|p1-p5| + |p2-p4|) / (2 * |p0-p3|)."""
    a = np.linalg.norm(eye[1] - eye[5])
    b = np.linalg.norm(eye[2] - eye[4])
    c = np.linalg.norm(eye[0] - eye[3])
    return float((a + b) / (2.0 * c)) if c > 0 else 0.0


def eye_aspect_ratio(landmarks_68: np.ndarray) -> float:
    """Average EAR of both eyes using the standard 68-point layout."""
    pts = np.asarray(landmarks_68)[:, :2]
    return (_eye_ear(pts[36:42]) + _eye_ear(pts[42:48])) / 2.0


class LivenessChallenge:
    RUNNING = "running"
    PASSED = "passed"
    FAILED = "failed"

    def __init__(
        self,
        student_id: str,
        kind: Optional[str] = None,
        timeout: float = CHALLENGE_TIMEOUT_S,
    ) -> None:
        self.student_id = student_id
        self.kind = kind or random.choice(CHALLENGES)
        self.timeout = timeout
        self.started = time.time()
        self.status = self.RUNNING

        self._ears: list[float] = []
        self._was_closed = False
        self._yaws: list[float] = []
        self._baseline_yaw: Optional[float] = None

    @property
    def instruction(self) -> str:
        if self.kind == "blink":
            return "Liveness check: please BLINK"
        return "Liveness check: turn your head to either side"

    @property
    def seconds_left(self) -> float:
        return max(0.0, self.timeout - (time.time() - self.started))

    def update(self, match: Optional[FaceMatch]) -> str:
        """Feed the current frame's match for the student being checked.

        Pass None when that student is not visible. Returns the status.
        """
        if self.status != self.RUNNING:
            return self.status

        if time.time() - self.started > self.timeout:
            self.status = self.FAILED
            return self.status

        if match is not None and match.student_id == self.student_id:
            if self.kind == "blink":
                self._update_blink(match)
            else:
                self._update_turn(match)
        return self.status

    def _update_blink(self, match: FaceMatch) -> None:
        if match.landmarks_68 is None:
            return
        ear = eye_aspect_ratio(match.landmarks_68)
        self._ears.append(ear)
        if len(self._ears) < MIN_EAR_SAMPLES:
            return

        open_level = float(np.percentile(self._ears, 90))
        closed = ear < open_level * EAR_CLOSED_RATIO
        if self._was_closed and not closed:  # closed -> open = a blink
            self.status = self.PASSED
        self._was_closed = closed

    def _update_turn(self, match: FaceMatch) -> None:
        if match.yaw is None:
            return
        self._yaws.append(match.yaw)
        if self._baseline_yaw is None:
            if len(self._yaws) >= YAW_BASELINE_SAMPLES:
                self._baseline_yaw = float(np.median(self._yaws))
            return
        if abs(match.yaw - self._baseline_yaw) >= YAW_DELTA_DEG:
            self.status = self.PASSED