from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

try:
    from mediapipe import solutions as mp_solutions
except ImportError as exc:
    raise ImportError(
        "This project needs a MediaPipe build with the classic solutions API. "
        "Run: pip install -r requirements.txt"
    ) from exc


Point = Tuple[int, int]


@dataclass(frozen=True)
class HandTrackingResult:
    """Single-frame hand tracking output used by the main game loop."""

    pinch_detected: bool
    is_pinching: bool
    thumb_position: Optional[Point]
    index_position: Optional[Point]
    distance: Optional[float]

    @property
    def hand_detected(self) -> bool:
        return self.thumb_position is not None and self.index_position is not None


class HandTracker:
    """Tracks one hand and turns a thumb-index pinch into one jump event."""

    def __init__(
        self,
        pinch_threshold: float = 75.0,
        min_detection_confidence: float = 0.4,
        min_tracking_confidence: float = 0.4,
    ) -> None:
        self.pinch_threshold = pinch_threshold
        self._was_pinching = False
        self._mp_hands = mp_solutions.hands
        self._mp_draw = mp_solutions.drawing_utils
        self._mp_styles = mp_solutions.drawing_styles
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=0,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process(self, frame_bgr: np.ndarray, draw_landmarks: bool = True) -> HandTrackingResult:
        """Detects a hand in a BGR frame and returns pinch state plus fingertip positions."""
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)
        rgb.flags.writeable = True

        if not results.multi_hand_landmarks:
            self._was_pinching = False
            return HandTrackingResult(False, False, None, None, None)

        landmarks = results.multi_hand_landmarks[0]
        thumb_landmark = landmarks.landmark[4]
        index_landmark = landmarks.landmark[8]

        thumb = (
            int(max(0, min(width - 1, thumb_landmark.x * width))),
            int(max(0, min(height - 1, thumb_landmark.y * height))),
        )
        index = (
            int(max(0, min(width - 1, index_landmark.x * width))),
            int(max(0, min(height - 1, index_landmark.y * height))),
        )
        distance = math.hypot(index[0] - thumb[0], index[1] - thumb[1])
        is_pinching = distance < self.pinch_threshold

        # Rising-edge debounce: only the first pinched frame fires a jump.
        pinch_detected = is_pinching and not self._was_pinching
        self._was_pinching = is_pinching

        if draw_landmarks:
            self._mp_draw.draw_landmarks(
                frame_bgr,
                landmarks,
                self._mp_hands.HAND_CONNECTIONS,
                self._mp_styles.get_default_hand_landmarks_style(),
                self._mp_styles.get_default_hand_connections_style(),
            )
            cv2.circle(frame_bgr, thumb, 8, (0, 220, 255), -1)
            cv2.circle(frame_bgr, index, 8, (255, 180, 0), -1)
            cv2.line(frame_bgr, thumb, index, (255, 255, 255), 2)

        return HandTrackingResult(pinch_detected, is_pinching, thumb, index, distance)

    def close(self) -> None:
        self._hands.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()
