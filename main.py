from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Optional

import cv2

from game import FlappyGame
from hand_tracker import HandTracker, HandTrackingResult


WINDOW_NAME = "AR Flappy Bird"


def draw_gesture_overlay(frame, hand: HandTrackingResult) -> None:
    if not hand.hand_detected or hand.thumb_position is None or hand.index_position is None:
        cv2.putText(
            frame,
            "HAND NOT FOUND - show full palm to camera",
            (16, frame.shape[0] - 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 80, 255),
            2,
            cv2.LINE_AA,
        )
        return

    color = (0, 255, 0) if hand.is_pinching else (0, 220, 255)
    cv2.line(frame, hand.thumb_position, hand.index_position, color, 4)
    cv2.circle(frame, hand.thumb_position, 12, (0, 220, 255), -1)
    cv2.circle(frame, hand.thumb_position, 14, (255, 255, 255), 2)
    cv2.circle(frame, hand.index_position, 12, (255, 180, 0), -1)
    cv2.circle(frame, hand.index_position, 14, (255, 255, 255), 2)


def draw_hud(frame, game: FlappyGame, fps: float, hand: HandTrackingResult, pinch_threshold: float) -> None:
    status = "PINCH" if hand.is_pinching else "OPEN"
    distance_text = "--" if hand.distance is None else f"{hand.distance:.0f}px"
    hand_text = "FOUND" if hand.hand_detected else "NOT FOUND"

    lines = [
        f"Score: {game.score}",
        f"FPS: {fps:.1f}",
        f"Hand: {hand_text}",
        f"Gesture: {status}",
        f"Pinch distance: {distance_text}",
        f"Threshold: {pinch_threshold:.0f}px",
    ]

    x, y = 16, 34
    line_height = 30
    panel_width = 310
    panel_height = line_height * len(lines) + 18

    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_width, 8 + panel_height), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(overlay, 0.45, frame, 0.55, 0)

    for i, line in enumerate(lines):
        color = (0, 230, 255) if line.endswith("PINCH") else (255, 255, 255)
        cv2.putText(
            frame,
            line,
            (x, y + i * line_height),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )


def open_camera(camera_index: int = 0) -> Optional[cv2.VideoCapture]:
    capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not capture.isOpened():
        capture.release()
        capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        return None

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return capture


def main() -> int:
    base_dir = Path(__file__).resolve().parent
    assets_dir = base_dir / "assets"

    capture = open_camera(0)
    if capture is None:
        print("Error: Could not open webcam. Check camera permissions or try another camera index.")
        return 1

    ok, frame = capture.read()
    if not ok or frame is None:
        capture.release()
        print("Error: Webcam opened but did not return a frame.")
        return 1

    frame = cv2.flip(frame, 1)
    height, width = frame.shape[:2]
    game = FlappyGame(width, height, assets_dir)

    previous_time = time.perf_counter()
    fps = 0.0

    try:
        with HandTracker(pinch_threshold=85.0) as tracker:
            while True:
                ok, frame = capture.read()
                if not ok or frame is None:
                    print("Warning: Failed to read frame from webcam.")
                    break

                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                game.resize(width, height)

                now = time.perf_counter()
                dt = max(0.001, now - previous_time)
                previous_time = now
                instantaneous_fps = 1.0 / dt
                fps = instantaneous_fps if fps == 0.0 else (fps * 0.9 + instantaneous_fps * 0.1)

                hand = tracker.process(frame, draw_landmarks=False)
                if hand.pinch_detected:
                    game.jump()

                game.update(dt)
                game.draw(frame)
                draw_gesture_overlay(frame, hand)
                draw_hud(frame, game, fps, hand, tracker.pinch_threshold)

                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break
                if key in (ord("r"), ord("R")):
                    game.reset()
                if key == ord(" "):
                    game.jump()
                if key in (ord("+"), ord("=")):
                    tracker.pinch_threshold = min(160.0, tracker.pinch_threshold + 5.0)
                if key in (ord("-"), ord("_")):
                    tracker.pinch_threshold = max(15.0, tracker.pinch_threshold - 5.0)
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        capture.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
