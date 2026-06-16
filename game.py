from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


Color = Tuple[int, int, int]


def load_image(path: Path) -> Optional[np.ndarray]:
    """Loads an image with alpha when possible; returns None when the file is missing."""
    if not path.exists():
        return None
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return image if image is not None else None


def overlay_image(frame: np.ndarray, image: np.ndarray, x: int, y: int) -> None:
    """Alpha-composites image onto frame at x/y, clipping cleanly at frame edges."""
    frame_h, frame_w = frame.shape[:2]
    img_h, img_w = image.shape[:2]

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(frame_w, x + img_w)
    y2 = min(frame_h, y + img_h)
    if x1 >= x2 or y1 >= y2:
        return

    img_x1 = x1 - x
    img_y1 = y1 - y
    img_x2 = img_x1 + (x2 - x1)
    img_y2 = img_y1 + (y2 - y1)

    roi = frame[y1:y2, x1:x2]
    sprite = image[img_y1:img_y2, img_x1:img_x2]

    if sprite.shape[2] == 4:
        alpha = sprite[:, :, 3:4].astype(np.float32) / 255.0
        roi[:] = (alpha * sprite[:, :, :3] + (1.0 - alpha) * roi).astype(np.uint8)
    else:
        roi[:] = sprite[:, :, :3]


@dataclass
class Bird:
    x: int
    y: float
    radius: int = 22
    velocity: float = 0.0
    gravity: float = 0.8
    jump_strength: float = -10.0
    sprite: Optional[np.ndarray] = None

    def reset(self, frame_height: int) -> None:
        self.y = frame_height / 2
        self.velocity = 0.0

    def jump(self) -> None:
        self.velocity = self.jump_strength

    def update(self, frame_height: int, time_scale: float) -> None:
        self.velocity += self.gravity * time_scale
        self.y += self.velocity * time_scale
        self.y = max(self.radius, min(frame_height - self.radius, self.y))

    @property
    def rect(self) -> Tuple[int, int, int, int]:
        return (
            self.x - self.radius,
            int(self.y) - self.radius,
            self.x + self.radius,
            int(self.y) + self.radius,
        )

    def draw(self, frame: np.ndarray) -> None:
        if self.sprite is not None:
            size = self.radius * 2
            sprite = cv2.resize(self.sprite, (size, size), interpolation=cv2.INTER_AREA)
            overlay_image(frame, sprite, self.x - self.radius, int(self.y) - self.radius)
            return

        center = (self.x, int(self.y))
        cv2.circle(frame, center, self.radius, (0, 210, 255), -1)
        cv2.circle(frame, (self.x + 8, int(self.y) - 8), 5, (255, 255, 255), -1)
        cv2.circle(frame, (self.x + 10, int(self.y) - 8), 2, (0, 0, 0), -1)
        beak = np.array(
            [(self.x + self.radius - 2, int(self.y)), (self.x + self.radius + 18, int(self.y) - 7), (self.x + self.radius + 18, int(self.y) + 7)],
            np.int32,
        )
        cv2.fillPoly(frame, [beak], (0, 140, 255))
        cv2.ellipse(frame, (self.x - 8, int(self.y) + 2), (12, 8), 20, 0, 360, (0, 160, 230), -1)


@dataclass
class Pipe:
    x: float
    gap_y: int
    width: int
    gap_height: int
    speed: float
    scored: bool = False
    sprite: Optional[np.ndarray] = None

    def update(self, time_scale: float) -> None:
        self.x -= self.speed * time_scale

    def is_off_screen(self) -> bool:
        return self.x + self.width < 0

    def passed_bird(self, bird_x: int) -> bool:
        return not self.scored and self.x + self.width < bird_x

    def collides_with(self, bird: Bird, frame_height: int) -> bool:
        bird_left, bird_top, bird_right, bird_bottom = bird.rect
        pipe_left = int(self.x)
        pipe_right = int(self.x + self.width)
        top_bottom = self.gap_y - self.gap_height // 2
        bottom_top = self.gap_y + self.gap_height // 2

        overlaps_x = bird_right > pipe_left and bird_left < pipe_right
        hits_top_pipe = bird_top < top_bottom
        hits_bottom_pipe = bird_bottom > bottom_top
        hits_bounds = bird_top <= 0 or bird_bottom >= frame_height
        return hits_bounds or (overlaps_x and (hits_top_pipe or hits_bottom_pipe))

    def draw(self, frame: np.ndarray) -> None:
        height = frame.shape[0]
        x = int(self.x)
        top_bottom = self.gap_y - self.gap_height // 2
        bottom_top = self.gap_y + self.gap_height // 2

        if self.sprite is not None:
            self._draw_sprite_pipe(frame, x, 0, top_bottom, flip=True)
            self._draw_sprite_pipe(frame, x, bottom_top, height - bottom_top, flip=False)
            return

        pipe_color: Color = (80, 210, 90)
        rim_color: Color = (40, 150, 60)
        cv2.rectangle(frame, (x, 0), (x + self.width, top_bottom), pipe_color, -1)
        cv2.rectangle(frame, (x - 5, top_bottom - 24), (x + self.width + 5, top_bottom), rim_color, -1)
        cv2.rectangle(frame, (x, bottom_top), (x + self.width, height), pipe_color, -1)
        cv2.rectangle(frame, (x - 5, bottom_top), (x + self.width + 5, bottom_top + 24), rim_color, -1)
        cv2.rectangle(frame, (x, 0), (x + self.width, top_bottom), (25, 95, 35), 2)
        cv2.rectangle(frame, (x, bottom_top), (x + self.width, height), (25, 95, 35), 2)

    def _draw_sprite_pipe(self, frame: np.ndarray, x: int, y: int, pipe_height: int, flip: bool) -> None:
        if pipe_height <= 0 or self.sprite is None:
            return
        sprite = cv2.resize(self.sprite, (self.width, pipe_height), interpolation=cv2.INTER_AREA)
        if flip:
            sprite = cv2.flip(sprite, 0)
        overlay_image(frame, sprite, x, y)


class FlappyGame:
    """Flappy Bird rules and rendering on top of a webcam frame."""

    def __init__(self, frame_width: int, frame_height: int, assets_dir: Path) -> None:
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.assets_dir = assets_dir
        self.bird_sprite = load_image(assets_dir / "bird.png")
        self.pipe_sprite = load_image(assets_dir / "pipe.png")
        self.bg_sprite = load_image(assets_dir / "bg.png")

        self.bird = Bird(x=max(80, frame_width // 5), y=frame_height / 2, sprite=self.bird_sprite)
        self.pipes: List[Pipe] = []
        self.score = 0
        self.game_over = False

        self.pipe_width = max(58, frame_width // 11)
        self.gap_height = max(145, frame_height // 3)
        self.pipe_speed = max(4.0, frame_width / 160)
        self.spawn_interval = 1.55
        self._spawn_timer = 0.0

    def reset(self) -> None:
        self.bird.reset(self.frame_height)
        self.pipes.clear()
        self.score = 0
        self.game_over = False
        self._spawn_timer = 0.0

    def jump(self) -> None:
        if not self.game_over:
            self.bird.jump()

    def resize(self, frame_width: int, frame_height: int) -> None:
        if frame_width == self.frame_width and frame_height == self.frame_height:
            return
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.bird.x = max(80, frame_width // 5)
        self.pipe_width = max(58, frame_width // 11)
        self.gap_height = max(145, frame_height // 3)
        self.pipe_speed = max(4.0, frame_width / 160)
        self.bird.y = max(self.bird.radius, min(frame_height - self.bird.radius, self.bird.y))

    def update(self, dt: float) -> None:
        if self.game_over:
            return

        time_scale = min(dt * 60.0, 2.0)
        self.bird.update(self.frame_height, time_scale)
        self._spawn_timer += dt
        if self._spawn_timer >= self.spawn_interval:
            self._spawn_timer = 0.0
            self.spawn_pipe()

        for pipe in self.pipes:
            pipe.update(time_scale)
            if pipe.passed_bird(self.bird.x):
                pipe.scored = True
                self.score += 1
            if pipe.collides_with(self.bird, self.frame_height):
                self.game_over = True

        self.pipes = [pipe for pipe in self.pipes if not pipe.is_off_screen()]

    def spawn_pipe(self) -> None:
        margin = max(70, self.gap_height // 2 + 20)
        gap_y = random.randint(margin, self.frame_height - margin)
        self.pipes.append(
            Pipe(
                x=float(self.frame_width + 20),
                gap_y=gap_y,
                width=self.pipe_width,
                gap_height=self.gap_height,
                speed=self.pipe_speed,
                sprite=self.pipe_sprite,
            )
        )

    def draw(self, frame: np.ndarray) -> None:
        self._draw_background(frame)
        for pipe in self.pipes:
            pipe.draw(frame)
        self.bird.draw(frame)
        if self.game_over:
            self._draw_game_over(frame)

    def _draw_background(self, frame: np.ndarray) -> None:
        if self.bg_sprite is not None:
            bg = cv2.resize(self.bg_sprite, (self.frame_width, self.frame_height), interpolation=cv2.INTER_AREA)
            if bg.shape[2] == 4:
                alpha = (bg[:, :, 3:4].astype(np.float32) / 255.0) * 0.35
                frame[:] = (alpha * bg[:, :, :3] + (1.0 - alpha) * frame).astype(np.uint8)
            else:
                frame[:] = cv2.addWeighted(frame, 0.7, bg[:, :, :3], 0.3, 0)
            return

        # Subtle AR tint so the game remains visible while the webcam stays primary.
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (self.frame_width, self.frame_height), (30, 45, 70), -1)
        frame[:] = cv2.addWeighted(overlay, 0.12, frame, 0.88, 0)

    def _draw_game_over(self, frame: np.ndarray) -> None:
        center_x = self.frame_width // 2
        center_y = self.frame_height // 2
        panel_w = min(520, self.frame_width - 40)
        panel_h = 170
        x1 = center_x - panel_w // 2
        y1 = center_y - panel_h // 2
        x2 = center_x + panel_w // 2
        y2 = center_y + panel_h // 2

        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (15, 20, 30), -1)
        frame[:] = cv2.addWeighted(overlay, 0.72, frame, 0.28, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)

        self._center_text(frame, "GAME OVER", center_y - 25, 1.5, (0, 220, 255), 3)
        self._center_text(frame, f"Score: {self.score}", center_y + 25, 0.9, (255, 255, 255), 2)
        self._center_text(frame, "Press R to restart or ESC to quit", center_y + 65, 0.7, (210, 230, 255), 2)

    def _center_text(
        self,
        frame: np.ndarray,
        text: str,
        y: int,
        scale: float,
        color: Color,
        thickness: int,
    ) -> None:
        size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        x = (self.frame_width - size[0]) // 2
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
