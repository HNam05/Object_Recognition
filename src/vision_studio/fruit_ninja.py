from __future__ import annotations

import random
from dataclasses import dataclass
from math import hypot
from pathlib import Path
from typing import Iterable

from .security import SecurityError, project_root

DEFAULT_ASSET_ROOT = Path("fruit_ninja_assets_split") / "fruit_ninja_assets_split" / "game_ready_128"
EXPECTED_ASSET_SUBDIRS = ("whole_fruits", "slices_all", "slices_by_fruit_guess")
FRUIT_NINJA_WINDOW_SIZE = (1600, 900)
FRUIT_NINJA_CAPTURE_SIZE = (640, 480)
FRUIT_NINJA_CAPTURE_FPS = 30
FRUIT_NINJA_HAND_WIDTH = 384
FRUIT_NINJA_MAX_FRUITS = 7
FRUIT_NINJA_SPAWN_INTERVAL_SECONDS = 0.55
FRUIT_NINJA_SPAWN_BURST = (1, 3)
FRUIT_NINJA_MAX_SLICE_EFFECTS = 12
FRUIT_NINJA_SLICE_EFFECT_SECONDS = 0.35
FRUIT_NINJA_MAX_DT_SECONDS = 0.05
FRUIT_NINJA_LEVEL_SCORE_STEP = 10
FRUIT_NINJA_MAX_LEVEL = 9
FRUIT_NINJA_BASE_LEVEL_FRUITS = 4
BLADE_TRAIL_DRAW_POINTS = 16
BLADE_TRAIL_COLLISION_POINTS = 12


@dataclass(frozen=True)
class FruitSprite:
    name: str
    image: object
    slices: tuple[object, ...]


@dataclass(frozen=True)
class FruitNinjaAssets:
    fruits: tuple[FruitSprite, ...]

    def __post_init__(self) -> None:
        if not self.fruits:
            raise SecurityError("Fruit Ninja assets must include at least one whole fruit PNG")


@dataclass
class ActiveFruit:
    id: int
    sprite: FruitSprite
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    scale: float = 0.82
    image: object | None = None

    @property
    def center(self) -> tuple[int, int]:
        return (int(round(self.x)), int(round(self.y)))


@dataclass
class SliceEffect:
    image: object
    x: float
    y: float
    vx: float
    vy: float
    ttl_seconds: float = FRUIT_NINJA_SLICE_EFFECT_SECONDS
    age_seconds: float = 0.0
    scale: float = 0.68

    @property
    def alive(self) -> bool:
        return self.age_seconds < self.ttl_seconds

    @property
    def opacity(self) -> float:
        return max(0.0, 1.0 - (self.age_seconds / max(0.01, self.ttl_seconds)))


def resolve_asset_root(
    workspace_root: Path | str | None = None,
    asset_root: Path | str = DEFAULT_ASSET_ROOT,
) -> Path:
    workspace = project_root(Path(workspace_root) if workspace_root is not None else None)
    _reject_remote_or_unc(asset_root, "Fruit Ninja asset root")
    candidate = Path(asset_root)
    _reject_path_traversal(candidate, "Fruit Ninja asset root")

    expected_root = (workspace / DEFAULT_ASSET_ROOT).resolve()
    resolved = candidate.resolve() if candidate.is_absolute() else (workspace / candidate).resolve()
    if resolved != expected_root:
        raise SecurityError(f"Fruit Ninja assets must load from {expected_root}")
    if not _is_relative_to(resolved, workspace):
        raise SecurityError(f"Fruit Ninja assets must stay under {workspace}")
    if not resolved.is_dir():
        raise SecurityError(f"missing Fruit Ninja asset directory: {resolved}")

    for subdir in EXPECTED_ASSET_SUBDIRS:
        directory = (resolved / subdir).resolve()
        if not _is_relative_to(directory, resolved) or not directory.is_dir():
            raise SecurityError(f"missing Fruit Ninja asset subfolder: {subdir}")
    return resolved


def resolve_asset_png(asset_root: Path | str, relative_path: Path | str) -> Path:
    root = Path(asset_root).resolve()
    _reject_remote_or_unc(relative_path, "Fruit Ninja asset")
    candidate = Path(relative_path)
    _reject_path_traversal(candidate, "Fruit Ninja asset")
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        resolved = (root / candidate).resolve()

    if not _is_relative_to(resolved, root):
        raise SecurityError("Fruit Ninja asset paths must stay inside the asset root")
    try:
        trusted_relative = resolved.relative_to(root)
    except ValueError as exc:
        raise SecurityError("Fruit Ninja asset paths must stay inside the asset root") from exc
    if not trusted_relative.parts or trusted_relative.parts[0] not in EXPECTED_ASSET_SUBDIRS:
        raise SecurityError("Fruit Ninja assets must come from expected game_ready_128 subfolders")
    if resolved.suffix.lower() != ".png":
        raise SecurityError("Fruit Ninja assets must be PNG files")
    if not resolved.is_file():
        raise SecurityError(f"missing Fruit Ninja PNG asset: {resolved}")
    return resolved


def load_fruit_ninja_assets(
    workspace_root: Path | str | None = None,
    asset_root: Path | str = DEFAULT_ASSET_ROOT,
) -> FruitNinjaAssets:
    import cv2

    root = resolve_asset_root(workspace_root, asset_root)
    whole_paths = sorted((root / "whole_fruits").glob("*.png"))
    slice_paths = sorted((root / "slices_all").glob("*.png"))
    if not whole_paths:
        raise SecurityError("Fruit Ninja whole_fruits folder has no PNG assets")
    if not slice_paths:
        raise SecurityError("Fruit Ninja slices_all folder has no PNG assets")

    all_slices = tuple(_load_png_bgra(cv2, resolve_asset_png(root, path)) for path in slice_paths)
    slices_by_name: dict[str, list[object]] = {}
    for fruit_dir in sorted((root / "slices_by_fruit_guess").iterdir()):
        if not fruit_dir.is_dir():
            continue
        resolved_dir = fruit_dir.resolve()
        if not _is_relative_to(resolved_dir, root):
            raise SecurityError("Fruit Ninja slice folders must stay inside the asset root")
        images = [
            _load_png_bgra(cv2, resolve_asset_png(root, path))
            for path in sorted(fruit_dir.glob("*.png"))
        ]
        if images:
            slices_by_name[fruit_dir.name.lower()] = images

    fruits: list[FruitSprite] = []
    for path in whole_paths:
        trusted_path = resolve_asset_png(root, path)
        name = _fruit_name_from_whole_png(trusted_path.name)
        slices = _matching_slices(name, slices_by_name, all_slices)
        fruits.append(FruitSprite(name=name, image=_load_png_bgra(cv2, trusted_path), slices=slices))
    return FruitNinjaAssets(tuple(fruits))


class FruitNinjaGame:
    def __init__(
        self,
        assets: FruitNinjaAssets,
        *,
        rng_seed: int = 20260526,
        max_lives: int = 3,
        spawn_interval_seconds: float = FRUIT_NINJA_SPAWN_INTERVAL_SECONDS,
        max_active_fruits: int = FRUIT_NINJA_MAX_FRUITS,
        gravity: float = 560.0,
        blade_radius: float = 30.0,
        spawn_burst: tuple[int, int] = FRUIT_NINJA_SPAWN_BURST,
        spawn_interval_frames: int | None = None,
    ) -> None:
        self.assets = assets
        self.rng_seed = int(rng_seed)
        self.max_lives = int(max_lives)
        if spawn_interval_frames is not None:
            spawn_interval_seconds = max(1, int(spawn_interval_frames)) / FRUIT_NINJA_CAPTURE_FPS
        self.spawn_interval_seconds = max(0.05, float(spawn_interval_seconds))
        self.spawn_interval_frames = max(1, int(round(self.spawn_interval_seconds * FRUIT_NINJA_CAPTURE_FPS)))
        self.max_active_fruits = max(1, int(max_active_fruits))
        self.gravity = float(gravity)
        self.blade_radius = max(0.0, float(blade_radius))
        self.spawn_burst = (max(1, int(spawn_burst[0])), max(1, int(spawn_burst[1])))
        if self.spawn_burst[1] < self.spawn_burst[0]:
            self.spawn_burst = (self.spawn_burst[1], self.spawn_burst[0])
        self._rng = random.Random(self.rng_seed)
        self._next_id = 1
        self._spawn_timer = 0.0
        self.score = 0
        self.level = 1
        self.lives = self.max_lives
        self.misses = 0
        self.frame_index = 0
        self.fruits: list[ActiveFruit] = []
        self.effects: list[SliceEffect] = []

    def reset(self) -> None:
        self._rng = random.Random(self.rng_seed)
        self._next_id = 1
        self._spawn_timer = 0.0
        self.score = 0
        self.level = 1
        self.lives = self.max_lives
        self.misses = 0
        self.frame_index = 0
        self.fruits.clear()
        self.effects.clear()

    def update(
        self,
        frame_shape: tuple[int, ...],
        blade_trails: Iterable[Iterable[tuple[int, int]]],
        *,
        dt_seconds: float | None = None,
    ) -> None:
        height, width = frame_shape[:2]
        dt = self._trusted_dt(dt_seconds)
        trusted_trails = tuple(tuple(trail)[-BLADE_TRAIL_COLLISION_POINTS:] for trail in blade_trails)
        self._spawn_due_fruits(width, height, dt)

        self._update_fruits(width, height, trusted_trails, dt)
        self._update_effects(dt)
        self.frame_index += 1

    def spawn(self, width: int, height: int) -> ActiveFruit:
        import cv2

        sprite = self._rng.choice(self.assets.fruits)
        scale = self._rng.uniform(0.68, 0.96)
        fruit = ActiveFruit(
            id=self._next_id,
            sprite=sprite,
            image=_scaled_sprite(cv2, sprite.image, scale),
            x=self._rng.uniform(width * 0.14, width * 0.86),
            y=height + 95.0,
            vx=self._rng.uniform(-120.0, 120.0) * self._speed_multiplier(),
            vy=-self._rng.uniform(660.0, 810.0) * self._speed_multiplier(),
            radius=52.0 * scale,
            scale=scale,
        )
        self._next_id += 1
        self.fruits.append(fruit)
        return fruit

    def draw(
        self,
        frame,
        blade_trails: Iterable[Iterable[tuple[int, int]]],
        *,
        fps: float,
        hud_enabled: bool = True,
    ) -> None:
        import cv2

        for fruit in self.fruits:
            image = fruit.image if fruit.image is not None else _scaled_sprite(cv2, fruit.sprite.image, fruit.scale)
            _draw_sprite_centered(frame, image, fruit.center)
        for effect in self.effects:
            _draw_sprite_centered(frame, effect.image, (int(effect.x), int(effect.y)), opacity=effect.opacity)
        draw_blade_trails(frame, blade_trails)
        if hud_enabled:
            draw_fruit_ninja_hud(
                frame,
                score=self.score,
                level=self.level,
                lives=self.lives,
                misses=self.misses,
                fps=fps,
            )
        if self.lives <= 0:
            height, width = frame.shape[:2]
            _draw_centered_text(
                frame,
                "GAME OVER",
                max(118, int(height * 0.58)),
                scale=0.95,
                color=(255, 255, 255),
                thickness=2,
            )
            _draw_centered_text(
                frame,
                "r restart",
                max(148, int(height * 0.58) + 30),
                scale=0.46,
                color=(220, 235, 255),
            )

    def _update_fruits(
        self,
        width: int,
        height: int,
        blade_trails: tuple[tuple[tuple[int, int], ...], ...],
        dt_seconds: float,
    ) -> None:
        remaining: list[ActiveFruit] = []
        for fruit in self.fruits:
            fruit.x += fruit.vx * dt_seconds
            fruit.y += fruit.vy * dt_seconds
            fruit.vy += self.gravity * dt_seconds

            if _blade_hits_circle(blade_trails, (fruit.x, fruit.y), fruit.radius + self.blade_radius):
                self.score += 1
                self._sync_level()
                self._add_slice_effects(fruit)
                continue
            if fruit.vy > 0 and fruit.y - fruit.radius > height:
                self.misses += 1
                self.lives = max(0, self.lives - 1)
                continue
            if -fruit.radius <= fruit.x <= width + fruit.radius:
                remaining.append(fruit)
        self.fruits = remaining

    def _update_effects(self, dt_seconds: float) -> None:
        alive: list[SliceEffect] = []
        for effect in self.effects:
            effect.x += effect.vx * dt_seconds
            effect.y += effect.vy * dt_seconds
            effect.vy += self.gravity * 0.45 * dt_seconds
            effect.age_seconds += dt_seconds
            if effect.alive:
                alive.append(effect)
        self.effects = alive

    def _add_slice_effects(self, fruit: ActiveFruit) -> None:
        import cv2

        slices = fruit.sprite.slices[:2] or (fruit.sprite.image,)
        for index, image in enumerate(slices):
            direction = -1 if index % 2 == 0 else 1
            scale = max(0.42, fruit.scale * 0.78)
            self.effects.append(
                SliceEffect(
                    image=_scaled_sprite(cv2, image, scale),
                    x=fruit.x + direction * fruit.radius * 0.22,
                    y=fruit.y,
                    vx=fruit.vx + direction * self._rng.uniform(90.0, 170.0),
                    vy=fruit.vy * 0.32 - self._rng.uniform(30.0, 90.0),
                    scale=scale,
                )
            )
        if len(self.effects) > FRUIT_NINJA_MAX_SLICE_EFFECTS:
            self.effects = self.effects[-FRUIT_NINJA_MAX_SLICE_EFFECTS:]

    def _spawn_due_fruits(self, width: int, height: int, dt_seconds: float) -> None:
        if self.lives <= 0:
            return
        self._spawn_timer -= dt_seconds
        if self._spawn_timer > 0:
            return

        available_slots = self._level_max_active_fruits() - len(self.fruits)
        if available_slots > 0:
            requested = self._rng.randint(*self._level_spawn_burst())
            for _ in range(min(available_slots, requested)):
                self.spawn(width, height)
        self._spawn_timer += self._level_spawn_interval_seconds()

    def _trusted_dt(self, dt_seconds: float | None) -> float:
        if dt_seconds is None or dt_seconds <= 0:
            return 1.0 / FRUIT_NINJA_CAPTURE_FPS
        return min(float(dt_seconds), FRUIT_NINJA_MAX_DT_SECONDS)

    def _sync_level(self) -> None:
        self.level = min(FRUIT_NINJA_MAX_LEVEL, self.score // FRUIT_NINJA_LEVEL_SCORE_STEP + 1)

    def _speed_multiplier(self) -> float:
        return min(1.85, 1.0 + (self.level - 1) * 0.12)

    def _level_max_active_fruits(self) -> int:
        return min(self.max_active_fruits, FRUIT_NINJA_BASE_LEVEL_FRUITS + self.level - 1)

    def _level_spawn_interval_seconds(self) -> float:
        return max(0.30, self.spawn_interval_seconds - (self.level - 1) * 0.045)

    def _level_spawn_burst(self) -> tuple[int, int]:
        minimum, maximum = self.spawn_burst
        maximum = min(maximum + max(0, self.level - 2), 4)
        if self.level >= 4:
            minimum = min(maximum, minimum + 1)
        return minimum, maximum


def draw_blade_trails(frame, blade_trails: Iterable[Iterable[tuple[int, int]]]) -> None:
    import cv2

    for trail in blade_trails:
        points = tuple(trail)[-BLADE_TRAIL_DRAW_POINTS:]
        if len(points) < 2:
            continue
        segment_count = len(points) - 1
        for index, (start, end) in enumerate(zip(points, points[1:], strict=False)):
            alpha = (index + 1) / segment_count
            color = (255, int(185 + 70 * alpha), int(40 + 215 * alpha))
            thickness = max(2, int(3 + 5 * alpha))
            cv2.line(frame, start, end, (6, 10, 14), thickness + 4, lineType=cv2.LINE_AA)
            cv2.line(frame, start, end, color, thickness, lineType=cv2.LINE_AA)


def draw_fruit_ninja_hud(frame, *, score: int, level: int, lives: int, misses: int, fps: float) -> None:
    import cv2

    panel_width = min(318, frame.shape[1] - 16)
    panel_height = 58
    x1, y1 = 8, 8
    x2 = min(frame.shape[1], x1 + panel_width)
    y2 = min(frame.shape[0], y1 + panel_height)
    if x2 <= x1 or y2 <= y1:
        return
    panel_width = x2 - x1
    panel_height = y2 - y1
    panel = frame[y1:y2, x1:x2]
    overlay = panel.copy()
    cv2.rectangle(overlay, (0, 0), (panel_width, panel_height), (8, 12, 14), -1, lineType=cv2.LINE_AA)
    cv2.rectangle(overlay, (0, 0), (panel_width - 1, panel_height - 1), (40, 210, 255), 1, lineType=cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.88, panel, 0.12, 0, panel)
    _draw_text(frame, f"L{level}  Score {score}  Lives {lives}  Miss {misses}", (18, 31), scale=0.42)
    _draw_text(frame, f"FPS {fps:4.1f}  r restart  n exit", (18, 55), scale=0.38, color=(220, 240, 255))


def alpha_blend_bgra(
    frame,
    sprite,
    top_left: tuple[int, int],
    *,
    opacity: float = 1.0,
) -> bool:
    import numpy as np

    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must be a BGR image")
    if sprite.ndim != 3 or sprite.shape[2] not in {3, 4}:
        raise ValueError("sprite must be a BGR or BGRA image")

    x, y = top_left
    height, width = sprite.shape[:2]
    frame_height, frame_width = frame.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(frame_width, x + width)
    y2 = min(frame_height, y + height)
    if x1 >= x2 or y1 >= y2:
        return False

    sx1 = x1 - x
    sy1 = y1 - y
    sx2 = sx1 + (x2 - x1)
    sy2 = sy1 + (y2 - y1)
    source = sprite[sy1:sy2, sx1:sx2]
    target = frame[y1:y2, x1:x2]

    if source.shape[2] == 4:
        alpha = source[:, :, 3:4].astype(np.float32) / 255.0
        colors = source[:, :, :3].astype(np.float32)
    else:
        alpha = np.ones((*source.shape[:2], 1), dtype=np.float32)
        colors = source.astype(np.float32)
    alpha *= max(0.0, min(1.0, float(opacity)))
    blended = colors * alpha + target.astype(np.float32) * (1.0 - alpha)
    target[:, :] = np.clip(blended, 0, 255).astype(target.dtype)
    return True


def _draw_sprite_centered(frame, image, center: tuple[int, int], *, opacity: float = 1.0) -> None:
    height, width = image.shape[:2]
    x = center[0] - width // 2
    y = center[1] - height // 2
    alpha_blend_bgra(frame, image, (x, y), opacity=opacity)


def _scaled_sprite(cv2, image, scale: float):
    height, width = image.shape[:2]
    scaled_width = max(8, int(round(width * scale)))
    scaled_height = max(8, int(round(height * scale)))
    if scaled_width == width and scaled_height == height:
        return image
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(image, (scaled_width, scaled_height), interpolation=interpolation)


def _load_png_bgra(cv2, path: Path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise SecurityError(f"could not decode Fruit Ninja PNG asset: {path}")
    if image.ndim != 3 or image.shape[2] not in {3, 4}:
        raise SecurityError(f"Fruit Ninja PNG asset must be RGB/RGBA: {path}")
    if image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    return image


def _matching_slices(name: str, slices_by_name: dict[str, list[object]], all_slices: tuple[object, ...]) -> tuple[object, ...]:
    for candidate in _slice_key_candidates(name):
        matches = slices_by_name.get(candidate)
        if matches:
            return tuple(matches)
    return all_slices[:2]


def _slice_key_candidates(name: str) -> tuple[str, ...]:
    candidates = [name]
    if name.endswith("ies") and len(name) > 3:
        candidates.append(name[:-3] + "y")
    if name.endswith("s") and len(name) > 1:
        candidates.append(name[:-1])
    return tuple(dict.fromkeys(candidates))


def _fruit_name_from_whole_png(filename: str) -> str:
    stem = Path(filename).stem.lower()
    if "_" not in stem:
        raise SecurityError(f"unexpected Fruit Ninja whole fruit filename: {filename}")
    without_index = stem.split("_", 1)[1]
    if not without_index.endswith("_whole"):
        raise SecurityError(f"unexpected Fruit Ninja whole fruit filename: {filename}")
    name = without_index[: -len("_whole")]
    if not name:
        raise SecurityError(f"unexpected Fruit Ninja whole fruit filename: {filename}")
    return name


def _blade_hits_circle(
    blade_trails: tuple[tuple[tuple[int, int], ...], ...],
    center: tuple[float, float],
    radius: float,
) -> bool:
    for trail in blade_trails:
        if len(trail) == 1 and hypot(trail[0][0] - center[0], trail[0][1] - center[1]) <= radius:
            return True
        for start, end in zip(trail, trail[1:], strict=False):
            if _segment_hits_circle(start, end, center, radius):
                return True
    return False


def _segment_hits_circle(
    start: tuple[int, int],
    end: tuple[int, int],
    center: tuple[float, float],
    radius: float,
) -> bool:
    sx, sy = start
    ex, ey = end
    cx, cy = center
    dx = ex - sx
    dy = ey - sy
    length_squared = dx * dx + dy * dy
    if length_squared == 0:
        return hypot(sx - cx, sy - cy) <= radius
    t = max(0.0, min(1.0, ((cx - sx) * dx + (cy - sy) * dy) / length_squared))
    closest_x = sx + t * dx
    closest_y = sy + t * dy
    return hypot(closest_x - cx, closest_y - cy) <= radius


def _draw_text(
    frame,
    text: str,
    origin: tuple[int, int],
    *,
    scale: float = 0.5,
    color: tuple[int, int, int] = (220, 230, 235),
    thickness: int = 1,
) -> None:
    import cv2

    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _draw_centered_text(
    frame,
    text: str,
    baseline_y: int,
    *,
    scale: float,
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    import cv2

    (text_width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x = max(8, (frame.shape[1] - text_width) // 2)
    _draw_text(frame, text, (x, baseline_y), scale=scale, color=color, thickness=thickness)


def _reject_path_traversal(path: Path, label: str) -> None:
    if ".." in path.parts:
        raise SecurityError(f"{label} paths must not contain path traversal")


def _reject_remote_or_unc(path: Path | str, label: str) -> None:
    raw = str(path).strip()
    lowered = raw.lower()
    if any(marker in lowered for marker in ("://", "http:", "https:", "ftp:", "s3:")):
        raise SecurityError(f"remote {label} references are not allowed")
    normalized = raw.replace("/", "\\")
    if normalized.startswith("\\\\"):
        raise SecurityError(f"{label} paths must not use UNC or network paths")


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False
