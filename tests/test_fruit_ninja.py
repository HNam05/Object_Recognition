from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from vision_studio.fruit_ninja import (
    DEFAULT_ASSET_ROOT,
    ActiveFruit,
    FruitNinjaAssets,
    FruitNinjaGame,
    FruitSprite,
    alpha_blend_bgra,
    draw_fruit_ninja_hud,
    load_fruit_ninja_assets,
    resolve_asset_png,
    resolve_asset_root,
)
from vision_studio.security import SecurityError


def write_png(path: Path, color: tuple[int, int, int, int] = (10, 20, 30, 255)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((12, 12, 4), dtype=np.uint8)
    image[:, :] = color
    assert cv2.imwrite(str(path), image)


def make_asset_tree(workspace: Path) -> Path:
    root = workspace / DEFAULT_ASSET_ROOT
    write_png(root / "whole_fruits" / "01_test_whole.png")
    write_png(root / "slices_all" / "01_r01c01_test_half_left.png", (40, 50, 60, 255))
    write_png(root / "slices_by_fruit_guess" / "test" / "01_r01c01_test_half_left.png", (70, 80, 90, 255))
    return root


def make_assets() -> FruitNinjaAssets:
    whole = np.zeros((16, 16, 4), dtype=np.uint8)
    whole[:, :] = (10, 20, 30, 255)
    first_slice = np.zeros((16, 16, 4), dtype=np.uint8)
    first_slice[:, :] = (40, 50, 60, 255)
    second_slice = np.zeros((16, 16, 4), dtype=np.uint8)
    second_slice[:, :] = (70, 80, 90, 255)
    return FruitNinjaAssets((FruitSprite("test", whole, (first_slice, second_slice)),))


def test_asset_resolution_and_loader_accept_expected_local_pngs(tmp_path: Path) -> None:
    root = make_asset_tree(tmp_path)

    resolved_root = resolve_asset_root(tmp_path)
    resolved_png = resolve_asset_png(root, "whole_fruits/01_test_whole.png")
    assets = load_fruit_ninja_assets(tmp_path)

    assert resolved_root == root
    assert resolved_png == root / "whole_fruits" / "01_test_whole.png"
    assert len(assets.fruits) == 1
    assert assets.fruits[0].name == "test"
    assert assets.fruits[0].image.shape[2] == 4
    assert len(assets.fruits[0].slices) == 1


@pytest.mark.parametrize(
    "asset_path",
    [
        "../outside.png",
        "whole_fruits/01_test_whole.jpg",
        r"\\server\share\01_test_whole.png",
    ],
)
def test_asset_resolution_rejects_untrusted_paths(tmp_path: Path, asset_path: str) -> None:
    root = make_asset_tree(tmp_path)

    with pytest.raises(SecurityError):
        resolve_asset_png(root, asset_path)


def test_asset_resolution_rejects_absolute_external_path(tmp_path: Path) -> None:
    root = make_asset_tree(tmp_path)
    outside = tmp_path / "outside.png"
    write_png(outside)

    with pytest.raises(SecurityError):
        resolve_asset_png(root, outside)


def test_asset_loader_rejects_missing_expected_root(tmp_path: Path) -> None:
    with pytest.raises(SecurityError, match="missing Fruit Ninja asset directory"):
        resolve_asset_root(tmp_path)


def test_checked_in_asset_pack_has_expected_fruits_and_slices() -> None:
    assets = load_fruit_ninja_assets()

    assert len(assets.fruits) == 16
    assert all(fruit.image.shape[:2] == (128, 128) for fruit in assets.fruits)
    assert all(fruit.slices for fruit in assets.fruits)


def test_deterministic_spawn_and_update() -> None:
    first = FruitNinjaGame(make_assets(), rng_seed=11, spawn_interval_frames=1)
    second = FruitNinjaGame(make_assets(), rng_seed=11, spawn_interval_frames=1)

    first.update((240, 320, 3), ())
    second.update((240, 320, 3), ())

    first_fruit = first.fruits[0]
    second_fruit = second.fruits[0]
    assert first_fruit.sprite.name == second_fruit.sprite.name
    assert round(first_fruit.x, 4) == round(second_fruit.x, 4)
    assert round(first_fruit.y, 4) == round(second_fruit.y, 4)
    assert round(first_fruit.vx, 4) == round(second_fruit.vx, 4)
    assert first.frame_index == 1

    previous_y = first_fruit.y
    first.update((240, 320, 3), ())

    assert first.fruits[0].y != previous_y
    assert first.frame_index == 2


def test_default_fruit_physics_throw_higher_with_less_crowding() -> None:
    game = FruitNinjaGame(make_assets(), rng_seed=3)

    fruit = game.spawn(640, 480)

    assert game.spawn_interval_seconds == 0.55
    assert game.max_active_fruits == 7
    assert game.level == 1
    assert fruit.image is not None
    assert fruit.image.shape[0] < 128
    assert fruit.y == 575.0
    assert fruit.vy <= -660.0


def test_time_based_burst_spawning_respects_max_active_fruits() -> None:
    game = FruitNinjaGame(make_assets(), rng_seed=4, max_active_fruits=7)

    game.update((480, 640, 3), (), dt_seconds=0.05)
    first_count = len(game.fruits)
    for _ in range(20):
        game.update((480, 640, 3), (), dt_seconds=0.05)

    assert 1 <= first_count <= 3
    assert len(game.fruits) <= 7


def test_level_controls_active_fruit_cap_spawn_burst_and_speed() -> None:
    game = FruitNinjaGame(make_assets(), rng_seed=4, max_active_fruits=7)

    assert game._level_max_active_fruits() == 4
    assert game._level_spawn_burst() == (1, 3)
    assert game._speed_multiplier() == 1.0

    game.score = 30
    game._sync_level()

    assert game.level == 4
    assert game._level_max_active_fruits() == 7
    assert game._level_spawn_burst() == (2, 4)
    assert game._level_spawn_interval_seconds() < 0.55
    assert game._speed_multiplier() > 1.0


def test_slicing_advances_level_after_score_threshold() -> None:
    assets = make_assets()
    game = FruitNinjaGame(assets, max_active_fruits=7)
    game.score = 9
    game.fruits.append(
        ActiveFruit(
            id=1,
            sprite=assets.fruits[0],
            x=100,
            y=100,
            vx=0,
            vy=0,
            radius=24,
        )
    )

    game.update((220, 220, 3), (((70, 100), (130, 100)),), dt_seconds=0.05)

    assert game.score == 10
    assert game.level == 2


def test_dt_is_clamped_to_avoid_large_physics_jump() -> None:
    game = FruitNinjaGame(make_assets(), max_active_fruits=1)
    fruit = game.spawn(640, 480)
    fruit.vx = 100.0
    start_x = fruit.x

    game.update((480, 640, 3), (), dt_seconds=1.0)

    assert fruit.x - start_x <= 5.1


def test_fingertip_slice_collision_scores_and_removes_fruit() -> None:
    assets = make_assets()
    game = FruitNinjaGame(assets, max_active_fruits=1)
    game.fruits.append(
        ActiveFruit(
            id=1,
            sprite=assets.fruits[0],
            x=100,
            y=100,
            vx=0,
            vy=0,
            radius=24,
        )
    )

    game.update((220, 220, 3), (((70, 100), (130, 100)),))

    assert game.score == 1
    assert game.fruits == []
    assert len(game.effects) == 2
    assert game.effects[0].image.shape[0] < 16


def test_fast_fingertip_near_miss_uses_blade_radius() -> None:
    assets = make_assets()
    game = FruitNinjaGame(assets, max_active_fruits=1, blade_radius=30)
    game.fruits.append(
        ActiveFruit(
            id=1,
            sprite=assets.fruits[0],
            x=100,
            y=100,
            vx=0,
            vy=0,
            radius=10,
        )
    )

    game.update((220, 220, 3), (((40, 138), (160, 138)),))

    assert game.score == 1
    assert game.fruits == []


def test_missed_fruit_decrements_lives_and_increments_misses() -> None:
    assets = make_assets()
    game = FruitNinjaGame(assets, max_lives=3, max_active_fruits=1)
    game.fruits.append(
        ActiveFruit(
            id=1,
            sprite=assets.fruits[0],
            x=100,
            y=260,
            vx=0,
            vy=0,
            radius=20,
        )
    )

    game.update((220, 220, 3), ())

    assert game.lives == 2
    assert game.misses == 1
    assert game.fruits == []


def test_alpha_blend_bgra_uses_sprite_alpha_and_clips() -> None:
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    sprite = np.zeros((2, 2, 4), dtype=np.uint8)
    sprite[:, :] = (100, 50, 200, 128)

    drawn = alpha_blend_bgra(frame, sprite, (-1, -1))

    assert drawn is True
    assert np.allclose(frame[0, 0], (50, 25, 100), atol=1)
    assert alpha_blend_bgra(frame, sprite, (20, 20)) is False


def test_fruit_ninja_hud_stays_compact_on_640x480_frame() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    draw_fruit_ninja_hud(frame, score=74, level=3, lives=0, misses=4, fps=30.6)

    assert int(frame[:75, :340].sum()) > 0
    assert int(frame[:75, 360:].sum()) == 0


def test_game_over_overlay_is_centered_and_not_oversized() -> None:
    game = FruitNinjaGame(make_assets())
    game.lives = 0
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    game.draw(frame, (), fps=30.0, hud_enabled=False)

    assert int(frame[240:340, 170:470].sum()) > 0
    assert int(frame[:180].sum()) == 0
