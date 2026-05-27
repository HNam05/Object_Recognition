from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from .app import CameraOpenError, VisionStudioApp
from .config import (
    DEFAULT_CAPTURE_HEIGHT,
    DEFAULT_CAPTURE_WIDTH,
    DEFAULT_CONFIDENCE,
    DEFAULT_IGNORED_LABELS,
    DEFAULT_MODEL,
    DEFAULT_OBJECT_EVERY,
    DEFAULT_YOLO_SIZE,
    VisionConfig,
)
from .detectors import DependencyError, ModelLoadError
from .modes import VisionMode
from .runtime import configure_local_runtime_paths
from .security import SecurityError


def run(
    camera: int = typer.Option(0, "--camera", "-c", help="Webcam index to open."),
    width: int = typer.Option(DEFAULT_CAPTURE_WIDTH, "--width", help="Requested capture width."),
    height: int = typer.Option(DEFAULT_CAPTURE_HEIGHT, "--height", help="Requested capture height."),
    mode: VisionMode = typer.Option(VisionMode.FUSION, "--mode", "-m", help="Starting vision mode."),
    confidence: float = typer.Option(DEFAULT_CONFIDENCE, "--confidence", "--conf", help="YOLO confidence threshold."),
    model: str = typer.Option(DEFAULT_MODEL, "--model", help="Verified local .pt model path under models/."),
    model_sha256: str | None = typer.Option(None, "--model-sha256", help="Expected SHA-256 for the local model file."),
    yolo_size: int = typer.Option(DEFAULT_YOLO_SIZE, "--yolo-size", help="YOLO CPU inference image size: 256..640, multiple of 32."),
    object_every: int = typer.Option(DEFAULT_OBJECT_EVERY, "--object-every", help="Run YOLO every N frames: 1..5."),
    ignore_labels: str = typer.Option(
        ",".join(DEFAULT_IGNORED_LABELS),
        "--ignore-labels",
        help="Comma-separated object labels to suppress; use an empty string to show all labels.",
    ),
    mirror: bool = typer.Option(False, "--mirror/--no-mirror", help="Mirror the webcam frame before detection and display."),
    outputs_dir: Path = typer.Option(Path("outputs"), "--outputs-dir", help="Directory for screenshots and logs."),
) -> None:
    console = Console()
    try:
        config = VisionConfig(
            camera=camera,
            width=width,
            height=height,
            mode=mode,
            confidence=confidence,
            model=model,
            model_sha256=model_sha256,
            yolo_size=yolo_size,
            object_every=object_every,
            ignored_labels=ignore_labels,
            mirror=mirror,
            outputs_dir=outputs_dir,
        )
        configure_local_runtime_paths(config.outputs_dir, config.workspace_root)
        VisionStudioApp(config, console).run()
    except (ValueError, CameraOpenError, DependencyError, ModelLoadError, SecurityError, OSError) as exc:
        console.print(f"[bold red]Vision Studio error:[/] {exc}")
        raise typer.Exit(code=1) from exc


def main() -> None:
    typer.run(run)
