from __future__ import annotations

import json
import os
import socket
import subprocess
from pathlib import Path

import pytest

from vision_studio.runtime import configure_local_runtime_paths
from vision_studio.security import (
    NetworkBlockedError,
    SecurityError,
    block_network_connections,
    file_sha256,
    resolve_outputs_dir,
    resolve_model_path,
    strict_offline_env,
    verify_trusted_model,
)


def powershell_quote(value: Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def write_model(root: Path, name: str = "demo.pt", content: bytes = b"trusted model") -> Path:
    model_path = root / "models" / name
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(content)
    model_path.with_suffix(model_path.suffix + ".sha256").write_text(file_sha256(model_path), encoding="utf-8")
    return model_path


def test_verify_trusted_model_with_sidecar(tmp_path: Path) -> None:
    model_path = write_model(tmp_path)

    trusted = verify_trusted_model("models/demo.pt", workspace_root=tmp_path)

    assert trusted.path == model_path
    assert trusted.sha256 == file_sha256(model_path)


def test_verify_trusted_model_with_explicit_hash(tmp_path: Path) -> None:
    model_path = write_model(tmp_path)

    trusted = verify_trusted_model("models/demo.pt", workspace_root=tmp_path, expected_sha256=file_sha256(model_path))

    assert trusted.path == model_path


def test_verify_trusted_model_rejects_hash_mismatch(tmp_path: Path) -> None:
    write_model(tmp_path)
    bad_hash = "0" * 64

    with pytest.raises(SecurityError, match="mismatch"):
        verify_trusted_model("models/demo.pt", workspace_root=tmp_path, expected_sha256=bad_hash)


@pytest.mark.parametrize(
    "model",
    [
        "https://example.com/yolo11n.pt",
        "yolo11n.pt",
        "../models/yolo11n.pt",
        "models/../models/yolo11n.pt",
        "models/yolo11n.onnx",
        r"\\server\share\yolo11n.pt",
        "//server/share/yolo11n.pt",
    ],
)
def test_rejects_untrusted_model_references(tmp_path: Path, model: str) -> None:
    with pytest.raises(SecurityError):
        resolve_model_path(model, workspace_root=tmp_path)


def test_rejects_model_path_outside_models(tmp_path: Path) -> None:
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"nope")

    with pytest.raises(SecurityError, match="models"):
        resolve_model_path(outside, workspace_root=tmp_path)


def test_rejects_unc_outputs_before_resolution(tmp_path: Path) -> None:
    with pytest.raises(SecurityError, match="UNC|network"):
        resolve_outputs_dir(r"\\server\share\outputs", workspace_root=tmp_path)


def test_rejects_linked_models_root_outside_workspace(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside-models"
    outside.mkdir()
    linked_models = tmp_path / "models"
    try:
        linked_models.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlink creation is not available: {exc}")

    with pytest.raises(SecurityError, match="models root"):
        resolve_model_path("models/demo.pt", workspace_root=tmp_path)


def test_rejects_junction_models_root_outside_workspace(tmp_path: Path) -> None:
    if os.name != "nt":
        pytest.skip("Windows junction test")

    outside = tmp_path.parent / f"{tmp_path.name}-outside-models-junction"
    outside.mkdir()
    linked_models = tmp_path / "models"
    command = (
        "New-Item -ItemType Junction "
        f"-Path {powershell_quote(linked_models)} "
        f"-Target {powershell_quote(outside)} | Out-Null"
    )
    try:
        subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                command,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        pytest.skip(f"junction creation is not available: {exc}")

    with pytest.raises(SecurityError, match="models root"):
        resolve_model_path("models/demo.pt", workspace_root=tmp_path)



def test_runtime_sets_strict_offline_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in [*strict_offline_env(), "YOLO_CONFIG_DIR", "MPLCONFIGDIR"]:
        monkeypatch.delenv(key, raising=False)

    configure_local_runtime_paths(tmp_path / "outputs", tmp_path)

    for key, value in strict_offline_env().items():
        assert os.environ[key] == value
    assert Path(os.environ["YOLO_CONFIG_DIR"]) == tmp_path / "outputs" / "runtime"
    assert Path(os.environ["MPLCONFIGDIR"]) == tmp_path / "outputs" / "runtime" / "matplotlib"


def test_runtime_disables_ultralytics_online_integrations(tmp_path: Path) -> None:
    configure_local_runtime_paths(tmp_path / "outputs", tmp_path)

    settings_path = tmp_path / "outputs" / "runtime" / "Ultralytics" / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))

    online_keys = ["sync", "clearml", "comet", "dvc", "hub", "mlflow", "neptune", "raytune", "tensorboard", "wandb"]
    for key in online_keys:
        assert settings[key] is False
    assert settings["api_key"] == ""
    assert settings["openai_api_key"] == ""


def test_runtime_overrides_unsafe_environment_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YOLO_OFFLINE", "false")
    monkeypatch.setenv("YOLO_AUTOINSTALL", "true")
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path / "untrusted"))

    configure_local_runtime_paths(tmp_path / "outputs", tmp_path)

    assert os.environ["YOLO_OFFLINE"] == "true"
    assert os.environ["YOLO_AUTOINSTALL"] == "false"
    assert Path(os.environ["YOLO_CONFIG_DIR"]) == tmp_path / "outputs" / "runtime"


def test_runtime_rejects_linked_runtime_dir_outside_outputs(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside-runtime"
    outside.mkdir()
    runtime = tmp_path / "outputs" / "runtime"
    runtime.parent.mkdir()
    try:
        runtime.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlink creation is not available: {exc}")

    with pytest.raises(SecurityError, match="output child"):
        configure_local_runtime_paths(tmp_path / "outputs", tmp_path)


def test_runtime_rejects_junction_runtime_dir_outside_outputs(tmp_path: Path) -> None:
    if os.name != "nt":
        pytest.skip("Windows junction test")

    outside = tmp_path.parent / f"{tmp_path.name}-outside-runtime-junction"
    outside.mkdir()
    runtime = tmp_path / "outputs" / "runtime"
    runtime.parent.mkdir()
    command = (
        "New-Item -ItemType Junction "
        f"-Path {powershell_quote(runtime)} "
        f"-Target {powershell_quote(outside)} | Out-Null"
    )
    try:
        subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                command,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        pytest.skip(f"junction creation is not available: {exc}")

    with pytest.raises(SecurityError, match="output child"):
        configure_local_runtime_paths(tmp_path / "outputs", tmp_path)


def test_network_guard_blocks_socket_connections() -> None:
    with block_network_connections():
        with pytest.raises(NetworkBlockedError):
            socket.create_connection(("127.0.0.1", 9), timeout=0.01)

        with pytest.raises(NetworkBlockedError):
            socket.socket().connect(("127.0.0.1", 9))


def test_network_guard_blocks_name_resolution() -> None:
    with block_network_connections():
        with pytest.raises(NetworkBlockedError):
            socket.getaddrinfo("example.com", 443)

        with pytest.raises(NetworkBlockedError):
            socket.gethostbyname("example.com")
