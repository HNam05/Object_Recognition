from __future__ import annotations

import hashlib
import os
import re
import socket
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

MODELS_DIR = "models"
OUTPUTS_DIR = "outputs"
SHA256_PATTERN = re.compile(r"^[a-fA-F0-9]{64}$")
REMOTE_MARKERS = ("://", "http:", "https:", "ftp:", "s3:")


class SecurityError(RuntimeError):
    pass


class NetworkBlockedError(SecurityError):
    pass


@dataclass(frozen=True)
class TrustedModel:
    path: Path
    sha256: str


def project_root(path: Path | None = None) -> Path:
    return Path(path or Path.cwd()).resolve()


def resolve_outputs_dir(path: Path | str, workspace_root: Path | None = None) -> Path:
    workspace = project_root(workspace_root)
    outputs_root = (workspace / OUTPUTS_DIR).resolve()
    _ensure_trusted_root(outputs_root, workspace, "outputs")
    _reject_network_path(path, "outputs")
    candidate = Path(path)
    _reject_path_traversal(candidate, "outputs")
    resolved = candidate.resolve() if candidate.is_absolute() else (workspace / candidate).resolve()
    if not _is_relative_to(resolved, outputs_root):
        raise SecurityError(f"outputs must stay under {outputs_root}")
    return resolved


def resolve_output_child_dir(root: Path | str, child: Path | str, workspace_root: Path | None = None) -> Path:
    output_root = resolve_outputs_dir(root, workspace_root)
    _reject_network_path(child, "output child")
    child_path = Path(child)
    if child_path.is_absolute():
        raise SecurityError("output child paths must be relative")
    _reject_path_traversal(child_path, "output child")
    resolved = (output_root / child_path).resolve()
    if not _is_relative_to(resolved, output_root):
        raise SecurityError(f"output child directories must stay under {output_root}")
    return resolved


def ensure_output_child_dir(root: Path | str, child: Path | str, workspace_root: Path | None = None) -> Path:
    directory = resolve_output_child_dir(root, child, workspace_root)
    directory.mkdir(parents=True, exist_ok=True)
    resolved = directory.resolve()
    output_root = resolve_outputs_dir(root, workspace_root)
    if not _is_relative_to(resolved, output_root):
        raise SecurityError(f"output child directories must stay under {output_root}")
    return resolved


def validate_model_reference(model: str | Path) -> str:
    return validate_artifact_reference(model, allowed_suffixes=(".pt",), label="model")


def validate_artifact_reference(model: str | Path, *, allowed_suffixes: tuple[str, ...], label: str) -> str:
    raw = str(model).strip()
    if not raw:
        raise SecurityError(f"{label} must not be empty")
    lowered = raw.lower()
    if any(marker in lowered for marker in REMOTE_MARKERS):
        raise SecurityError(f"remote {label} references are not allowed in strict offline mode")
    _reject_network_path(raw, label)

    path = Path(raw)
    _reject_path_traversal(path, label)
    if path.name == raw and path.parent == Path("."):
        raise SecurityError(f"{label} must be a local path under {MODELS_DIR}/, not a bare file name")
    if path.suffix.lower() not in allowed_suffixes:
        allowed = ", ".join(allowed_suffixes)
        raise SecurityError(f"only local {allowed} {label} files are allowed")
    return raw


def resolve_model_path(model: str | Path, workspace_root: Path | None = None) -> Path:
    raw = validate_model_reference(model)
    return resolve_models_artifact_path(raw, workspace_root)


def resolve_models_artifact_path(model: str | Path, workspace_root: Path | None = None) -> Path:
    workspace = project_root(workspace_root)
    models_root = (workspace / MODELS_DIR).resolve()
    _ensure_trusted_root(models_root, workspace, "models")
    _reject_network_path(model, "model")
    candidate = Path(model)
    resolved = candidate.resolve() if candidate.is_absolute() else (workspace / candidate).resolve()
    if not _is_relative_to(resolved, models_root):
        raise SecurityError(f"model files must stay under {models_root}")
    if not resolved.is_file():
        raise SecurityError(f"trusted model file does not exist: {resolved}")
    return resolved


def verify_trusted_model(
    model: str | Path,
    *,
    workspace_root: Path | None = None,
    expected_sha256: str | None = None,
) -> TrustedModel:
    model_path = resolve_model_path(model, workspace_root)
    expected = normalize_sha256(expected_sha256) if expected_sha256 else read_model_sha256_sidecar(model_path)
    actual = file_sha256(model_path)
    if actual != expected:
        raise SecurityError(f"model SHA-256 mismatch for {model_path.name}")
    return TrustedModel(path=model_path, sha256=actual)


def read_model_sha256_sidecar(model_path: Path) -> str:
    sidecar = model_path.with_suffix(model_path.suffix + ".sha256")
    if not sidecar.is_file():
        raise SecurityError(f"missing SHA-256 sidecar file: {sidecar}")
    for token in sidecar.read_text(encoding="utf-8").split():
        if SHA256_PATTERN.fullmatch(token):
            return token.lower()
    raise SecurityError(f"sidecar does not contain a valid SHA-256 digest: {sidecar}")


def normalize_sha256(value: str) -> str:
    normalized = value.strip().lower()
    if not SHA256_PATTERN.fullmatch(normalized):
        raise SecurityError("model SHA-256 must be exactly 64 hexadecimal characters")
    return normalized


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def block_network_connections() -> Iterator[None]:
    original_socket = socket.socket
    original_create_connection = socket.create_connection
    original_getaddrinfo = socket.getaddrinfo
    original_gethostbyname = socket.gethostbyname
    original_gethostbyname_ex = socket.gethostbyname_ex
    original_gethostbyaddr = socket.gethostbyaddr
    original_getnameinfo = socket.getnameinfo
    original_getfqdn = socket.getfqdn

    class GuardedSocket(original_socket):
        def connect(self, address):  # type: ignore[no-untyped-def]
            raise NetworkBlockedError(f"network connections are blocked in strict offline mode: {address!r}")

        def connect_ex(self, address):  # type: ignore[no-untyped-def]
            raise NetworkBlockedError(f"network connections are blocked in strict offline mode: {address!r}")

    def blocked_create_connection(address, *args, **kwargs):  # type: ignore[no-untyped-def]
        raise NetworkBlockedError(f"network connections are blocked in strict offline mode: {address!r}")

    def blocked_name_resolution(address=None, *args, **kwargs):  # type: ignore[no-untyped-def]
        raise NetworkBlockedError(f"network name resolution is blocked in strict offline mode: {address!r}")

    socket.socket = GuardedSocket
    socket.create_connection = blocked_create_connection
    socket.getaddrinfo = blocked_name_resolution
    socket.gethostbyname = blocked_name_resolution
    socket.gethostbyname_ex = blocked_name_resolution
    socket.gethostbyaddr = blocked_name_resolution
    socket.getnameinfo = blocked_name_resolution
    socket.getfqdn = blocked_name_resolution
    try:
        yield
    finally:
        socket.socket = original_socket
        socket.create_connection = original_create_connection
        socket.getaddrinfo = original_getaddrinfo
        socket.gethostbyname = original_gethostbyname
        socket.gethostbyname_ex = original_gethostbyname_ex
        socket.gethostbyaddr = original_gethostbyaddr
        socket.getnameinfo = original_getnameinfo
        socket.getfqdn = original_getfqdn


def strict_offline_env() -> dict[str, str]:
    return {
        "YOLO_OFFLINE": "true",
        "YOLO_AUTOINSTALL": "false",
        "ULTRALYTICS_OFFLINE": "true",
        "PYTHONNOUSERSITE": "1",
    }


def apply_strict_offline_env() -> None:
    for key, value in strict_offline_env().items():
        os.environ[key] = value


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _reject_path_traversal(path: Path, label: str) -> None:
    if ".." in path.parts:
        raise SecurityError(f"{label} paths must not contain path traversal")


def _reject_network_path(path: Path | str, label: str) -> None:
    raw = str(path).strip().replace("/", "\\")
    if raw.startswith("\\\\"):
        raise SecurityError(f"{label} paths must not use UNC or network paths")


def _ensure_trusted_root(root: Path, workspace: Path, label: str) -> None:
    if not _is_relative_to(root, workspace):
        raise SecurityError(f"{label} root must stay under {workspace}")
