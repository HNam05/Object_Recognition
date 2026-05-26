from pathlib import Path


def test_model_artifacts_are_ignored_recursively() -> None:
    gitignore = Path(".gitignore").read_text(encoding="utf-8")

    assert "models/*.pt" in gitignore
    assert "models/*.pt.sha256" in gitignore
    assert "models/*.task" in gitignore
    assert "models/*.task.sha256" in gitignore
    assert "models/*.onnx" in gitignore
    assert "models/*.engine" in gitignore
    assert "models/*.bin" in gitignore
    assert "models/**/*.pt" in gitignore
    assert "models/**/*.pt.sha256" in gitignore
    assert "models/**/*.task" in gitignore
    assert "models/**/*.task.sha256" in gitignore
    assert "models/**/*.onnx" in gitignore
    assert "models/**/*.engine" in gitignore
    assert "models/**/*.bin" in gitignore


def test_private_local_artifacts_are_ignored() -> None:
    gitignore = Path(".gitignore").read_text(encoding="utf-8")

    for pattern in [".env", ".vscode/", "outputs/", "captures/", "recordings/", "data/", "datasets/"]:
        assert pattern in gitignore
