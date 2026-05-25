from pathlib import Path


def test_model_artifacts_are_ignored_recursively() -> None:
    gitignore = Path(".gitignore").read_text(encoding="utf-8")

    assert "models/*.pt" in gitignore
    assert "models/*.onnx" in gitignore
    assert "models/*.engine" in gitignore
    assert "models/*.bin" in gitignore
    assert "models/**/*.pt" in gitignore
    assert "models/**/*.onnx" in gitignore
    assert "models/**/*.engine" in gitignore
    assert "models/**/*.bin" in gitignore
