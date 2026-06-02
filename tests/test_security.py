import pytest
from pathlib import Path
from src.ingestion.security import PathValidator, YamlSafeLoader


def test_path_validator_valid_path(tmp_path: Path):
    # Setup
    base_dir = tmp_path / "data"
    base_dir.mkdir()
    valid_file = base_dir / "test_note.md"
    valid_file.write_text("content")

    validator = PathValidator(base_dir=base_dir)

    # Execute
    resolved_path = validator.validate(valid_file)

    # Assert
    assert resolved_path.resolve() == valid_file.resolve()
    assert resolved_path.is_relative_to(base_dir)


def test_path_validator_outside_base_dir(tmp_path: Path):
    # Setup
    base_dir = tmp_path / "data"
    base_dir.mkdir()
    
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    malicious_file = outside_dir / "secret.md"
    malicious_file.write_text("sensitive data")

    validator = PathValidator(base_dir=base_dir)

    # Execute & Assert
    with pytest.raises(PermissionError) as exc_info:
        validator.validate(malicious_file)
    
    assert "Acesso negado" in str(exc_info.value)
    assert "Path Traversal" in str(exc_info.value)


def test_path_validator_nonexistent_file(tmp_path: Path):
    # Setup
    base_dir = tmp_path / "data"
    base_dir.mkdir()
    non_existent = base_dir / "ghost.md"

    validator = PathValidator(base_dir=base_dir)

    # Execute & Assert
    with pytest.raises(FileNotFoundError):
        validator.validate(non_existent)


def test_yaml_safe_loader_safe_content():
    # Setup
    safe_yaml = """
    title: Test Title
    tags: [tag1, tag2]
    created: 2026-06-02
    word_count: 42
    """
    
    # Execute
    result = YamlSafeLoader.parse(safe_yaml, source="test")
    
    # Assert
    assert result["title"] == "Test Title"
    assert result["tags"] == ["tag1", "tag2"]
    assert result["word_count"] == 42


def test_yaml_safe_loader_unsafe_deserialization():
    # Setup
    # Attempted Python object execution exploit
    unsafe_yaml = """
    title: Exploit Attempt
    exploit: !!python/object/apply:subprocess.Popen [["calc.exe"]]
    """
    
    # Execute
    result = YamlSafeLoader.parse(unsafe_yaml, source="exploit_test")
    
    # Assert
    # safe_load should fail to deserialize the python object, leading to an empty dictionary or skipped keys.
    # In YamlSafeLoader.parse, we catch any YAMLError and return an empty dictionary.
    assert result == {}


def test_yaml_safe_loader_malformed_yaml():
    # Setup
    malformed_yaml = """
    title: Malformed
    tags: [unclosed, bracket
    """
    
    # Execute
    result = YamlSafeLoader.parse(malformed_yaml, source="malformed_test")
    
    # Assert
    # Should catch error and return empty dict
    assert result == {}
