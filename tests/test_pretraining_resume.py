"""Test checkpoint recovery selection and the shell launcher's resume switches."""

import json
import os
import subprocess
import zipfile
from pathlib import Path

import pytest

from scripts.pretraining_resume import resolve_resume


def make_checkpoint(root: Path, step: int) -> Path:
    """Write minimal checkpoint metadata and ZIP states for selection tests.

    Args:
        root (Path): Temporary output directory owned by the test.
        step (int): Nonnegative checkpoint step used in the directory and state.

    Returns:
        Path: Created checkpoint directory, containing placeholder model bytes.
    """
    path = root / f"checkpoint-{step}"
    path.mkdir()
    (path / "trainer_state.json").write_text(json.dumps({"global_step": step}))
    (path / "config.json").write_text("{}")
    (path / "model.safetensors").write_bytes(b"placeholder")
    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
        with zipfile.ZipFile(path / name, "w") as archive:
            archive.writestr("data", b"state")
    return path


def test_auto_skips_partial_checkpoint(tmp_path: Path) -> None:
    """Verify automatic selection skips a newer truncated optimizer archive.

    Args:
        tmp_path (Path): Isolated pytest output directory.

    Returns:
        None: Asserts numerical step ordering and fallback to the valid state.
    """
    expected = make_checkpoint(tmp_path, 9000)
    broken = make_checkpoint(tmp_path, 10000)
    (broken / "optimizer.pt").write_bytes(b"truncated")
    assert resolve_resume("auto", str(tmp_path)) == str(expected)
    with pytest.raises(ValueError, match="Cannot resume"):
        resolve_resume(str(broken), str(tmp_path))


def test_resume_modes(tmp_path: Path) -> None:
    """Verify fresh runs, explicit paths, disabled resume, and invalid auto runs.

    Args:
        tmp_path (Path): Isolated pytest output directory.

    Returns:
        None: Asserts disabled mode does not inspect damaged checkpoints and
        automatic mode fails safely if all existing checkpoints are incomplete.
    """
    assert resolve_resume("auto", str(tmp_path)) is None
    checkpoint = make_checkpoint(tmp_path, 1)
    assert resolve_resume(str(checkpoint), str(tmp_path)) == str(checkpoint)
    (checkpoint / "scheduler.pt").unlink()
    assert resolve_resume("off", str(tmp_path)) is None
    assert resolve_resume("false", str(tmp_path)) is None
    with pytest.raises(ValueError, match="No complete"):
        resolve_resume("auto", str(tmp_path))


@pytest.mark.parametrize(
    ("arguments", "environment_mode", "expected"),
    [
        ([], "auto", "auto"),
        (["--no-resume"], "auto", "off"),
        (["--resume", "some checkpoint"], "off", "some checkpoint"),
        ([], "off", "off"),
    ],
)
def test_shell_passes_resume(
    tmp_path: Path, arguments: list[str], environment_mode: str, expected: str
) -> None:
    """Check shell switches reach Python without launching training.

    Args:
        tmp_path (Path): Temporary directory for a stub uv executable.
        arguments (list[str]): Shell launcher flags to test.
        environment_mode (str): PRETRAIN_RESUME environment value.
        expected (str): Expected final resume argument, including literal spaces.

    Returns:
        None: Asserts environment defaults and command-line precedence.
    """
    stub = tmp_path / "uv"
    stub.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    stub.chmod(0o755)
    environment = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "PRETRAIN_RESUME": environment_mode,
    }
    result = subprocess.run(
        ["bash", "scripts/run_pretraining.sh", *arguments],
        cwd=Path(__file__).resolve().parents[1],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines()[-2:] == ["--resume", expected]
