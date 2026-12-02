"""Select complete local Trainer checkpoints without loading PyTorch tensors."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path


def validate_checkpoint(path: Path) -> None:
    """Check the files needed to resume this project's standard Trainer runs.

    Args:
        path (Path): Directory containing a full, unsharded Trainer checkpoint.

    Returns:
        None: Reads checkpoint metadata and checks ZIP checksums on saved states.

    Raises:
        ValueError: Required files are absent, empty, unreadable, or corrupted.
    """
    try:
        state = json.loads((path / "trainer_state.json").read_text())
        if not isinstance(state.get("global_step"), int):
            raise ValueError("trainer_state.json has no integer global_step")
        json.loads((path / "config.json").read_text())
        models = [path / "model.safetensors", path / "pytorch_model.bin"]
        if not any(item.is_file() and item.stat().st_size > 0 for item in models):
            raise ValueError("missing unsharded model weights")
        random_states = list(path.glob("rng_state*.pth"))
        if not random_states:
            raise ValueError("missing RNG state")
        for item in [path / "optimizer.pt", path / "scheduler.pt", *random_states]:
            with zipfile.ZipFile(item) as archive:
                if not archive.namelist() or archive.testzip() is not None:
                    raise ValueError(f"corrupted state: {item.name}")
    except (OSError, ValueError, zipfile.BadZipFile, EOFError) as exc:
        raise ValueError(f"Cannot resume checkpoint {path}: {exc}") from exc


def resolve_resume(selection: str, output_dir: str) -> str | None:
    """Resolve an explicit resume switch or find the latest complete checkpoint.

    Args:
        selection (str): ``auto`` to search, ``off`` to disable, or a checkpoint
            directory. Boolean spellings true/false and 1/0 are also accepted.
        output_dir (str): Training output directory searched in automatic mode.

    Returns:
        str | None: Validated checkpoint path, or None for a fresh run. Prints
        the selection and reasons for skipping incomplete checkpoints.

    Raises:
        ValueError: An explicitly requested checkpoint is incomplete or invalid,
            or automatic mode finds checkpoints but none is complete.
    """
    mode = selection.lower()
    if mode in ("off", "false", "0"):
        print("Resume disabled: starting a new training run.", flush=True)
        return None
    if mode not in ("auto", "true", "1"):
        path = Path(selection).expanduser()
        validate_checkpoint(path)
        print(f"Resuming from {path}", flush=True)
        return str(path)
    candidates = []
    for path in Path(output_dir).glob("checkpoint-*"):
        suffix = path.name.removeprefix("checkpoint-")
        if path.is_dir() and suffix.isdigit():
            candidates.append((int(suffix), path))
    for _, path in sorted(candidates, reverse=True):
        try:
            validate_checkpoint(path)
        except ValueError as exc:
            print(f"Skipping incomplete checkpoint: {exc}", flush=True)
            continue
        print(f"Resuming from {path}", flush=True)
        return str(path)
    if candidates:
        raise ValueError(
            "No complete resumable checkpoint found. Use --no-resume to "
            "explicitly start a new run, or specify another checkpoint."
        )
    print("No checkpoint found: starting a new training run.", flush=True)
    return None
