"""Check lazy Arrow mapping and bounded offline locality without changing samples."""

import json
import pickle
from pathlib import Path
from unittest import mock

import torch

from model.training import build_physics_datasets
from model.training.frame_store import EpisodeWriter, ProcessedEpisodes

pytest_plugins = ("tests.test_online_pretraining",)


def test_window_cache_preserves_samples_and_bounds(
    online_case: tuple[Path, dict],
) -> None:
    """Reuse overlapping Arrow windows while keeping sample storage independent.

    Args:
        online_case (tuple[Path, dict]): Small mixed-source physics fixture.

    Returns:
        None: Verifies exact histories/labels, zero repeated Arrow reads on a hit,
        safe eviction, and empty caches after worker serialization.
    """
    root, config = online_case
    path = root / "read-windows.json"
    path.write_text(json.dumps(dict(config, group_variants=True)))
    data = build_physics_datasets(path, root / "read-windows", workers=1).train
    expected = [data[i] for i in range(4)]
    store = data.episodes
    store.configure_read_windows(4, 1)
    with mock.patch.object(
        store._shards, "read_column", wraps=store._shards.read_column
    ) as read:
        actual = data.__getitems__(list(range(4)))
        assert read.call_count > 0
        read.reset_mock()
        repeated = data.__getitems__(list(range(4)))
        assert read.call_count == 0
    for left, right, again in zip(expected, actual, repeated):
        for key in left:
            if torch.is_tensor(left[key]):
                torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
                torch.testing.assert_close(left[key], again[key], rtol=0, atol=0)
            else:
                assert left[key] == right[key] == again[key]
    actual[0]["positions"].add_(123)
    torch.testing.assert_close(
        data.__getitems__([0])[0]["positions"], expected[0]["positions"]
    )
    store._read_cache_limit = 1  # Force the documented one-oversized-window case.
    data.__getitems__([0, min(5, len(data) - 1)])
    assert len(store._read_windows) == 1
    assert store._read_window_bytes == sum(
        value.numel() * value.element_size()
        for value in next(iter(store._read_windows.values()))[2].values()
    )
    restored = pickle.loads(pickle.dumps(store))
    assert not restored._read_windows and restored._read_window_bytes == 0
    assert restored._read_cache_limit == 1


def test_only_requested_arrow_shards_are_opened(tmp_path: Path) -> None:
    """Avoid opening every shard in every spawned data worker.

    Args:
        tmp_path (Path): Workspace-local Arrow test files.

    Returns:
        None: Checks lazy shard opening and correct values before/after pickling.
    """
    folder = tmp_path / "shards"
    writer = EpisodeWriter(folder)
    for index in range(3):
        writer.add(
            0,
            {
                "applied_torque": torch.zeros(3, 1, 2),
                "value": torch.full((3, 2), float(index)),
            },
        )
        writer.checkpoint([], index + 1)
    writer.close([])
    store = ProcessedEpisodes(folder)
    assert set(store._shards._tables) == {0}
    torch.testing.assert_close(
        store.frames(2, 0, 1, ["value"])["value"], torch.full((1, 2), 2.0)
    )
    assert set(store._shards._tables) == {0, 2}
    restored = pickle.loads(pickle.dumps(store))
    assert restored._shards._tables is None
    torch.testing.assert_close(
        restored.frames(1, 0, 1, ["value"])["value"], torch.ones(1, 2)
    )
    assert set(restored._shards._tables) == {1}
