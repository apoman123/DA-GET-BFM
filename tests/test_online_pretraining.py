"""Verify online physics parity, worker behavior, and compact cache lifecycle."""

import copy
import json
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest
import torch
from torch.utils.data import DataLoader

from model.training import OnlineEpisodes, build_physics_datasets, online_store
from model.training import dataset as pipeline
from tests.test_ground import FEET, STAND
from tests.test_pretraining import ARM_JOINTS, write_lerobot_dataset, write_robots


@pytest.fixture(scope="module")
def online_case(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    """Create simulated and recorded episodes with different variant counts.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Workspace-scoped test storage.

    Returns:
        tuple[Path, dict]: Directory and source config using relative paths.
    """
    root = tmp_path_factory.mktemp("online")
    write_robots(root)
    write_lerobot_dataset(root / "recorded", episodes=2, frames=12)
    config = {
        "history_size": 4,
        "eval_fraction": 0.25,
        "seed": 13,
        "control_dt": 0.02,
        "target_normalization": "physics",
        "sources": [
            {
                "type": "synthetic",
                "name": "quad",
                "urdf": "quadruped.urdf",
                "randomized_embodiments": 1,
                "episodes_per_embodiment": 2,
                "steps": 8,
                "probe_torques": 1,
            },
            {
                "type": "huggingface",
                "name": "arms",
                "path": "recorded",
                "urdf": "humanoid.urdf",
                "joint_names": ARM_JOINTS,
                "state_indices": [0, 1, 2, 3],
                "action_key": "action",
                "action_indices": [0, 1, 2, 3],
                "action_type": "position",
                "fps": 30,
                "floating_base": False,
                "actuator_defaults": {"kp": 30.0, "kd": 1.0},
            },
        ],
    }
    return root, config


@pytest.mark.parametrize("normalization", ["physics", "data_rms"])
@pytest.mark.parametrize(
    "grouped,include_probes", [(False, True), (True, True), (True, False)]
)
def test_online_matches_offline(
    online_case: tuple[Path, dict],
    normalization: str,
    grouped: bool,
    include_probes: bool,
) -> None:
    """Compare every sample, split, and collated target with the Arrow pipeline.

    Args:
        online_case (tuple[Path, dict]): Mixed-source test inputs.
        normalization (str): Physics units or data RMS normalization.
        grouped (bool): Whether each sample contains all action variants.
        include_probes (bool): Whether nonexecuted variants are included.

    Returns:
        None: Asserts exact sample equality and seeded collator parity.
    """
    root, original = online_case
    config = dict(
        original,
        target_normalization=normalization,
        group_variants=grouped,
        include_probe_variants=include_probes,
    )
    path = root / f"{normalization}-{grouped}-{include_probes}.json"
    path.write_text(json.dumps(config))
    offline = build_physics_datasets(path, root / "offline", workers=1)
    with mock.patch.object(
        online_store, "process_episode", wraps=online_store.process_episode
    ) as process:
        online = build_physics_datasets(
            path, root / "online", online_preprocessing=True
        )
        assert process.call_count == 0
        assert isinstance(online.train.episodes, OnlineEpisodes)
        assert len(online.train) == len(offline.train)
        assert len(online.eval) == len(offline.eval)
        assert online.train.episodes.ids == offline.train.episodes.ids
        for expected, actual in [
            (offline.train, online.train),
            (offline.eval, online.eval),
        ]:
            for index in range(len(expected)):
                left, right = expected[index], actual[index]
                assert left.keys() == right.keys()
                for key in left:
                    if torch.is_tensor(left[key]):
                        torch.testing.assert_close(
                            left[key], right[key], rtol=0, atol=0
                        )
                    else:
                        assert left[key] == right[key]
        assert process.call_count == 4
    indices = [0, len(online.train) // 2, len(online.train) - 1]
    torch.manual_seed(42)
    expected_batch = offline.collator()([offline.train[index] for index in indices])
    torch.manual_seed(42)
    actual_batch = online.collator()(online.train.__getitems__(indices))
    for key in expected_batch:
        torch.testing.assert_close(expected_batch[key], actual_batch[key])
    if normalization == "data_rms":
        for expected, actual in zip(offline.records, online.records):
            for key in (
                "acceleration_scale",
                "response_scale",
                "base_acceleration_scale",
                "effect_scales",
            ):
                torch.testing.assert_close(getattr(expected, key), getattr(actual, key))
    entry = online.train.episodes.path
    assert not list(entry.glob("*.arrow"))
    assert len(list(entry.glob("trajectory-*.pt"))) == 4


def test_physics_mode_defers_computation_and_reuses_raw_cache(
    online_case: tuple[Path, dict],
) -> None:
    """Prepare/reopen physics input caches without computing derived features.

    Args:
        online_case (tuple[Path, dict]): Mixed-source test inputs.

    Returns:
        None: Verifies delayed computation, cache reuse, and mode separation.
    """
    root, config = online_case
    path = root / "deferred.json"
    path.write_text(json.dumps(config))
    with mock.patch.object(
        pipeline, "process_episode", side_effect=AssertionError("eager physics")
    ):
        result = build_physics_datasets(
            path, root / "deferred", online_preprocessing=True
        )
    entry = result.train.episodes.path
    marker_time = (entry / "complete").stat().st_mtime_ns
    with mock.patch.object(
        pipeline, "load_source", side_effect=AssertionError("source reloaded")
    ):
        again = build_physics_datasets(
            path, root / "deferred", online_preprocessing=True, online_cache_mb=1
        )
    assert (entry / "complete").stat().st_mtime_ns == marker_time
    assert again.train.episodes.cache_bytes == 1 << 20
    assert result.train.episodes._cache == {}
    assert entry.name.startswith("online-")


def test_online_cache_eviction_batch_order_and_worker_serialization(
    online_case: tuple[Path, dict],
) -> None:
    """Check LRU eviction, mutation isolation, and deterministic recomputation.

    Args:
        online_case (tuple[Path, dict]): Mixed-source test inputs.

    Returns:
        None: Verifies one-entry oversized caches and empty serialized caches.
    """
    root, config = online_case
    path = root / "eviction.json"
    path.write_text(json.dumps(config))
    data = build_physics_datasets(
        path, root / "eviction", online_preprocessing=True
    ).train
    store = data.episodes
    store.cache_bytes = 1
    first = copy.deepcopy(data[0])
    other = next(
        index for index in range(len(data)) if data.index[index][0] != data.index[0][0]
    )
    data[other]
    assert len(store._cache) == 1
    with mock.patch.object(
        online_store, "process_episode", wraps=online_store.process_episode
    ) as process:
        items = [0, other, 0, other]
        batch = data.__getitems__(items)
        assert process.call_count <= 2
    for expected_index, sample in zip(items, batch):
        assert sample["embodiment"] == data.embodiment_of(expected_index)
    for key, value in first.items():
        if torch.is_tensor(value):
            torch.testing.assert_close(value, batch[0][key], rtol=0, atol=0)
    # Reading frames returns independent storage, even with overlapping histories.
    episode_index = data.index[0][0]
    before = store.frames(episode_index, 0, 1, ["positions"])["positions"]
    changed = store.frames(episode_index, 0, 1, ["positions"])["positions"]
    changed.add_(100)
    torch.testing.assert_close(
        store.frames(episode_index, 0, 1, ["positions"])["positions"], before
    )
    restored = pickle.loads(pickle.dumps(store))
    assert not restored._cache
    torch.testing.assert_close(
        restored.frames(episode_index, 0, 1, ["positions"])["positions"], before
    )
    store._pid = -1
    store.frames(episode_index, 0, 1, ["positions"])
    assert len(store._cache) == 1


def test_online_spawn_dataloader(online_case: tuple[Path, dict]) -> None:
    """Fetch complete batches in spawned workers and compare serial results.

    Args:
        online_case (tuple[Path, dict]): Mixed-source test inputs.

    Returns:
        None: Checks worker pickling, sample order, and frame tensor equality.
    """
    root, config = online_case
    path = root / "workers.json"
    path.write_text(json.dumps(config))
    data = build_physics_datasets(
        path, root / "workers", online_preprocessing=True
    ).train
    expected = next(iter(DataLoader(data, batch_size=4)))
    loader = DataLoader(
        data, batch_size=4, num_workers=2, multiprocessing_context="spawn"
    )
    actual = next(iter(loader))
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key])


def test_online_preparation_resumes_and_rebuilds(
    online_case: tuple[Path, dict],
) -> None:
    """Resume completed sources after a later source fails, then rebuild on request.

    Args:
        online_case (tuple[Path, dict]): Mixed-source test inputs.

    Returns:
        None: Verifies source checkpoints and explicit cache rebuild behavior.
    """
    root, config = online_case
    path = root / "resume-online.json"
    path.write_text(json.dumps(config))
    original_loader = pipeline.load_source

    def fail_recorded(*args: object, **kwargs: object) -> tuple:
        """Inject a recorded-source failure after the simulated source completes.

        Args:
            *args (object): Positional source-loader arguments.
            **kwargs (object): Optional source-loader keyword arguments.

        Returns:
            tuple: Static robots and trajectories for nonrecorded sources.

        Raises:
            RuntimeError: The requested source is recorded data.
        """
        if args[0]["type"] == "huggingface":
            raise RuntimeError("interrupted source")
        return original_loader(*args, **kwargs)

    with (
        mock.patch.object(pipeline, "load_source", side_effect=fail_recorded),
        pytest.raises(RuntimeError, match="interrupted source"),
    ):
        build_physics_datasets(path, root / "resume-online", online_preprocessing=True)
    with mock.patch.object(pipeline, "load_source", wraps=original_loader) as load:
        result = build_physics_datasets(
            path, root / "resume-online", online_preprocessing=True
        )
        assert load.call_count == 1
        assert load.call_args.args[0]["type"] == "huggingface"
    with mock.patch.object(pipeline, "load_source", wraps=original_loader) as load:
        rebuilt = build_physics_datasets(
            path, root / "resume-online", online_preprocessing=True, rebuild=True
        )
        assert load.call_count == 2
    assert len(rebuilt.train) == len(result.train)


@pytest.mark.parametrize(
    "option,value",
    [
        ("online_cache_mb", 0),
        ("online_cache_mb", True),
        ("online_cache_mb", 1.5),
        ("online_preprocessing", "false"),
    ],
)
def test_invalid_online_options(
    online_case: tuple[Path, dict], option: str, value: object
) -> None:
    """Reject malformed run settings before source loading or disk writes.

    Args:
        online_case (tuple[Path, dict]): Mixed-source test inputs.
        option (str): Name of the invalid online-mode argument.
        value (object): Value that violates its declared type or range.

    Returns:
        None: Asserts an actionable ValueError naming the invalid option.
    """
    _, config = online_case
    with pytest.raises(ValueError, match=option):
        build_physics_datasets(config, **{option: value})


def test_training_json_and_preparation_script(online_case: tuple[Path, dict]) -> None:
    """Run preparation and one CPU Trainer step using the same online JSON.

    Args:
        online_case (tuple[Path, dict]): Mixed-source test inputs.

    Returns:
        None: Verifies both entry points honor online mode without Arrow output.
    """
    root, config = online_case
    data_path = root / "script-data.json"
    data_path.write_text(json.dumps(config))
    # The temporary directory stays under pytest's configured workspace base.
    with tempfile.TemporaryDirectory(dir=root) as folder:
        run_root = Path(folder)
        training_path = run_root / "training.json"
        training_path.write_text(
            json.dumps(
                {
                    "data_config": str(data_path),
                    "cache_dir": str(run_root / "cache"),
                    "output_dir": str(run_root / "run"),
                    "online_preprocessing": True,
                    "online_cache_mb": 1,
                    "preset": "small",
                    "hidden_size": 32,
                    "num_hidden_layers": 1,
                    "intermediate_size": 64,
                    "max_steps": 1,
                    "per_device_train_batch_size": 2,
                    "dataloader_num_workers": 2,
                    "dataloader_persistent_workers": True,
                    "dataloader_prefetch_factor": 1,
                    "save_strategy": "no",
                    "eval_strategy": "no",
                    "report_to": "none",
                    "use_cpu": True,
                }
            )
        )
        for script in ("preprocess_physics_data.py", "train_physics_da_get.py"):
            result = subprocess.run(
                [sys.executable, f"scripts/{script}", str(training_path)],
                check=False,
                capture_output=True,
                text=True,
                timeout=120,
            )
            assert result.returncode == 0, result.stdout + result.stderr
        assert list((run_root / "cache").glob("online-*/complete"))
        assert not list((run_root / "cache").rglob("*.arrow"))


@pytest.mark.parametrize("source_type", ["floating", "mujoco"])
def test_online_floating_and_contact_targets(
    online_case: tuple[Path, dict], source_type: str
) -> None:
    """Preserve base, support/contact masks, probe labels, and episode boundaries.

    Args:
        online_case (tuple[Path, dict]): Test robot assets and default data config.
        source_type (str): Floating synthetic or MuJoCo ground-contact simulation.

    Returns:
        None: Verifies every first/last-frame tensor against offline processing.
    """
    root, original = online_case
    source = dict(original["sources"][0], base_modes=["floating"], steps=20)
    if source_type == "mujoco":
        pytest.importorskip("mujoco")
        source.update(
            type="mujoco",
            contact_links=FEET,
            nominal_pose=STAND,
            gain_scale=3.0,
            push_probability=0.0,
        )
    config = dict(original, sources=[source], group_variants=True)
    path = root / f"{source_type}.json"
    path.write_text(json.dumps(config))
    offline = build_physics_datasets(path, root / "base-parity", workers=1)
    online = build_physics_datasets(
        path, root / "base-parity", online_preprocessing=True
    )
    for expected, actual in [
        (offline.train, online.train),
        (offline.eval, online.eval),
    ]:
        for index in (0, len(expected) - 1):
            left, right = expected[index], actual[index]
            assert right["floating_base"]
            for key, value in left.items():
                if torch.is_tensor(value):
                    torch.testing.assert_close(value, right[key], rtol=0, atol=0)
                else:
                    assert value == right[key]
