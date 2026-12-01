"""Guard selected-only offline preprocessing, original seeds, and cache reuse."""

import json
from pathlib import Path
from unittest import mock

import pytest
import torch

from model.training import build_physics_datasets, subset_cache
from model.training import dataset as pipeline
from model.training.subsets import apply_episode_subset

pytest_plugins = ("tests.test_online_pretraining",)


def compare_samples(expected: object, actual: object) -> None:
    """Compare every selected sample and tensor value in matching dataset views.

    Args:
        expected (object): Reference PhysicsTrajectoryDataset.
        actual (object): Selected offline PhysicsTrajectoryDataset.

    Returns:
        None: Asserts exact parity of cached labels, history, flags, and variants.
    """
    assert len(expected) == len(actual)
    for index in range(len(expected)):
        left, right = expected[index], actual[index]
        assert left.keys() == right.keys()
        for key in left:
            if torch.is_tensor(left[key]):
                torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
            else:
                assert left[key] == right[key]


def test_offline_processes_only_selected_raw_episodes(
    online_case: tuple[Path, dict],
) -> None:
    """Reuse raw inputs and process precisely the union of selected split episodes.

    Args:
        online_case (tuple[Path, dict]): Mixed-source raw trajectories and config.

    Returns:
        None: Verifies no source reload/full preprocessing, original proposal
        seeds, exact online/offline parity, fixed splits, and independent keys.
    """
    root, config = online_case
    path = root / "before-physics.json"
    path.write_text(json.dumps(config))
    cache = root / "selected-physics"
    raw = build_physics_datasets(path, cache, workers=1, online_preprocessing=True)
    rules = {
        "version": 1,
        "seed": 0,
        "train": {"max_episodes_per_embodiment": 1},
        "eval": {"max_episodes_per_embodiment": 1},
    }
    expected, report = apply_episode_subset(raw, rules)
    ids = sorted(
        set(report["train"]["global_episode_ids"])
        | set(report["eval"]["global_episode_ids"])
    )
    with (
        mock.patch.object(
            pipeline, "load_source", side_effect=AssertionError("reloaded sources")
        ),
        mock.patch.object(
            pipeline, "_write_entry", side_effect=AssertionError("full preprocessing")
        ),
        mock.patch.object(
            subset_cache, "process_episode", wraps=subset_cache.process_episode
        ) as process,
    ):
        actual = build_physics_datasets(path, cache, workers=1, subset_config=rules)
        assert process.call_count == len(ids)
        metadata = raw.train.episodes._metadata
        assert [call.kwargs["seed"] for call in process.call_args_list] == [
            metadata[index]["seed"] for index in ids
        ]
    assert len(ids) < len(raw.train.episodes) + len(raw.eval.episodes)
    compare_samples(expected.train, actual.train)
    compare_samples(expected.eval, actual.eval)
    manifest = actual.subset_report
    assert manifest["preprocessing"] == "selected_episodes_only"
    assert (
        manifest["train"]["global_episode_ids"] == report["train"]["global_episode_ids"]
    )
    assert not set(manifest["train"]["cache_episode_ids"]) & set(
        manifest["eval"]["cache_episode_ids"]
    )
    assert len(actual.train.episodes._meta_all["episodes"]) == len(ids)
    assert actual.train.episodes.path.name.startswith("subset-")
    with mock.patch.object(
        subset_cache, "_selected_results", side_effect=AssertionError("reprocessed")
    ):
        reused = build_physics_datasets(path, cache, workers=1, subset_config=rules)
    compare_samples(actual.train, reused.train)
    assert reused.subset_report == manifest
    another = build_physics_datasets(
        path, cache, workers=1, subset_config={**rules, "seed": 4}
    )
    assert another.train.episodes.path != actual.train.episodes.path


def test_cold_subset_skips_unselected_physics_and_full_cache(
    online_case: tuple[Path, dict],
) -> None:
    """Prepare missing raw inputs without deriving labels for unselected episodes.

    Args:
        online_case (tuple[Path, dict]): Mixed recorded and simulated sources.

    Returns:
        None: Checks cold physics and data_rms modes process only selected
        episodes, with training-only RMS calibration and no complete full Arrow cache.
    """
    root, original = online_case
    rules = {
        "version": 1,
        "train": {"max_episodes_per_embodiment": 1},
        "eval": {"max_episodes_per_embodiment": 1},
    }
    for normalization in ("physics", "data_rms"):
        path = root / f"cold-{normalization}.json"
        path.write_text(json.dumps(dict(original, target_normalization=normalization)))
        cache = root / f"cold-cache-{normalization}"
        with (
            mock.patch.object(
                pipeline,
                "process_episode",
                side_effect=AssertionError("unselected statistics scan"),
            ),
            mock.patch.object(
                pipeline, "_write_entry", side_effect=AssertionError("full cache")
            ),
            mock.patch.object(
                subset_cache, "process_episode", wraps=subset_cache.process_episode
            ) as process,
        ):
            data = build_physics_datasets(path, cache, workers=1, subset_config=rules)
        report = data.subset_report
        expected_count = (
            report["train"]["selected_episodes"] + report["eval"]["selected_episodes"]
        )
        assert process.call_count == expected_count
        assert len(list(cache.glob("subset-*/complete"))) == 1
        assert not (
            cache
            / pipeline._cache_key(json.loads(path.read_text()), path.parent)
            / "complete"
        ).exists()
        assert (
            report["train"]["coverage_preserved"]
            and report["eval"]["coverage_preserved"]
        )
        if normalization == "data_rms":
            assert report["normalization_statistics"] == "selected_training_only"
        assert all(
            torch.isfinite(record.acceleration_scale).all() for record in data.records
        )


def test_subset_preprocess_entry_reuses_selected_cache(
    online_case: tuple[Path, dict],
) -> None:
    """Use the same PoC cache from the explicit preprocess CLI and training API.

    Args:
        online_case (tuple[Path, dict]): Small source paths and options.

    Returns:
        None: Confirms the offline preprocessing command forwards subset_config
        and reuses the derived cache rather than preparing all sources again.
    """
    from scripts.preprocess_physics_data import main

    root, config = online_case
    path = root / "preprocess-subset-data.json"
    path.write_text(json.dumps(config))
    rules = root / "preprocess-subset-rules.json"
    rules.write_text(
        json.dumps(
            {
                "version": 1,
                "train": {"max_episodes_per_embodiment": 1},
                "eval": {"max_episodes_per_embodiment": 1},
            }
        )
    )
    cache = root / "preprocess-subset-cache"
    training = root / "preprocess-subset-training.json"
    training.write_text(
        json.dumps(
            {
                "data_config": str(path),
                "cache_dir": str(cache),
                "online_preprocessing": False,
                "subset_config": str(rules),
                "preprocess_workers": 1,
            }
        )
    )
    main([str(training)])
    with mock.patch.object(
        subset_cache, "_selected_results", side_effect=AssertionError("reprocessed")
    ):
        actual = build_physics_datasets(path, cache, subset_config=rules, workers=1)
        main([str(training)])
    assert actual.subset_report["preprocessing"] == "selected_episodes_only"


def test_parallel_subset_matches_serial(
    online_case: tuple[Path, dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preserve selected episode seeds and labels across spawned physics workers.

    Args:
        online_case (tuple[Path, dict]): Small source fixture paths and options.
        monkeypatch (pytest.MonkeyPatch): Forces the pool path for small fixtures.

    Returns:
        None: Confirms two-process selected preprocessing matches serial results.
    """
    root, config = online_case
    path = root / "parallel-subset.json"
    path.write_text(json.dumps(config))
    rules = {
        "version": 1,
        "train": {"max_episodes_per_embodiment": 1},
        "eval": {"max_episodes_per_embodiment": 1},
    }
    serial = build_physics_datasets(
        path, root / "serial-subset", workers=1, subset_config=rules
    )
    monkeypatch.setattr(subset_cache, "PARALLEL_MIN_FRAMES", 0)
    parallel = build_physics_datasets(
        path, root / "parallel-subset", workers=2, subset_config=rules
    )
    compare_samples(serial.train, parallel.train)
    compare_samples(serial.eval, parallel.eval)
