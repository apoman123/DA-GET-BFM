"""Check PoC diversity coverage, split isolation, reproducibility, and CLI behavior."""

import json
import random
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest import mock

import pytest
import torch

from model.training import build_physics_datasets
from model.training.dataset import PhysicsTrajectoryDataset
from model.training.frame_store import MemoryEpisodes
from model.training.subsets import (
    EpisodeSubsetLimits,
    apply_episode_subset,
    select_episodes,
)
from scripts import train_physics_da_get as entry

pytest_plugins = ("tests.test_online_pretraining",)


@pytest.mark.parametrize("online", [False, True])
@pytest.mark.parametrize("grouped", [False, True])
def test_subset_keeps_coverage_and_split_membership(
    online_case: tuple[Path, dict],
    online: bool,
    grouped: bool,
) -> None:
    """Retain whole episodes, exact samples, and every original nonempty record.

    Args:
        online_case (tuple[Path, dict]): Mixed-source fixtures.
        online (bool): Whether to select from raw online or processed Arrow stores.
        grouped (bool): Whether indexed samples hold all torque variants together.

    Returns:
        None: Checks cache reuse, no physics/Arrow reads during selection, exact
        history/target parity, original split membership, and random-stream isolation.
    """
    root, original = online_case
    config = dict(original, group_variants=grouped)
    path = root / f"subset-data-{online}-{grouped}.json"
    path.write_text(json.dumps(config))
    data = build_physics_datasets(
        path,
        root / f"subset-cache-{online}-{grouped}",
        online_preprocessing=online,
        online_window_frames=8 if online else 0,
        workers=1,
    )
    limits = {"max_frames_per_embodiment": 3, "max_episodes_per_embodiment": 1}
    options = {"version": 1, "seed": 17, "train": limits, "eval": limits}
    torch_state, python_state = torch.random.get_rng_state(), random.getstate()
    before_ids = list(data.train.episodes.ids)
    marker = data.train.episodes.path / "complete"
    marker_time = marker.stat().st_mtime_ns
    with mock.patch.object(
        type(data.train.episodes),
        "frames",
        side_effect=AssertionError("selection read frames"),
    ):
        selected, report = apply_episode_subset(data, options)
    assert torch.equal(torch_state, torch.random.get_rng_state())
    assert python_state == random.getstate()
    assert marker.stat().st_mtime_ns == marker_time
    assert data.train.episodes.ids == before_ids
    assert selected.records is data.records and selected.settings is data.settings
    for name in ("train", "eval"):
        parent, view = getattr(data, name), getattr(selected, name)
        assert set(view.episodes.ids) <= set(parent.episodes.ids)
        assert set(view._embodiments) == set(parent._embodiments)
        assert view.history_size == parent.history_size
        assert view.include_probes == parent.include_probes
        assert view.group_variants == parent.group_variants
        assert report[name]["coverage_preserved"]
        assert (
            report[name]["represented_records_before"]
            == report[name]["represented_records_after"]
        )
        assert report[name]["global_episode_ids"] == view.episodes.ids
        assert report[name]["episode_id_scope"] == "cache"
        lookup = {
            global_id: local for local, global_id in enumerate(parent.episodes.ids)
        }
        for index in range(len(view)):
            episode, frame, variant = view.index[index]
            parent_episode = lookup[view.episodes.ids[episode]]
            parent_index = int(
                parent.index.starts[parent_episode]
                + frame * parent.index.per_step[parent_episode]
                + max(0, variant)
            )
            expected, actual = parent[parent_index], view[index]
            for key in expected:
                if torch.is_tensor(expected[key]):
                    torch.testing.assert_close(
                        actual[key], expected[key], rtol=0, atol=0
                    )
                else:
                    assert actual[key] == expected[key]
    assert not set(selected.train.episodes.ids) & set(selected.eval.episodes.ids)
    repeated, _ = apply_episode_subset(data, options)
    assert repeated.train.episodes.ids == selected.train.episodes.ids
    unlimited, _ = apply_episode_subset(data, {"version": 1})
    assert unlimited.train.episodes.ids == data.train.episodes.ids


def test_frame_budget_is_soft_and_seed_is_fixed(online_case: tuple[Path, dict]) -> None:
    """Keep complete trajectories even when one crosses a frame budget.

    Args:
        online_case (tuple[Path, dict]): Fixture for one valid embodiment record.

    Returns:
        None: Checks soft limits, seed-dependent episode membership, absent eval
        handling, and independence from the model/global random seed.
    """
    root, config = online_case
    data_path = root / "soft-budget-data.json"
    data_path.write_text(json.dumps(config))
    data = build_physics_datasets(data_path, root / "soft-budget", workers=1)
    episodes = MemoryEpisodes(
        [(0, {"applied_torque": torch.zeros(100, 1, 1)}) for _ in range(12)]
    )
    dataset = PhysicsTrajectoryDataset(
        data.records, episodes, history_size=4, group_variants=True
    )
    limits = EpisodeSubsetLimits(150, 5)
    selected, report = select_episodes(dataset, limits, 0)
    assert len(selected.episodes) == 2 and len(selected) == 200
    assert report["selected_frames"] == 200
    assert report["episode_id_scope"] == "view"
    _, another = select_episodes(dataset, limits, 1)
    assert another["global_episode_ids"] != report["global_episode_ids"]
    torch.manual_seed(123)
    _, repeated = select_episodes(dataset, limits, 0)
    assert repeated == report
    selected_data, manifest = apply_episode_subset(
        replace(data, eval=None), {"version": 1}
    )
    assert selected_data.eval is None and manifest["eval"] is None


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "32"])
def test_subset_rejects_invalid_limits(value: object) -> None:
    """Reject ambiguous limits that could erase a represented embodiment.

    Args:
        value (object): Invalid JSON-compatible frame or episode limit.

    Returns:
        None: Confirms constructor and JSON parser reject invalid limit values.
    """
    with pytest.raises(ValueError, match="positive integer"):
        EpisodeSubsetLimits(max_frames_per_embodiment=value)
    with pytest.raises(ValueError, match="positive integer"):
        EpisodeSubsetLimits.parse({"max_episodes_per_embodiment": value})


@pytest.mark.parametrize(
    "options",
    [
        {"version": 2},
        {"version": True},
        {"version": 1, "seed": -1},
        {"version": 1, "unknown": 1},
        {"version": 1, "train": {"typo": 3}},
        {"version": 1, "eval": {"max_frames_per_embodiment": 0}},
    ],
)
def test_subset_rejects_invalid_schema(
    online_case: tuple[Path, dict], options: dict
) -> None:
    """Reject unknown options rather than silently ignoring a PoC selection rule.

    Args:
        online_case (tuple[Path, dict]): Small original source configuration.
        options (dict): Invalid version, seed, field, or split limits.

    Returns:
        None: Confirms schema rejection even when no evaluation split exists.
    """
    root, config = online_case
    data_path = root / "schema-data.json"
    data_path.write_text(json.dumps(config))
    data = build_physics_datasets(data_path, root / "schema-validation", workers=1)
    with pytest.raises(ValueError):
        apply_episode_subset(replace(data, eval=None), options)


def test_poc_entry_writes_manifest_and_reuses_cache(
    online_case: tuple[Path, dict],
) -> None:
    """Run two CPU optimizer updates through the real PoC training entry point.

    Args:
        online_case (tuple[Path, dict]): Simulated and recorded source fixtures.

    Returns:
        None: Checks manifest output, shared cache identity, and successful
        training/evaluation with the original full configs left untouched.
    """
    root, config = online_case
    data_path = root / "poc-data.json"
    data_path.write_text(json.dumps(config))
    cache = root / "poc-entry-cache"
    original = build_physics_datasets(data_path, cache, workers=1)
    subset = root / "subset.json"
    subset.write_text(
        json.dumps(
            {
                "version": 1,
                "seed": 0,
                "train": {"max_episodes_per_embodiment": 1},
                "eval": {"max_episodes_per_embodiment": 1},
            }
        )
    )
    output = root / "poc-entry-run"
    training = dict(
        data_config=str(data_path),
        cache_dir=str(cache),
        output_dir=str(output),
        subset_config=str(subset),
        use_cpu=True,
        require_cuda=False,
        max_steps=2,
        preset="tiny",
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=3,
        gradient_accumulation_steps=2,
        dataloader_num_workers=0,
        preprocess_workers=1,
        save_strategy="no",
        eval_strategy="steps",
        eval_steps=1,
        report_to="none",
        disable_tqdm=True,
    )
    path = root / "poc-training.json"
    path.write_text(json.dumps(training))
    result = subprocess.run(
        [sys.executable, "scripts/train_physics_da_get.py", str(path)],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    manifest = json.loads((output / "subset_manifest.json").read_text())
    assert manifest["train"]["coverage_preserved"]
    assert manifest["eval"]["coverage_preserved"]
    assert set(manifest["train"]["global_episode_ids"]) <= set(
        original.train.episodes.ids
    )
    assert not set(manifest["train"]["global_episode_ids"]) & set(
        manifest["eval"]["global_episode_ids"]
    )
    assert len(list(cache.glob("*/complete"))) == 1
    assert json.loads(data_path.read_text()) == config


def test_require_cuda_fails_before_data_loading(tmp_path: Path) -> None:
    """Reject accidental CPU training before expensive data preparation starts.

    Args:
        tmp_path (Path): Workspace-local training config and output directory.

    Returns:
        None: Confirms a GPU-required run fails before touching its data source.
    """
    path = tmp_path / "require-cuda.json"
    path.write_text(
        json.dumps(
            {
                "data_config": "missing-data.json",
                "output_dir": str(tmp_path / "run"),
                "use_cpu": True,
                "require_cuda": True,
                "report_to": "none",
            }
        )
    )
    with (
        mock.patch.object(sys, "argv", ["train_physics_da_get.py", str(path)]),
        mock.patch.object(entry, "build_physics_datasets") as build,
    ):
        with pytest.raises(RuntimeError, match="non-CUDA"):
            entry.main()
        build.assert_not_called()


def test_physical_probe_groups_merge_exact_source_aliases(
    online_case: tuple[Path, dict],
) -> None:
    """Prevent identical configured graphs from leaking across frozen-probe splits.

    Args:
        online_case (tuple[Path, dict]): Fixtures with static robot graph features.

    Returns:
        None: Checks name aliases share one group and changed dynamics parameters
        produce a different group. Also checks bounded large-population sampling.
    """
    import copy

    from scripts.diagnose_physics_location import physical_group_key, sample_indices

    root, config = online_case
    path = root / "probe-groups.json"
    path.write_text(json.dumps(config))
    data = build_physics_datasets(path, root / "probe-groups", workers=1)
    record = data.records[0]
    alias = copy.deepcopy(record)
    alias.name = "another_source_of_same_physics"
    alias.graph = replace(alias.graph, name="another_label")
    assert physical_group_key(alias) == physical_group_key(record)
    alias.graph.body_mass[0] *= 1.5
    assert physical_group_key(alias) != physical_group_key(record)
    assert len(sample_indices(1_000_000_000, 16, 0)) == 16
    assert sample_indices(10, 0, 0) == []


def test_bounded_online_physics_diagnostic(online_case: tuple[Path, dict]) -> None:
    """Run matched frozen-encoder physics probes without downstream control tasks.

    Args:
        online_case (tuple[Path, dict]): Mixed-source fixture directory and config.

    Returns:
        None: Confirms online cache reuse, physical-graph probe grouping, trained
        and random-encoder report branches, per-family metrics, and skipped
        downstream/head/counterfactual work under the PoC command options.
    """
    from scripts.diagnose_physics_location import main

    root, config = online_case
    path = root / "probe-online.json"
    path.write_text(
        json.dumps(
            dict(
                config,
                group_variants=True,
                sources=[
                    dict(config["sources"][0], randomized_embodiments=3),
                    *config["sources"][1:],
                ],
            )
        )
    )
    output = root / "physics-report.json"
    report = main(
        [
            "--random-init",
            "--config",
            "tiny",
            "--device",
            "cpu",
            "--data-config",
            str(path),
            "--cache-dir",
            str(root / "probe-online-cache"),
            "--online-preprocessing",
            "--online-window-frames",
            "8",
            "--probe-grouping",
            "embodiment",
            "--probe-kinds",
            "linear",
            "--skip-head-tests",
            "--counterfactuals",
            "0",
            "--operator-samples",
            "4",
            "--max-samples",
            "48",
            "--batch-size",
            "8",
            "--per-family-metrics",
            "--output",
            str(output),
        ]
    )
    assert report["data"]["probe_grouping"] == "embodiment"
    assert report["data"]["probe_groups"] >= 3
    assert report["data"]["online_preprocessing"]
    assert set(report["probes"]) == {"model", "random_encoder"}
    assert set(report["physics_metrics_by_family"]) == {"model", "random_encoder"}
    assert "head_reinit_transfer" not in report and "head_capacity" not in report
    assert output.is_file()
    assert not list((root / "probe-online-cache").glob("*/frames-*.arrow"))


def test_diagnostic_checks_pretraining_physical_overlap(
    online_case: tuple[Path, dict],
) -> None:
    """Audit exact configured-physics overlap using actual PoC/cache provenance.

    Args:
        online_case (tuple[Path, dict]): Small cached embodiment records and sources.

    Returns:
        None: Confirms shared source aliases are detected, changed physical
        parameters are distinct, and missing provenance is reported as unknown.
    """
    import copy

    from scripts.diagnose_physics_location import pretraining_overlap_report

    root, config = online_case
    path = root / "overlap-data.json"
    path.write_text(json.dumps(config))
    data = build_physics_datasets(path, root / "overlap-cache", workers=1)
    _, manifest = apply_episode_subset(
        data, {"version": 1, "train": {"max_episodes_per_embodiment": 1}}
    )
    output = root / "overlap-run"
    output.mkdir(exist_ok=True)
    checkpoint = output / "checkpoint-1"
    checkpoint.mkdir(exist_ok=True)
    (output / "subset_manifest.json").write_text(json.dumps(manifest))
    record = copy.deepcopy(data.records[manifest["train"]["coverage"][0]["record_id"]])
    record.name = "source_alias"
    overlap = pretraining_overlap_report(str(checkpoint), [record])
    assert overlap["status"] == "verified" and overlap["overlap_count"] == 1
    record.graph.body_mass[0] *= 1.5
    distinct = pretraining_overlap_report(str(checkpoint), [record])
    assert distinct["status"] == "verified" and distinct["overlap_count"] == 0
    assert pretraining_overlap_report(None, [record])["status"] == "unavailable"


def test_ood_configuration_is_reserved_for_evaluation() -> None:
    """Keep the PoC OOD robot recipes outside the full pretraining sources.

    Returns:
        None: Confirms new seeds, two topology groups, 32 intended OOD robots,
        and valid unchanged original zero-shot training exclusions.
    """
    from model.evaluation.splits import SplitManifest

    root = Path(__file__).resolve().parents[1]
    training = json.loads((root / "configs/data/pretraining_selected.json").read_text())
    evaluation = json.loads((root / "configs/data/poc_dynamics_ood.json").read_text())
    assert sum(source["count"] for source in evaluation["sources"]) == 32
    assert not {source["name"] for source in evaluation["sources"]} & {
        source["name"] for source in training["sources"]
    }
    training_seeds = {source.get("seed", 0) for source in training["sources"]}
    assert not {source["seed"] for source in evaluation["sources"]} & training_seeds
    assert (
        sum(source["ranges"]["knee_joints"] == [2] for source in evaluation["sources"])
        == 2
    )
    manifest = SplitManifest.load(root / "configs/splits/zero_shot.json")
    assert (
        manifest.check_training_config(root / "configs/data/pretraining_selected.json")
        == []
    )
    assert manifest.check_training_config(root / "configs/data/poc_dynamics_ood.json")
