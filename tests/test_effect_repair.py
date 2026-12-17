"""Check full-period probe targets and causal residual effect predictions."""

import json
import pickle
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from model import DaGetConfig, EmbodimentGraph, actuator_specs
from model.pretraining import DaGetForPhysicsPretraining, DaGetPhysicsPretrainingConfig
from model.training import (
    CollatorSettings,
    PhysicsDataCollator,
    PhysicsTrajectoryDataset,
)
from model.training.episodes import (
    EmbodimentRecord,
    Trajectory,
    _effect_targets,
    process_episode,
)
from model.training.frame_store import EpisodeWriter, ProcessedEpisodes
from model.training.ground_sim import ground_specs, simulate_ground
from scripts.diagnose_effect import TARGETS, component_errors, effect_predictions
from tests.test_embodiment import quadruped
from tests.test_ground import FEET, STAND


@pytest.fixture
def ground_case() -> tuple[EmbodimentRecord, Trajectory]:
    """Generate a small deterministic robot episode with full-period probes.

    Returns:
        tuple[EmbodimentRecord, Trajectory]: A grounded quadruped and its rollout.
    """
    graph = EmbodimentGraph.from_urdf(quadruped(), floating_base=True)
    record = EmbodimentRecord.build(
        "quad",
        graph,
        ground_specs(actuator_specs(graph)),
        contact_links=FEET,
    )
    settings = dict(
        episodes=1,
        steps=32,
        dt=0.02,
        probes=1,
        interval=1000,
        nominal_pose=STAND,
        push_probability=0.0,
        gain_scale=3.0,
    )
    trajectory = simulate_ground(
        0, record, settings, torch.Generator().manual_seed(11)
    )[0]
    return record, trajectory


def test_probe_effect_targets_use_simulated_next_state(
    ground_case: tuple[EmbodimentRecord, Trajectory],
) -> None:
    """Compare all probe labels to independent FK of stored simulator next states.

    Args:
        ground_case (tuple): Ground robot and full-period simulator trajectory.

    Returns:
        None: Asserts label equality, finite next states, and legacy probe masking.
    """
    record, trajectory = ground_case
    episode = process_episode(record, trajectory)
    rotation = trajectory.base_orientation
    relative = rotation.transpose(-1, -2) @ trajectory.probe_next_base_orientation[:, 0]
    shift = (
        rotation.transpose(-1, -2)
        @ (trajectory.probe_next_base_position[:, 0] - trajectory.base_position)[
            ..., None
        ]
    ).squeeze(-1)
    expected = _effect_targets(
        record.graph,
        record.graph.forward_kinematics(trajectory.positions),
        trajectory.probe_next_positions[:, 0],
        trajectory.probe_next_velocities[:, 0],
        (
            relative,
            shift,
            trajectory.probe_next_base_linear_velocity[:, 0],
            trajectory.probe_next_base_angular_velocity[:, 0],
        ),
    )
    for key, value, scale in zip(
        TARGETS,
        expected,
        (
            record.graph.characteristic_length,
            1.0,
            record.graph.characteristic_length,
            1.0,
        ),
    ):
        torch.testing.assert_close(episode[key][:, 1], (value / scale).float())
    assert episode["effect_valid"][:, 1].all()
    legacy = replace(trajectory, probe_next_positions=None, probe_next_velocities=None)
    old = process_episode(record, legacy)
    assert not old["effect_valid"][:, 1].any()
    torch.testing.assert_close(old["acceleration"], episode["acceleration"])


def test_residual_initialization_equals_causal_baseline_and_round_trips(
    ground_case: tuple[EmbodimentRecord, Trajectory],
    tmp_path: Path,
) -> None:
    """Verify residual initial predictions, gradients, and checkpoint semantics.

    Args:
        ground_case (tuple): Ground robot and full-period simulator trajectory.
        tmp_path (Path): Workspace-local checkpoint round-trip directory.

    Returns:
        None: Checks all four baseline predictions and a finite backward pass.
    """
    record, trajectory = ground_case
    episode = process_episode(record, trajectory)
    dataset = PhysicsTrajectoryDataset([record], [(0, episode)], 2, group_variants=True)
    collator = PhysicsDataCollator(
        [record], 2, CollatorSettings(target_normalization="physics")
    )
    batch = collator([dataset[3], dataset[7]])
    encoder = DaGetConfig(
        input_size=collator.token_builder.token_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
    )
    config = DaGetPhysicsPretrainingConfig.from_encoder_config(
        encoder,
        effect_prediction_mode="residual",
    )
    model = DaGetForPhysicsPretraining(config).eval()
    output = model(**batch)
    for name in TARGETS:
        torch.testing.assert_close(
            output.predictions[name],
            batch[name.replace("effect_", "effect_reference_", 1)],
        )
        torch.testing.assert_close(
            effect_predictions(model, batch)[name], output.predictions[name]
        )
    expected = component_errors(
        {name: output.predictions[name] for name in TARGETS},
        batch,
        [1.0] * 4,
    )
    valid = batch["effect_mask"].any(-1)
    torch.testing.assert_close(
        expected[valid].sum(-1).mean(), output.loss_components["effect"]
    )
    torch.testing.assert_close(
        sum(
            output.loss_components[f"effect_{name}"]
            for name in ("position", "rotation", "linear_velocity", "angular_velocity")
        ),
        output.loss_components["effect"],
    )
    output.loss.backward()
    assert model.effect_head[-1].weight.grad.abs().sum() > 0
    assert torch.isfinite(model.effect_head[-1].weight.grad).all()
    model.save_pretrained(tmp_path)
    restored = DaGetForPhysicsPretraining.from_pretrained(tmp_path).eval()
    assert restored.config.effect_prediction_mode == "residual"
    torch.testing.assert_close(restored(**batch).loss, output.loss)


def test_residual_mode_rejects_legacy_batches(
    ground_case: tuple[EmbodimentRecord, Trajectory],
) -> None:
    """Prevent silently evaluating residual weights without their causal reference.

    Args:
        ground_case (tuple): Ground robot and full-period simulator trajectory.

    Returns:
        None: Asserts a clear error instead of reinterpreting residual outputs.
    """
    record, trajectory = ground_case
    episode = process_episode(record, trajectory)
    del episode["effect_current_linear_velocity"]
    del episode["effect_current_angular_velocity"]
    dataset = PhysicsTrajectoryDataset([record], [(0, episode)], 2, group_variants=True)
    collator = PhysicsDataCollator(
        [record], 2, CollatorSettings(target_normalization="physics")
    )
    batch = collator([dataset[3]])
    config = DaGetPhysicsPretrainingConfig.from_encoder_config(
        DaGetConfig(
            input_size=collator.token_builder.token_size,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
        ),
        effect_prediction_mode="residual",
    )
    with pytest.raises(ValueError, match="rebuilt cache"):
        DaGetForPhysicsPretraining(config).eval()(**batch)


def test_column_overlay_preserves_base_views_and_pickling(tmp_path: Path) -> None:
    """Verify repaired columns override independently owned base-frame slices.

    Args:
        tmp_path (Path): Workspace-local base and repaired cache directories.

    Returns:
        None: Checks mixed reads, reordered subsets, window reuse, and workers.
    """
    base = tmp_path / "base"
    patch = tmp_path / "patch"
    writer = EpisodeWriter(base)
    for index in range(2):
        writer.add(
            index,
            {
                "applied_torque": torch.zeros(4, 1, 2),
                "original": torch.full((4, 2), float(index)),
                "repaired": torch.zeros(4, 2),
                "dt": torch.tensor(0.02),
            },
        )
    writer.close([])
    writer = EpisodeWriter(patch)
    for index in range(2):
        writer.add(
            index,
            {
                "applied_torque": torch.zeros(4, 1, 2),
                "repaired": torch.full((4, 2), 10.0 + index),
                "dt": torch.tensor(0.02),
            },
        )
    writer.close([])
    path = patch / "episodes.json"
    metadata = json.loads(path.read_text())
    metadata["base_cache"] = str(base)
    path.write_text(json.dumps(metadata))
    store = ProcessedEpisodes(patch).subset([1, 0])
    store.configure_read_windows(2, 1)
    with store.batch_reads([(0, 1), (1, 1)], 0, [], ["original", "repaired"]):
        for index, original in enumerate((1.0, 0.0)):
            frames = store.frames(index, 1, 2, ["original", "repaired"])
            torch.testing.assert_close(frames["original"], torch.full((1, 2), original))
            torch.testing.assert_close(
                frames["repaired"], torch.full((1, 2), 10.0 + original)
            )
            frames["original"].add_(999)
    restored = pickle.loads(pickle.dumps(store))
    torch.testing.assert_close(
        restored.frames(0, 1, 2, ["original"])["original"], torch.ones(1, 2)
    )
    assert restored.scalar(0, "dt") == pytest.approx(0.02)
    assert not restored._read_windows


@pytest.mark.parametrize("move_overlays", [False, True])
def test_moved_overlay_chain(tmp_path: Path, move_overlays: bool) -> None:
    """Read inherited and overridden columns after relocating cached data.

    Args:
        tmp_path (Path): Temporary cache roots within the workspace.
        move_overlays (bool): Move the entire chain when true, or just its base.

    Returns:
        None: Verifies recursive resolution, frame values, split views, pickling,
        unchanged metadata, and actionable errors for missing dependencies.
    """
    original = tmp_path / "original"
    relocated = tmp_path / "relocated"
    relocated.mkdir()
    for name, column, value, base in (
        ("base", "original", 1.0, None),
        ("effect", "repaired", 2.0, "base"),
        ("context", "context", 3.0, "effect"),
    ):
        entry = original / name
        writer = EpisodeWriter(entry)
        writer.add(0, {
            "applied_torque": torch.zeros(4, 1, 2),
            column: torch.full((4, 2), value),
        })
        writer.close([])
        if base is not None:
            metadata_path = entry / "episodes.json"
            metadata = json.loads(metadata_path.read_text())
            metadata["base_cache"] = str(original / base)
            metadata_path.write_text(json.dumps(metadata))
    before = (original / "effect" / "episodes.json").read_text()
    (original / "base").rename(relocated / "base")
    if move_overlays:
        (original / "effect").rename(relocated / "effect")
        (original / "context").rename(relocated / "context")
    overlay_root = relocated if move_overlays else original
    store = ProcessedEpisodes(
        overlay_root / "context", cache_dir=None if move_overlays else relocated
    )
    restored = pickle.loads(pickle.dumps(store.subset([0])))
    frames = restored.frames(0, 1, 3, ["original", "repaired", "context"])
    for column, value in (("original", 1.0), ("repaired", 2.0), ("context", 3.0)):
        torch.testing.assert_close(frames[column], torch.full((2, 2), value))
    assert (overlay_root / "effect" / "episodes.json").read_text() == before
    (relocated / "base" / "complete").unlink()
    with pytest.raises(FileNotFoundError, match="Move the complete base entry"):
        ProcessedEpisodes(overlay_root / "context", cache_dir=relocated)


def test_overlay_prefers_configured_base(tmp_path: Path) -> None:
    """Use the configured cache root even when the recorded base still exists.

    Args:
        tmp_path (Path): Temporary workspace-local original and replacement roots.

    Returns:
        None: Verifies that the cache root override controls which base is read.
    """
    for root, value in (("original", 1.0), ("replacement", 99.0)):
        writer = EpisodeWriter(tmp_path / root / "base")
        writer.add(0, {
            "applied_torque": torch.zeros(2, 1, 1),
            "original": torch.full((2, 1), value),
        })
        writer.close([])
    patch = tmp_path / "patch"
    writer = EpisodeWriter(patch)
    writer.add(0, {"applied_torque": torch.zeros(2, 1, 1)})
    writer.close([])
    metadata_path = patch / "episodes.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["base_cache"] = str(tmp_path / "original" / "base")
    metadata_path.write_text(json.dumps(metadata))
    store = ProcessedEpisodes(patch, cache_dir=tmp_path / "replacement")
    torch.testing.assert_close(
        store.frames(0, 0, 2, ["original"])["original"], torch.full((2, 1), 99.0)
    )
