"""Verify FD diagnostic reductions, frame transport, and hidden-context checks."""

from types import SimpleNamespace

import torch

from model.training import (
    CollatorSettings,
    PhysicsDataCollator,
    PhysicsTrajectoryDataset,
)
from model.training.episodes import EmbodimentRecord, Trajectory, process_episode
from scripts.diagnose_fd import reduce_fd_batches, temporal_comparison, zero_fd_terms
from scripts.fd_counterfactual import FD_INPUTS, snapshot

pytest_plugins = ("tests.test_effect_repair",)


def test_fd_terms_use_actuated_joints_and_original_base_denominator() -> None:
    """Check passive joints are excluded and base subterms each divide by six.

    Returns:
        None: Asserts analytical zero-predictor errors and label-eligibility masks.
    """
    record = SimpleNamespace(
        actuator={"peak_torque": torch.tensor([10.0, 0.0], dtype=torch.float64)},
        actuated=torch.tensor([True, False]),
        graph=SimpleNamespace(characteristic_length=9.80665),
    )
    frames = dict(
        mass_matrix=torch.diag(torch.tensor([2.0, 1.0]))[None],
        acceleration=torch.tensor([[[5.0, 999.0], [5.0, 999.0], [5.0, 999.0]]]),
        base_acceleration=torch.tensor([[[9.80665, 0.0, 0.0, 1.0, 2.0, 2.0]] * 3]),
        torque_source=torch.tensor([[2, 1, 0]]),
        base_acceleration_known=torch.ones(1, 3, dtype=torch.bool),
    )
    parts, masks = zero_fd_terms(record, frames, 0.0)
    torch.testing.assert_close(parts[..., 0], torch.ones(1, 3, dtype=torch.float64))
    torch.testing.assert_close(
        parts[..., 1], torch.full((1, 3), 1 / 6, dtype=torch.float64)
    )
    torch.testing.assert_close(
        parts[..., 2], torch.full((1, 3), 1.5, dtype=torch.float64)
    )
    torch.testing.assert_close(
        masks, torch.tensor([[[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]]], dtype=torch.float64)
    )


def test_fd_evaluation_reduction_counts_unlabeled_batches() -> None:
    """Distinguish component batch means from global eligible-row averages.

    Returns:
        None: Asserts unlabeled evaluation batches contribute zero components.
    """
    values = torch.zeros(4, 5, dtype=torch.float64)
    values[0] = torch.tensor([3.0, 3.0, 6.0, 9.0, 3.0])
    torch.testing.assert_close(
        reduce_fd_batches(values, 2), torch.tensor([0.5, 1.0, 1.5], dtype=torch.float64)
    )


def test_temporal_comparison_transports_angular_velocity() -> None:
    """Keep a constant world angular velocity unchanged across rotating frames.

    Returns:
        None: Checks orientation transport precedes temporal differencing.
    """
    rotation = torch.stack(
        (
            torch.eye(3),
            torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        )
    ).double()
    trajectory = SimpleNamespace(
        base_orientation=rotation,
        base_angular_velocity=torch.tensor([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
        base_angular_acceleration=torch.zeros(2, 3),
        dt=1.0,
        probe_next_base_orientation=None,
    )
    rows = temporal_comparison(
        SimpleNamespace(graph=SimpleNamespace(characteristic_length=1.0)), trajectory
    )
    assert rows[0]["period_squares"] == 0.0


def test_hidden_height_changes_labels_without_changing_fd_inputs(
    ground_case: tuple[EmbodimentRecord, Trajectory],
) -> None:
    """Demonstrate the controlled missing-contact-context ambiguity end to end.

    Args:
        ground_case (tuple): Small robot and simulator trajectory fixture.

    Returns:
        None: Confirms equal model inputs, different FD targets, and correct axes.
    """
    record, trajectory = ground_case
    frame = int(trajectory.contacts.sum(-1).argmax())
    collator = PhysicsDataCollator(
        [record], 25, CollatorSettings(target_normalization="physics")
    )
    batches = []
    for height in (0.0, 0.1):
        changed, details = snapshot(record, trajectory, frame, {}, height, True)
        assert details["angular_coordinate_error_vs_mj_objectAcceleration"] < 1e-8
        episode = process_episode(record, changed, proposal_variants=0)
        data = PhysicsTrajectoryDataset(
            [record], [(0, episode)], 25, group_variants=True
        )
        torch.manual_seed(42)
        batches.append(collator([data[0]]))
    for key in FD_INPUTS:
        torch.testing.assert_close(batches[0][key], batches[1][key], rtol=0, atol=0)
    assert (
        batches[0]["fd_base_target"] - batches[1]["fd_base_target"]
    ).abs().max() > 1e-4
