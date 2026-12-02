"""Validate causal FD conditioning, availability masks, and loss statistics."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from model import DaGetConfig
from model.fd_context import FD_CONTACT_SIZE, normalize_fd_context, observed_fd_context
from model.pretraining import DaGetForPhysicsPretraining, DaGetPhysicsPretrainingConfig
from model.training import (
    CollatorSettings,
    PhysicsDataCollator,
    PhysicsTrajectoryDataset,
)
from model.training.episodes import EmbodimentRecord, Trajectory, process_episode
from model.training.fd_logging import summarize_fd_statistics
from scripts.fd_counterfactual import snapshot

pytest_plugins = ("tests.test_effect_repair",)


def test_context_is_causal_and_height_sensitive(
    ground_case: tuple[EmbodimentRecord, Trajectory],
) -> None:
    """Check geometry changes are visible without reading acceleration targets.

    Args:
        ground_case (tuple): Simulator robot and its observed trajectory.

    Returns:
        None: Verifies target independence, measured friction, and signed gaps.
    """
    record, trajectory = ground_case
    context = observed_fd_context(record, trajectory)
    changed = replace(
        trajectory,
        accelerations=trajectory.accelerations + 999,
        base_angular_acceleration=trajectory.base_angular_acceleration + 999,
        probe_next_positions=trajectory.probe_next_positions + 999,
    )
    again = observed_fd_context(record, changed)
    for key in context:
        torch.testing.assert_close(context[key], again[key], rtol=0, atol=0)
    lifted = replace(
        trajectory,
        base_position=trajectory.base_position + torch.tensor([0.0, 0.0, 0.1]),
    )
    after = observed_fd_context(record, lifted)
    valid = context["fd_contact_context"][..., 1] > 0
    difference = (
        after["fd_contact_context"][..., 0] - context["fd_contact_context"][..., 0]
    )
    torch.testing.assert_close(
        difference[valid], torch.full_like(difference[valid], 0.1)
    )
    assert context["fd_contact_context"][..., 5].any()


def test_unknown_context_is_not_observed_zero(
    ground_case: tuple[EmbodimentRecord, Trajectory],
) -> None:
    """Distinguish unavailable measurements and physically observed zero wrench.

    Args:
        ground_case (tuple): Simulator robot and its observed trajectory.

    Returns:
        None: Checks availability bits and suppression of unknown placeholders.
    """
    record, trajectory = ground_case
    unknown = replace(
        trajectory,
        base_external_wrench=None,
        contacts=None,
        fd_ground_geometry=None,
        fd_ground_friction=None,
    )
    values = observed_fd_context(record, unknown)
    assert not values["fd_external_wrench_known"].any()
    assert not values["fd_contact_context"].any()
    mass, length = torch.ones(1), torch.ones(1)
    contact = torch.zeros(1, record.graph.num_joints, FD_CONTACT_SIZE)
    unknown_input = normalize_fd_context(
        torch.ones(1, 6) * 123, torch.zeros(1), contact, mass, length
    )
    zero_input = normalize_fd_context(
        torch.zeros(1, 6), torch.ones(1), contact, mass, length
    )
    assert not unknown_input.any()
    assert (zero_input[..., 6] == 1).all()


def test_context_changes_only_fd_predictions_and_round_trips(
    ground_case: tuple[EmbodimentRecord, Trajectory],
    tmp_path: Path,
) -> None:
    """Verify hidden-height contexts reach FD without leaking into contact heads.

    Args:
        ground_case (tuple): Simulator robot and its observed trajectory.
        tmp_path (Path): Workspace-local checkpoint directory.

    Returns:
        None: Checks separated inputs, gradients, split losses, and serialization.
    """
    record, trajectory = ground_case
    frame = int(trajectory.contacts.sum(-1).argmax())
    batches = []
    collator = PhysicsDataCollator(
        [record], 25, CollatorSettings(target_normalization="physics", fd_context=True)
    )
    for shift in (0.0, 0.1):
        changed, _ = snapshot(record, trajectory, frame, {}, shift, True)
        episode = process_episode(
            record, changed, proposal_variants=0, include_fd_context=True
        )
        dataset = PhysicsTrajectoryDataset(
            [record], [(0, episode)], 25, group_variants=True
        )
        torch.manual_seed(42)
        batches.append(collator([dataset[0]]))
    assert (batches[0]["fd_context"] - batches[1]["fd_context"]).abs().max() > 0
    encoder = DaGetConfig(
        input_size=collator.token_builder.token_size,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_hidden_layers=1,
    )
    model = DaGetForPhysicsPretraining(
        DaGetPhysicsPretrainingConfig.from_encoder_config(
            encoder,
            head_type="linear_residual",
            fd_context_mode="observed",
            use_contact_head=True,
        )
    ).eval()
    outputs = [model(**batch) for batch in batches]
    torch.testing.assert_close(
        outputs[0].joint_embeddings, outputs[1].joint_embeddings, rtol=0, atol=0
    )
    torch.testing.assert_close(
        outputs[0].predictions["contact_logits"],
        outputs[1].predictions["contact_logits"],
        rtol=0,
        atol=0,
    )
    assert (
        outputs[0].predictions["fd_base_acceleration"]
        - outputs[1].predictions["fd_base_acceleration"]
    ).abs().max() > 1e-7
    parts = outputs[0].loss_components
    torch.testing.assert_close(
        parts["fd"],
        parts["fd_joint"] + parts["fd_base_linear"] + parts["fd_base_angular"],
    )
    outputs[0].loss.backward()
    assert model.fd_context_embedding[0].weight.grad.abs().sum() > 0
    assert torch.isfinite(model.fd_context_embedding[0].weight.grad).all()
    model.save_pretrained(tmp_path)
    restored = DaGetForPhysicsPretraining.from_pretrained(tmp_path).eval()
    assert restored.config.fd_context_mode == "observed"
    torch.testing.assert_close(restored(**batches[0]).loss, outputs[0].loss)
    without_context = {
        key: value for key, value in batches[0].items() if key != "fd_context"
    }
    with pytest.raises(ValueError, match="fd_context"):
        restored(**without_context)


def test_fd_valid_statistics_use_label_counts() -> None:
    """Avoid diluting valid-label losses with unlabeled batch zeros.

    Returns:
        None: Checks valid losses, total counts, coverage, and evaluation prefixes.
    """
    means = dict(
        fd_stat_rows=2.0,
        fd_stat_joint_rows=0.5,
        fd_stat_joint_weight=0.5,
        fd_stat_joint_error=2.0,
        fd_stat_base_rows=0.5,
        fd_stat_base_linear_error=3.0,
        fd_stat_base_angular_error=5.0,
    )
    metrics = summarize_fd_statistics(means, 2, "eval_")
    assert metrics["eval_fd_joint_valid_loss"] == 4.0
    assert metrics["eval_fd_base_linear_valid_loss"] == 6.0
    assert metrics["eval_fd_base_angular_valid_loss"] == 10.0
    assert metrics["eval_fd_valid_loss"] == 20.0
    assert metrics["eval_fd_joint_label_count"] == 1.0
    assert metrics["eval_fd_joint_valid_fraction"] == 0.25
    assert summarize_fd_statistics({}, 2, "") == {}
