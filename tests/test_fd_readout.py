"""Check frozen-feature provenance structure and independent repair metrics."""

from pathlib import Path

import pytest
import torch

from model.fd_training import FdAngularCalibration, grouped_angular_statistics
from model.training.fd_logging import summarize_fd_statistics
from scripts.repair_fd_readout import (
    evaluate,
    load_features,
    training_statistics,
)


def test_training_statistics_exclude_internal_development_labels() -> None:
    """Estimate correction scales without reading reserved episode labels.

    Returns:
        None: Checks training-only scales and inverse population weights.
    """
    target = torch.ones(4, 3, 6)
    target[1::2] = 999
    data = dict(
        names=["a", "b"],
        source=torch.tensor([0, 0, 1, 1]),
        target=target,
        base=torch.zeros_like(target),
    )
    result = training_statistics(
        data, torch.tensor([True, False, True, False]), {"a": 1, "b": 3}
    )
    assert result["a"] == dict(
        anchor_scale=1.0, probe_scale=1.0, source_weight=2.0
    )
    assert result["b"]["source_weight"] == pytest.approx(2 / 3)
    assert result["b"]["anchor_scale"] == 1


def test_evaluation_preserves_original_mse_and_physical_units() -> None:
    """Compute angular MSE independently of the new optimization objective.

    Returns:
        None: Confirms division by six and physical RMSE after a known offset.
    """
    model = FdAngularCalibration(8, 16)
    with torch.no_grad():
        model.network[-1].bias[3:] = 1
    data = dict(
        x=torch.zeros(2, 3, 17),
        base=torch.zeros(2, 3, 6),
        target=torch.full((2, 3, 6), 2.0),
        scale=torch.full((2, 3, 6), 3.0),
        names=["robot"],
        source=torch.zeros(2, dtype=torch.long),
    )
    rows, errors = evaluate(model, data, torch.ones(2, dtype=torch.bool))
    assert errors.tolist() == [0.5] * 6
    assert all(row["before_loss"] == 2 for row in rows)
    assert all(row["zero_loss"] == 2 for row in rows)
    assert all(row["after_loss"] == 0.5 for row in rows)
    assert all(row["rmse_rad_s2"] == 3 for row in rows)


def test_feature_loader_rejects_mismatched_variant_states(
    tmp_path: Path,
) -> None:
    """Reject cached probe rows that do not share their executed anchor state.

    Args:
        tmp_path (Path): Isolated workspace directory for synthetic feature files.

    Returns:
        None: Checks an explicit error before malformed pairs reach fitting.
    """
    payload = dict(
        pooled=torch.zeros(3, 8),
        probe=torch.tensor([0, 1, 2]),
        episode=torch.zeros(3, dtype=torch.long),
        frame=torch.tensor([1, 1, 2]),
        record=torch.zeros(3, dtype=torch.long),
    )
    torch.save(payload, tmp_path / "train.pt")
    torch.save(torch.zeros(3, 6), tmp_path / "train_descriptors.pt")
    with pytest.raises(ValueError, match="Grouped feature identities differ"):
        load_features(tmp_path, "train", "cpu")


def test_group_logs_use_eligible_counts_and_preserve_zero_comparison() -> None:
    """Aggregate source/kind errors without dilution from unknown labels.

    Returns:
        None: Checks executed/probe raw metrics, Zero ratios, and empty groups.
    """
    prediction = torch.zeros(3, 6)
    target = torch.ones(3, 6)
    target[2] = 100
    batch = dict(
        fd_base_target=target,
        fd_base_mask=torch.tensor([True, True, False]),
        fd_source_index=torch.tensor([0, 0, -1]),
        fd_is_probe=torch.tensor([False, True, False]),
    )
    statistics = grouped_angular_statistics(
        prediction, batch, ["robot", "empty"], 1.0
    )
    means = {key: float(value) / 2 for key, value in statistics.items()}
    means.update(
        {
            "fd_stat_rows": 1.5,
            "fd_stat_joint_weight": 0.0,
            "fd_stat_base_rows": 1.0,
            "fd_stat_joint_rows": 0.0,
            "fd_stat_joint_error": 0.0,
            "fd_stat_base_linear_error": 0.0,
            "fd_stat_base_angular_error": 0.5,
        }
    )
    metrics = summarize_fd_statistics(means, 2, "eval_")
    assert metrics["eval_fd_base_angular_robot_executed_valid_loss"] == 0.5
    assert metrics["eval_fd_base_angular_robot_probe_zero_loss"] == 0.5
    assert metrics["eval_fd_base_angular_robot_probe_to_zero"] == 1
    assert metrics["eval_fd_base_angular_robot_executed_label_count"] == 1
    assert metrics["eval_fd_base_angular_empty_probe_label_count"] == 0
    assert "eval_fd_base_angular_empty_probe_valid_loss" not in metrics
