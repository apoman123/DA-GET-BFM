"""Check paired FD angular metrics, eligibility, and grouped baseline ratios."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from scripts.diagnose_fd_model import (
    angular_errors,
    select_eligible_frames,
    summarize_rows,
    wait_for_checkpoint,
)


def test_angular_errors_preserve_six_component_denominator_and_physical_units() -> (
    None
):
    """Check angular loss divides by six while physical component MSE divides by three.

    Returns:
        None: Verifies independent numeric targets, missing-row masking, and scaling.
    """
    batch = dict(
        fd_base_target=torch.tensor(
            [
                [999.0, 999.0, 999.0, 1.0, 2.0, 2.0],
                [0.0, 0.0, 0.0, 1.0, 2.0, 2.0],
                [float("nan")] * 6,
            ]
        ),
        base_acceleration_scale=torch.tensor(
            [[10.0, 10.0, 10.0, 2.0, 2.0, 2.0]] * 3
        ),
        fd_base_mask=torch.tensor([True, True, False]),
    )
    prediction = torch.zeros(3, 6)
    prediction[1, 3:] = torch.tensor([1.0, 2.0, 2.0])
    prediction[2] = float("nan")
    result = angular_errors(prediction, batch, 2.0)
    torch.testing.assert_close(
        result["model_loss"], torch.tensor([3.0, 0.0, 0.0], dtype=torch.float64)
    )
    torch.testing.assert_close(
        result["zero_loss"], torch.tensor([3.0, 3.0, 0.0], dtype=torch.float64)
    )
    torch.testing.assert_close(
        result["model_physical_mse"],
        torch.tensor([12.0, 0.0, 0.0], dtype=torch.float64),
    )
    with pytest.raises(ValueError, match="Nonfinite"):
        angular_errors(torch.full((3, 6), float("nan")), batch, 1.0)
    invalid = {name: value[0] for name, value in batch.items()}
    with pytest.raises(ValueError, match="shape"):
        angular_errors(prediction[0], invalid, 1.0)


def test_summary_pairs_group_sums_and_distinguishes_executed_from_probes() -> (
    None
):
    """Use identical inclusion weights for model and zero, dividing sums rather than ratios.

    Returns:
        None: Checks unequal sampling probabilities, variant counts, and zero baselines.
    """
    rows = [
        dict(
            record="a/0",
            source="a",
            sample=0,
            variant_kind="executed",
            weight=2.0,
            model_loss=1.0,
            zero_loss=2.0,
            model_physical_mse=4.0,
            zero_physical_mse=8.0,
        ),
        dict(
            record="a/0",
            source="a",
            sample=0,
            variant_kind="probe",
            weight=2.0,
            model_loss=6.0,
            zero_loss=3.0,
            model_physical_mse=24.0,
            zero_physical_mse=12.0,
        ),
        dict(
            record="a/1",
            source="a",
            sample=1,
            variant_kind="probe",
            weight=1.0,
            model_loss=0.0,
            zero_loss=12.0,
            model_physical_mse=0.0,
            zero_physical_mse=48.0,
        ),
        dict(
            record="b/0",
            source="b",
            sample=2,
            variant_kind="executed",
            weight=1.0,
            model_loss=0.0,
            zero_loss=0.0,
            model_physical_mse=0.0,
            zero_physical_mse=0.0,
        ),
    ]
    result = summarize_rows(rows)
    probes = next(
        row
        for row in result
        if row["group"] == "source"
        and row["label"] == "a"
        and row["variant"] == "probe"
    )
    assert probes["model_loss"] == 4.0
    assert probes["zero_loss"] == 6.0
    assert probes["model_to_zero_ratio"] == pytest.approx(2 / 3)
    assert probes["sampled_frames"] == 2
    assert probes["estimated_variants"] == 3
    empty_baseline = next(
        row
        for row in result
        if row["group"] == "source"
        and row["label"] == "b"
        and row["variant"] == "executed"
    )
    assert empty_baseline["model_to_zero_ratio"] is None
    overall = next(
        row
        for row in result
        if row["group"] == "overall" and row["variant"] == "all"
    )
    assert overall["sampled_variants"] == 4
    assert overall["model_error_share"] == 1


def test_selection_excludes_unknown_torque_and_missing_base_labels() -> None:
    """Select only eligible base states before sampling, retaining full population counts.

    Returns:
        None: Checks measured-torque opt-in, known-base masks, and stratification.
    """
    frames = dict(
        torque_source=torch.tensor([[0, 0], [1, 0], [2, 0], [2, 2]]),
        base_acceleration_known=torch.tensor(
            [[True, True], [True, True], [False, False], [True, True]]
        ),
    )
    store = MagicMock()
    store.__len__.return_value = 1
    store.steps.return_value = 4
    store.frames.return_value = frames
    store.embodiment.return_value = 7
    store._shards = None
    store._base = None
    data = SimpleNamespace(
        group_variants=True, episodes=store, index=SimpleNamespace(starts=[100])
    )
    assert select_eligible_frames(data, 0.0) == {7: ([103], 1)}
    assert select_eligible_frames(data, 0.5) == {7: ([101, 103], 2)}
    sampled = select_eligible_frames(data, 0.5, limit=1, seed=0)
    assert sampled[7][1] == 2
    assert len(sampled[7][0]) == 1
    assert select_eligible_frames(data, 0.5, limit=1, seed=0) == sampled


def test_missing_checkpoint_fails_instead_of_substituting_benchmark_weights(
    tmp_path: Path,
) -> None:
    """Reject absent real-run weights without falling back to diagnostic checkpoints.

    Args:
        tmp_path (Path): Existing isolated pytest directory; remains unmodified.

    Returns:
        None: Confirms the checkpoint boundary is explicit and actionable.
    """
    with pytest.raises(TimeoutError, match="No completed training checkpoint"):
        wait_for_checkpoint(tmp_path / "checkpoint-10000", 0)
