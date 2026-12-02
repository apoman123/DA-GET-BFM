"""Verify diagnostic reductions and causal motion baselines."""

import csv
from pathlib import Path
from types import SimpleNamespace

import torch

from model.embodiment import EmbodimentGraph
from scripts.diagnose_effect import (
    TARGETS,
    TERMS,
    component_errors,
    motion_baselines,
    summarize_frames,
)
from tests.test_embodiment import quadruped


def test_effect_components_respect_masks_and_coefficients() -> None:
    """Check component means exclude padded joints and preserve lambda weights.

    Returns:
        None: Asserts analytical vector squared errors and empty-row zeros.
    """
    identity = torch.eye(3).expand(2, 2, 3, 3).clone()
    batch = {name: torch.zeros(2, 2, 3) for name in TARGETS}
    batch["effect_rotation"] = identity
    batch["effect_mask"] = torch.tensor([[True, False], [False, False]])
    predictions = {
        name: value.clone() for name, value in batch.items() if name in TARGETS
    }
    predictions["effect_delta_position"][0, 0] = torch.tensor([1.0, 2.0, 2.0])
    predictions["effect_delta_position"][0, 1] = 1000
    predictions["effect_linear_velocity"][0, 0] = 2
    actual = component_errors(predictions, batch, [2.0, 1.0, 3.0, 1.0])
    torch.testing.assert_close(
        actual[:, [0, 2, 3]], torch.tensor([[18.0, 36.0, 0.0], [0.0, 0.0, 0.0]])
    )


def test_motion_baselines_hold_current_orientation_and_ignore_future() -> None:
    """Check a motionless robot persists its actual FK pose, not identity.

    Returns:
        None: Verifies stationary baselines and that target values are not inputs.
    """
    graph = EmbodimentGraph.from_urdf(quadruped())
    joints = graph.num_joints
    positions = torch.full((joints,), 0.2)
    sample = {
        "positions": positions,
        "velocities": torch.zeros(joints),
        "variable_global": torch.zeros(2, 11),
    }
    batch = {
        "variant_rows": torch.tensor([0, 0]),
        "effect_scales": torch.ones(2, 3),
        "frame_dt": torch.tensor([0.02]),
    }
    record = SimpleNamespace(graph=graph)
    before = motion_baselines(record, [sample], batch)
    batch["effect_delta_position"] = torch.randn(2, joints, 3) * 999
    after = motion_baselines(record, [sample], batch)
    expected = graph.forward_kinematics(positions.double()[None])[..., :3, :3].float()
    for method, predictions in before.items():
        for name in TARGETS:
            torch.testing.assert_close(predictions[name], after[method][name])
        torch.testing.assert_close(
            predictions["effect_rotation"], expected.expand(2, -1, -1, -1)
        )
        for name in (TARGETS[0], TARGETS[2], TARGETS[3]):
            torch.testing.assert_close(predictions[name], torch.zeros(2, joints, 3))


def test_summary_does_not_overweight_multi_variant_sources(tmp_path: Path) -> None:
    """Check sources with three variants have the same frame mass as single rows.

    Args:
        tmp_path (Path): Temporary directory for diagnostic CSV input.

    Returns:
        None: Asserts frame-weighted overall loss and distinct variant weighting.
    """
    path = tmp_path / "frames.csv"
    rows = []
    for record, variants, value in (("synthetic", 3, 100.0), ("recorded", 1, 0.0)):
        for variant in range(variants):
            rows.append(
                dict(
                    record=record,
                    sample="0",
                    source=record,
                    family="test",
                    variant=variant,
                    weight=1.0,
                    method="model",
                    **dict(zip(TERMS, (value, 0.0, 0.0, 0.0))),
                )
            )
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = summarize_frames(path)
    overall = next(row for row in metrics if row["group"] == "overall")
    assert abs(overall["total"] - 50.0) < 1e-10
    assert abs(overall["estimated_weight"] - 2.0) < 1e-10
