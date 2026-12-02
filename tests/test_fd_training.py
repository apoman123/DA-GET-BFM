"""Check causal FD correction, paired losses, raw metrics, and serialization."""

from pathlib import Path

import pytest
import torch

from model.configuration_da_get import DaGetConfig
from model.fd_training import (
    FdAngularCalibration,
    command_summary,
    paired_angular_objective,
)
from model.pretraining import (
    DaGetForPhysicsPretraining,
    DaGetPhysicsPretrainingConfig,
)
from model.training import (
    CollatorSettings,
    PhysicsDataCollator,
    PhysicsTrajectoryDataset,
)
from model.training.episodes import (
    EmbodimentRecord,
    Trajectory,
    process_episode,
)

pytest_plugins = ("tests.test_effect_repair",)


def test_command_summary_uses_only_active_effort_inputs() -> None:
    """Exclude padded/passive joints and distinguish command changes causally.

    Returns:
        None: Checks independent numeric descriptors and empty-mask zeros.
    """
    summary = command_summary(
        torch.tensor([[1.0, 0.0, 999.0], [5.0, 5.0, 5.0]]),
        torch.zeros(2, 3),
        torch.tensor([[True, True, False], [False, False, False]]),
    )
    assert summary[0, 0] == pytest.approx(2**-0.5)
    assert summary[0, 1] == 1
    assert summary[0, 2] == 0
    assert summary[0, 5] == 0.5
    torch.testing.assert_close(summary[1], torch.zeros(6))


def test_calibration_initial_identity_and_angular_only_changes() -> None:
    """Preserve original predictions initially and always preserve linear components.

    Returns:
        None: Confirms exact identity, trainable corrections, and unchanged linear values.
    """
    module = FdAngularCalibration(8, 16)
    pooled, base = torch.randn(4, 8), torch.randn(4, 6)
    applied, reference = torch.randn(4, 3), torch.randn(4, 3)
    mask = torch.ones(4, 3, dtype=torch.bool)
    torch.testing.assert_close(
        module(pooled, base, applied, reference, mask), base, rtol=0, atol=0
    )
    module.network[-1].bias.data[3:] = 1
    output = module(pooled, base, applied, reference, mask)
    torch.testing.assert_close(output[:, :3], base[:, :3], rtol=0, atol=0)
    torch.testing.assert_close(output[:, 3:], base[:, 3:] + 1)


def test_paired_delta_does_not_push_shared_drift_and_guard_is_source_local() -> (
    None
):
    """Cancel shared drift in paired differences and prevent averaging away source harm.

    Returns:
        None: Checks drift gradient cancellation, separate source guards, and empty zeros.
    """
    drift = torch.tensor(2.0, requires_grad=True)
    angular = drift + torch.tensor([0.0, 1.0, 0.0, 1.0])[:, None].expand(-1, 3)
    prediction = torch.cat((torch.zeros(4, 3), angular), -1)
    target = torch.zeros(4, 6)
    teacher = prediction.detach().clone()
    teacher[1, 3:] = 0
    teacher[3, 3:] = 100
    batch = dict(
        fd_base_target=target,
        fd_base_mask=torch.ones(4, dtype=torch.bool),
        fd_reference_rows=torch.tensor([0, 0, 2, 2]),
        fd_is_probe=torch.tensor([False, True, False, True]),
        fd_source_index=torch.tensor([0, 0, 1, 1]),
        fd_source_weight=torch.ones(4),
        fd_anchor_scale=torch.ones(4),
        fd_probe_scale=torch.ones(4),
    )
    _, parts = paired_angular_objective(prediction, teacher, batch, 2)
    gradient = torch.autograd.grad(parts["delta"], drift, retain_graph=True)[0]
    assert gradient == 0
    assert parts["guard"].item() == pytest.approx(135.0)
    batch["fd_base_mask"].zero_()
    loss, empty = paired_angular_objective(prediction, teacher, batch, 2)
    assert loss.item() == 0
    assert all(value.item() == 0 for value in empty.values())


def test_grouped_collator_and_calibrated_model_keep_raw_metrics(
    ground_case: tuple[EmbodimentRecord, Trajectory],
    tmp_path: Path,
) -> None:
    """Round-trip paired models while keeping supervision out of predictions.

    Args:
        ground_case (tuple): Small simulated robot and exact trajectory fixture.
        tmp_path (Path): Isolated workspace test directory for model serialization.

    Returns:
        None: Verifies pairing, raw six-component MSE, causal predictions, save/load,
        and rejection of unsupported configuration/ungrouped samples.
    """
    record, trajectory = ground_case
    episode = process_episode(record, trajectory)
    data = PhysicsTrajectoryDataset(
        [record], [(0, episode)], 2, group_variants=True
    )
    statistics = {
        record.name: dict(anchor_scale=1.0, probe_scale=2.0, source_weight=1.0)
    }
    settings = CollatorSettings(target_normalization="physics", fd_context=True)
    collator = PhysicsDataCollator([record], 2, settings, statistics)
    batch = collator([data[0], data[1]])
    assert batch["fd_reference_rows"].tolist() == [0, 0, 2, 2]
    assert batch["fd_is_probe"].tolist() == [False, True, False, True]
    layout = dict(
        history_size=2,
        variable_global=list(range(11)),
        variable_local=["q", "qd", "prev_action_torque", "pos", "vel"],
    )
    encoder = DaGetConfig(
        input_size=collator.token_builder.token_size,
        hidden_size=16,
        num_attention_heads=2,
        num_hidden_layers=1,
        intermediate_size=32,
        use_physics_cross_attention=True,
    )
    config = DaGetPhysicsPretrainingConfig.from_encoder_config(
        encoder,
        token_layout=layout,
        head_type="linear_residual",
        fd_context_mode="observed",
        fd_angular_calibration=True,
        fd_calibration_hidden_size=16,
        fd_base_loss="paired",
        fd_statistics=statistics,
    )
    model = DaGetForPhysicsPretraining(config).eval()
    output = model(**batch)
    valid = batch["fd_base_mask"]
    error = output.predictions["fd_base_acceleration"] - batch["fd_base_target"]
    expected = error[valid, 3:].square().sum(-1).mean() / 6
    torch.testing.assert_close(
        output.loss_components["fd_base_angular"], expected
    )
    torch.testing.assert_close(
        output.loss_components["fd_raw"],
        sum(
            output.loss_components[k]
            for k in ["fd_joint", "fd_base_linear", "fd_base_angular"]
        ),
    )
    changed = dict(batch, fd_base_target=batch["fd_base_target"] + 999)
    torch.testing.assert_close(
        model(**changed).predictions["fd_base_acceleration"],
        output.predictions["fd_base_acceleration"],
    )
    output.loss.backward()
    assert model.fd_angular_calibrator.network[-1].weight.grad is not None
    model.save_pretrained(tmp_path / "model")
    loaded = DaGetForPhysicsPretraining.from_pretrained(
        tmp_path / "model"
    ).eval()
    torch.testing.assert_close(
        loaded(**batch).predictions["fd_base_acceleration"],
        output.predictions["fd_base_acceleration"],
    )
    with pytest.raises(ValueError, match="Paired FD"):
        DaGetPhysicsPretrainingConfig.from_encoder_config(
            encoder, fd_base_loss="paired"
        )
    with pytest.raises(ValueError, match="group_variants"):
        collator([dict(data[0], grouped=False)])
