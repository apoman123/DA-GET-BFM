"""Audit FD label scales and supervision coverage without running training.

Uses the original masks, physics normalization, and evaluation batch membership
to compute a zero-prediction baseline, decomposed into joint, base linear, and
base angular acceleration. Optional replay inputs compare instantaneous and
control-period angular acceleration; they do not change the FD objective.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from model.dynamics import STANDARD_GRAVITY  # noqa: E402
from model.training import build_physics_datasets  # noqa: E402


def zero_fd_terms(
    record: Any,
    frames: dict[str, torch.Tensor],
    measured_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-variant zero-predictor errors with the training normalization.

    Args:
        record (EmbodimentRecord): Robot graph and actuator specifications.
        frames (dict[str, Tensor]): Unnormalized cached acceleration, mass matrix,
            torque source, and base-acceleration-known frame tensors.
        measured_weight (float): Nonnegative weight of measured torque labels.

    Returns:
        tuple[Tensor, Tensor]: Float64 [T, V, 3] squared errors for joint,
            base linear, and base angular acceleration, and [T, V, 2] joint
            confidence weights/base-valid flags. Base parts each divide by six,
            matching their contributions to the six-dimensional training MSE.
    """
    diagonal = frames["mass_matrix"].double().diagonal(dim1=-2, dim2=-1).clamp_min(1e-9)
    actuator = record.actuator
    active = record.actuated
    peak = actuator["peak_torque"]
    reference = float(peak[active].median()) if active.any() else 1.0
    joint_scale = torch.where(active, peak, reference) / diagonal
    acceleration = frames["acceleration"].double() / joint_scale[:, None]
    joints = (acceleration.square() * active).sum(-1) / active.sum().clamp_min(1)
    scale = torch.tensor(
        [STANDARD_GRAVITY] * 3
        + [STANDARD_GRAVITY / record.graph.characteristic_length] * 3
    )
    base = frames["base_acceleration"].double() / scale
    parts = torch.stack(
        (
            joints,
            base[..., :3].square().sum(-1) / 6,
            base[..., 3:].square().sum(-1) / 6,
        ),
        -1,
    )
    source = frames["torque_source"]
    weights = torch.where(
        source == 2, 1.0, torch.where(source == 1, measured_weight, 0.0)
    ).double()
    joint_weights = weights * bool(active.any())
    base_valid = (frames["base_acceleration_known"].bool() & (weights > 0)).double()
    return parts, torch.stack((joint_weights, base_valid), -1)


def reduce_fd_batches(sums: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Reproduce Trainer's component average over unchanged evaluation batches.

    Args:
        sums (Tensor): [frames, 5] frame sums of joint weighted error/confidence,
            base linear error, base angular error, and base-valid variant count.
        batch_size (int): Positive original per-device evaluation batch size.

    Returns:
        Tensor: Three mean component values. Batches without eligible labels
            contribute zero, as in the training implementation.

    Raises:
        ValueError: The batch size is not positive or no frames are available.
    """
    if batch_size < 1 or len(sums) < 1:
        raise ValueError("FD batch reduction requires frames and a positive batch size")
    batches = []
    for start in range(0, len(sums), batch_size):
        total = sums[start : start + batch_size].sum(0)
        batches.append(
            torch.stack(
                (
                    total[0] / total[1].clamp_min(1e-12),
                    total[2] / total[4].clamp_min(1),
                    total[3] / total[4].clamp_min(1),
                )
            )
        )
    return torch.stack(batches).mean(0)


def temporal_comparison(record: Any, trajectory: Any) -> list[dict[str, Any]]:
    """Compare angular acceleration snapshots to transported velocity changes.

    Args:
        record (EmbodimentRecord): Robot providing the Froude angular scale.
        trajectory (Trajectory): Replayed full-period ground probe trajectories.

    Returns:
        list[dict[str, Any]]: Executed/probe angular RMS in rad/s², normalized
            zero loss, and instantaneous-versus-period discrepancy. Period means
            are diagnostic quantities, not replacement instantaneous FD labels.
    """
    rotation = trajectory.base_orientation.double()
    omega = trajectory.base_angular_velocity.double()
    dt = trajectory.dt
    relative = rotation[:-1].transpose(-1, -2) @ rotation[1:]
    average = ((relative @ omega[1:, :, None]).squeeze(-1) - omega[:-1]) / dt
    cases = [("executed", trajectory.base_angular_acceleration[:-1].double(), average)]
    if trajectory.probe_next_base_orientation is not None:
        relative = (
            rotation[:, None].transpose(-1, -2)
            @ trajectory.probe_next_base_orientation.double()
        )
        next_omega = (
            relative @ trajectory.probe_next_base_angular_velocity.double()[..., None]
        ).squeeze(-1)
        average = (next_omega - omega[:, None]) / dt
        valid = trajectory.probe_next_valid.bool()
        cases.append(
            (
                "probe",
                trajectory.probe_base_accelerations[..., 3:].double()[valid],
                average[valid],
            )
        )
    scale = STANDARD_GRAVITY / record.graph.characteristic_length
    result = []
    for kind, instant, period in cases:
        result.append(
            dict(
                variant=kind,
                rows=instant.numel() // 3,
                instant_squares=float(instant.square().sum()),
                period_squares=float(period.square().sum()),
                difference_squares=float((instant - period).square().sum()),
                instant_normalized_squares=float((instant / scale).square().sum()),
                period_normalized_squares=float((period / scale).square().sum()),
            )
        )
    return result


def main() -> None:
    """Write complete validation zero-baseline and optional temporal audit tables.

    Returns:
        None: Reads cache/replay files and writes JSON/CSV diagnostic artifacts.

    Raises:
        ValueError: Normalization or metric differs from the supported audit.
        OSError: Inputs or report outputs cannot be accessed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train = json.loads(args.config.read_text())
    data_config = json.loads(Path(train["data_config"]).read_text())
    if (
        data_config.get("target_normalization") != "physics"
        or train.get("acceleration_metric", "euclidean") != "euclidean"
    ):
        raise ValueError(
            "This audit implements physics normalization with the Euclidean metric"
        )
    data = build_physics_datasets(
        train["data_config"],
        train["cache_dir"],
        workers=1,
        online_preprocessing=False,
        subset_config=train.get("subset_config"),
    )
    dataset = data.eval
    if dataset is None:
        raise ValueError("The configuration has no evaluation split")
    if not dataset.group_variants:
        raise ValueError("FD audit currently requires group_variants=true")
    store = dataset.episodes
    all_sums = torch.zeros(len(dataset), 5, dtype=torch.float64)
    accumulators = defaultdict(lambda: torch.zeros(5, dtype=torch.float64))
    temporal = []
    eligible_frames = 0
    peaks = []
    measured_weight = data.settings.measured_torque_weight
    keys = [
        "mass_matrix",
        "acceleration",
        "base_acceleration",
        "torque_source",
        "base_acceleration_known",
    ]
    for episode in range(len(store)):
        record_id = store.embodiment(episode)
        record = data.records[record_id]
        source = record.name.split("/")[0]
        length = store.steps(episode)
        sources = store.frames(episode, 0, length, ["torque_source"])["torque_source"]
        if not ((sources == 2) | ((sources == 1) & (measured_weight > 0))).any():
            continue
        frames = store.frames(episode, 0, length, keys)
        parts, masks = zero_fd_terms(record, frames, measured_weight)
        jw, bv = masks.unbind(-1)
        weighted = torch.stack(
            (parts[..., 0] * jw, jw, parts[..., 1] * bv, parts[..., 2] * bv, bv), -1
        )
        start = int(dataset.index.starts[episode])
        all_sums[start : start + length] = weighted.sum(1)
        eligible_frames += int((jw > 0).any(-1).sum())
        for variant in range(parts.shape[1]):
            kind = "executed" if variant == 0 else "probe"
            values = weighted[:, variant].sum(0)
            for group, label in (("record", record.name), ("source", source)):
                accumulators[(group, label, kind)] += values
            alpha = frames["base_acceleration"][:, variant, 3:].double().norm(dim=-1)
            eligible = bv[:, variant] > 0
            if eligible.any():
                index = int(torch.where(eligible, alpha, -1.0).argmax())
                peaks.append(
                    dict(
                        record=record.name,
                        source=source,
                        episode=episode,
                        frame=index,
                        variant=variant,
                        angular_acceleration_rad_s2=float(alpha[index]),
                    )
                )
        identity = store._meta(episode).get("original_episode_id")
        if args.rollouts is not None and identity is not None:
            path = args.rollouts / f"trajectory-{identity:08d}.pt"
            if path.is_file():
                trajectory = torch.load(path, weights_only=False, map_location="cpu")
                for row in temporal_comparison(record, trajectory):
                    temporal.append(
                        dict(source=source, record=record.name, episode=episode, **row)
                    )
        print(f"FD audit {episode + 1}/{len(store)}: {record.name}", flush=True)
        store._shards._tables = {}
        store._shards._columns = {}
        if store._base is not None:
            store._base._shards._tables = {}
            store._base._shards._columns = {}
    rows = []
    for (group, label, variant), sums in accumulators.items():
        values = [
            float(sums[0] / sums[1].clamp_min(1e-12)),
            float(sums[2] / sums[4].clamp_min(1)),
            float(sums[3] / sums[4].clamp_min(1)),
        ]
        rows.append(
            dict(
                group=group,
                label=label,
                variant=variant,
                joint=values[0],
                base_linear=values[1],
                base_angular=values[2],
                total=sum(values),
                joint_label_weight=float(sums[1]),
                base_labels=int(sums[4]),
            )
        )
    means = reduce_fd_batches(all_sums, train.get("per_device_eval_batch_size", 8))
    report = dict(
        protocol="Zero prediction, not trained-model error; complete original validation batches",
        config=str(args.config),
        evaluation_frames=len(dataset),
        fd_eligible_frames=eligible_frames,
        base_coefficient=1.0,
        measured_torque_weight=measured_weight,
        global_zero_baseline=dict(
            joint=float(means[0]),
            base_linear=float(means[1]),
            base_angular=float(means[2]),
            total=float(means.sum()),
        ),
        metrics=rows,
        temporal=temporal,
        largest_angular_labels=sorted(
            peaks, key=lambda row: row["angular_acceleration_rad_s2"], reverse=True
        )[:25],
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "fd_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    for group in ("record", "source"):
        table = [row for row in rows if row["group"] == group]
        with (args.output / f"{group}.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    print(json.dumps(report["global_zero_baseline"], indent=2))


if __name__ == "__main__":
    main()
