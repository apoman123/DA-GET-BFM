"""Test whether hidden ground context changes FD labels at identical model inputs.

Constructs snapshot counterfactuals, not new training trajectories. A frozen
joint/base state and applied torque are evaluated under changed external wrench
or absolute base height. Actual collator/encoder FD input tensors are compared.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from model.pretraining import DaGetForPhysicsPretraining  # noqa: E402
from model.training import (
    CollatorSettings,
    PhysicsDataCollator,
    PhysicsTrajectoryDataset,
)  # noqa: E402
from model.training.episodes import Trajectory, process_episode  # noqa: E402
from model.training.frame_store import ProcessedEpisodes  # noqa: E402
from model.training.ground_sim import ContactGeometry, _quaternion, build_mjcf  # noqa: E402

FD_INPUTS = (
    "input_values",
    "parent_indices",
    "joint_mask",
    "adjacency_matrix",
    "spatial_distances",
    "ancestor_distances",
    "descendant_distances",
    "mass_matrix",
    "rigid_body_features",
    "actuator_features",
    "dynamics_features",
    "root_features",
    "variant_rows",
    "fd_torque",
    "variant_peak_torque",
    "acceleration_scale",
    "base_acceleration_scale",
    "total_mass",
    "characteristic_length",
)


def snapshot(
    record: Any,
    trajectory: Trajectory,
    frame: int,
    source: dict[str, Any],
    height_shift: float,
    use_external: bool,
) -> tuple[Trajectory, dict[str, Any]]:
    """Evaluate a controlled MuJoCo snapshot with current-state context changed.

    Args:
        record (EmbodimentRecord): G1 graph and original randomized physical spec.
        trajectory (Trajectory): Original replay used to select current state.
        frame (int): Existing frame at which all observable state is held fixed.
        source (dict[str, Any]): Source geometry and PD-gain metadata.
        height_shift (float): World-z base translation in meters.
        use_external (bool): Apply the recorded harness/push wrench if true.

    Returns:
        tuple[Trajectory, dict[str, Any]]: Three repeated snapshots for collator
            evaluation and MuJoCo diagnostics. Repetition is not a simulated
            history or an estimate of trajectory-level irreducible error.
    """
    graph = record.graph
    peak = record.actuator["peak_torque"].numpy()
    kp = source.get("gain_scale", 1.0) * 2 * peak
    geometry = ContactGeometry(**source.get("contact_geometry", {}))
    model = mujoco.MjModel.from_xml_string(
        build_mjcf(
            record,
            kp,
            0.03 * kp,
            geometry,
            friction=0.9,
            actuator_type="motor",
        )
    )
    data = mujoco.MjData(model)
    qpos = [
        model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
        for name in graph.joint_names
    ]
    qvel = [
        model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
        for name in graph.joint_names
    ]
    rotation = trajectory.base_orientation[frame].numpy()
    position = trajectory.base_position[frame].numpy().copy()
    position[2] += height_shift
    data.qpos[:3], data.qpos[3:7] = position, _quaternion(rotation)
    data.qpos[qpos] = trajectory.positions[frame].numpy()
    data.qvel[:3] = rotation @ trajectory.base_linear_velocity[frame].numpy()
    data.qvel[3:6] = trajectory.base_angular_velocity[frame].numpy()
    data.qvel[qvel] = trajectory.velocities[frame].numpy()
    for actuator in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator)[2:]
        data.ctrl[actuator] = float(
            trajectory.applied_torque[frame, graph.joint_names.index(name)]
        )
    wrench = (
        trajectory.base_external_wrench[frame].numpy().copy()
        if use_external
        else np.zeros(6)
    )
    data.xfrc_applied[1, :3] = rotation @ wrench[:3]
    data.xfrc_applied[1, 3:] = rotation @ (
        wrench[3:] - np.cross(graph.base_com.numpy(), wrench[:3])
    )
    mujoco.mj_forward(model, data)
    mujoco.mj_rnePostConstraint(model, data)
    object_acceleration = np.empty(6)
    # XBODY is the regular base frame; BODY uses principal-inertia axes.
    mujoco.mj_objectAcceleration(
        model, data, mujoco.mjtObj.mjOBJ_XBODY, 1, object_acceleration, 1
    )
    angular_error = float(np.max(np.abs(object_acceleration[:3] - data.qacc[3:6])))
    contacts = np.zeros(len(record.contact_links), dtype=bool)
    for index in range(data.ncon):
        for geom in (data.contact[index].geom1, data.contact[index].geom2):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
            if name.startswith("foot"):
                contacts[int(name[4:].split("_")[0])] = True
    values = {}
    for field in fields(Trajectory):
        value = getattr(trajectory, field.name)
        if field.name.startswith("probe_"):
            values[field.name] = None
        elif torch.is_tensor(value):
            values[field.name] = (
                value
                if field.name == "gravity" and value.ndim == 1
                else value[[frame] * 3].clone()
            )
    values.update(
        embodiment=0,
        base_position=torch.from_numpy(position).expand(3, -1).clone(),
        accelerations=torch.from_numpy(data.qacc[qvel].copy()).expand(3, -1).clone(),
        base_linear_acceleration=torch.from_numpy(rotation.T @ data.qacc[:3])
        .expand(3, -1)
        .clone(),
        base_angular_acceleration=torch.from_numpy(data.qacc[3:6].copy())
        .expand(3, -1)
        .clone(),
        applied_torque=torch.from_numpy(data.qfrc_actuator[qvel].copy())
        .expand(3, -1)
        .clone(),
        contacts=torch.from_numpy(contacts).expand(3, -1).clone(),
        base_external_wrench=torch.from_numpy(wrench).expand(3, -1).clone(),
        fd_ground_geometry={
            **asdict(geometry),
            "normal_world": [0.0, 0.0, 1.0],
            "plane_offset": 0.0,
        },
        fd_ground_friction=0.9,
    )
    return replace(trajectory, **values), dict(
        height_shift_m=height_shift,
        external_wrench_used=use_external,
        contact_count=int(data.ncon),
        base_angular_acceleration_rad_s2=data.qacc[3:6].tolist(),
        base_linear_acceleration_m_s2=(rotation.T @ data.qacc[:3]).tolist(),
        angular_coordinate_error_vs_mj_objectAcceleration=angular_error,
    )


def main() -> None:
    """Write controlled observability comparisons and optional prediction checks.

    Returns:
        None: Writes counterfactual.json without modifying caches or training.

    Raises:
        ValueError: The selected episode is not available in the source cache.
        OSError: Replay, config, checkpoint, or output cannot be read or written.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=133)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = json.loads(args.config.read_text())
    data_config = json.loads(Path(config["data_config"]).read_text())
    store = ProcessedEpisodes(args.source_cache)
    index = next(
        (
            i
            for i, meta in enumerate(store._meta_all["episodes"])
            if meta.get("original_episode_id") == args.episode
        ),
        None,
    )
    if index is None:
        raise ValueError("Selected raw episode is not in the source cache")
    record = store.records()[store.embodiment(index)]
    source = next(
        source
        for source in data_config["sources"]
        if source["name"] == record.name.split("/")[0]
    )
    trajectory = torch.load(
        args.rollouts / f"trajectory-{args.episode:08d}.pt",
        weights_only=False,
        map_location="cpu",
    )
    frame = int(trajectory.base_angular_acceleration.norm(dim=-1).argmax())
    batches, cases = [], []
    collator = PhysicsDataCollator(
        [record], 25, CollatorSettings.from_config(data_config)
    )
    for name, shift, use_external in (
        ("original_context", 0.0, True),
        ("external_wrench_removed", 0.0, False),
        ("base_lifted_10cm", 0.1, True),
    ):
        changed, details = snapshot(
            record, trajectory, frame, source, shift, use_external
        )
        processed = process_episode(
            record,
            changed,
            proposal_variants=0,
            include_fd_context=bool(data_config.get("fd_context", False)),
        )
        dataset = PhysicsTrajectoryDataset(
            [record], [(0, processed)], 25, group_variants=True
        )
        torch.manual_seed(42)
        batch = collator([dataset[0]])
        batches.append(batch)
        cases.append(dict(case=name, **details))
    baseline = batches[0]
    for batch, case in zip(batches, cases):
        input_keys = (*FD_INPUTS, "fd_context") if "fd_context" in batch else FD_INPUTS
        differences = {
            key: float((batch[key].double() - baseline[key].double()).abs().max())
            if batch[key].numel()
            else 0.0
            for key in input_keys
        }
        case["fd_input_max_differences"] = differences
        case["legacy_fd_inputs_identical"] = all(
            differences[key] == 0 for key in FD_INPUTS
        )
        case["all_fd_inputs_identical"] = all(
            value == 0 for value in differences.values()
        )
        case["normalized_base_target_difference"] = (
            batch["fd_base_target"] - baseline["fd_base_target"]
        ).tolist()
        case["normalized_joint_target_max_difference"] = float(
            (batch["fd_target"] - baseline["fd_target"]).abs().max()
        )
    if args.checkpoint:
        model = DaGetForPhysicsPretraining.from_pretrained(args.checkpoint).eval()
        with torch.inference_mode():
            outputs = [model(**batch) for batch in batches]
        for output, case in zip(outputs, cases):
            case["fd_joint_prediction_max_difference"] = float(
                (
                    output.predictions["fd_acceleration"]
                    - outputs[0].predictions["fd_acceleration"]
                )
                .abs()
                .max()
            )
            case["fd_base_prediction_max_difference"] = float(
                (
                    output.predictions["fd_base_acceleration"]
                    - outputs[0].predictions["fd_base_acceleration"]
                )
                .abs()
                .max()
            )
    report = dict(
        protocol="Controlled instantaneous snapshots, not trajectory replay or estimated irreducible risk",
        record=record.name,
        original_raw_episode=args.episode,
        frame=frame,
        common_friction=0.9,
        checkpoint=str(args.checkpoint),
        note="Repeated snapshots are only used to build identical model-input histories; no training is performed.",
        cases=cases,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "counterfactual.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    for case in cases:
        print(json.dumps(case), flush=True)


if __name__ == "__main__":
    main()
