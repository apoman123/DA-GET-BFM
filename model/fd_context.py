"""Causal, availability-masked environment inputs for the FD branch only."""

from __future__ import annotations

from typing import Any

import torch

FD_CONTACT_FEATURES = (
    "gap_m",
    "gap_known",
    "contact",
    "contact_known",
    "friction",
    "friction_known",
    "normal_x",
    "normal_y",
    "normal_z",
    "normal_known",
    "radius_m",
    "foot_length_m",
    "foot_width_m",
    "sole_x_m",
    "sole_y_m",
    "sole_z_m",
    "geometry_known",
)
"""Seventeen per-joint fields; known flags are 0/1, normals are in the base frame."""
FD_CONTACT_SIZE = len(FD_CONTACT_FEATURES)
FD_CONTEXT_SIZE = 7 + FD_CONTACT_SIZE
"""Normalized force[3], moment[3], wrench-known, and per-joint contact fields."""
FD_DISTANCE_COLUMNS = (0, 10, 11, 12, 13, 14, 15)


def observed_fd_context(record: Any, trajectory: Any) -> dict[str, torch.Tensor]:
    """Extract current external wrench and contact geometry without target leakage.

    Args:
        record (EmbodimentRecord): Graph and contact-link ownership metadata.
        trajectory (Trajectory): Current q, base pose, observed contacts, optional
            external wrench, fd_ground_geometry, and fd_ground_friction.

    Returns:
        dict[str, Tensor]: fd_external_wrench [T, 6] in base-frame SI units about
            the base origin; fd_external_wrench_known [T] bool; and
            fd_contact_context [T, J, 17] with the FD_CONTACT_FEATURES layout.
            Missing values are zero with their known flags zero. Neither action,
            acceleration, next state, nor contact-force targets are read.

    Raises:
        ValueError: Observed wrench shape or supplied ground-plane normal is invalid.
    """
    steps, joints = trajectory.positions.shape
    context = torch.zeros(steps, joints, FD_CONTACT_SIZE, dtype=torch.float32)
    wrench = torch.zeros(steps, 6, dtype=torch.float32)
    known = torch.zeros(steps, dtype=torch.bool)
    if trajectory.base_external_wrench is not None:
        if trajectory.base_external_wrench.shape != (steps, 6):
            raise ValueError("base_external_wrench must have shape [T, 6]")
        wrench = trajectory.base_external_wrench.float().clone()
        known[:] = True
    links = record.contact_links
    geometry = getattr(trajectory, "fd_ground_geometry", None)
    friction = getattr(trajectory, "fd_ground_friction", None)
    observed = trajectory.contacts
    owners = record.contact_joints.tolist()
    if observed is not None and observed.shape == (steps, len(links)):
        for contact, owner in enumerate(owners):
            if owner >= 0:
                context[:, owner, 2] = torch.maximum(
                    context[:, owner, 2], observed[:, contact].float()
                )
                context[:, owner, 3] = 1
    if geometry is not None and links:
        radius = float(geometry["radius"])
        foot_size = geometry["foot_size"]
        sole = torch.tensor(geometry["sole_offset"], dtype=torch.float64)
        surface = (
            record.surface_contacts
            if record.surface_contacts is not None
            else len(links) <= 2
        )
        offsets = (
            torch.tensor(
                [
                    [sx * foot_size[0] / 2, sy * foot_size[1] / 2, 0.0]
                    for sx in (-1, 1)
                    for sy in (-1, 1)
                ],
                dtype=torch.float64,
            )
            if surface
            else torch.zeros(1, 3, dtype=torch.float64)
        )
        offsets = offsets + sole
        normal = torch.tensor(
            geometry.get("normal_world", [0.0, 0.0, 1.0]), dtype=torch.float64
        )
        if (
            normal.shape != (3,)
            or not torch.isfinite(normal).all()
            or normal.norm() < 1e-9
        ):
            raise ValueError("ground normal must be a finite nonzero 3-vector")
        normal = normal / normal.norm()
        pose_known = (
            trajectory.base_orientation is not None
            and trajectory.base_position is not None
        )
        if pose_known:
            rotation = trajectory.base_orientation.double()
            normal_base = (rotation.transpose(-1, -2) @ normal[:, None]).squeeze(-1)
            poses = record.graph.link_poses(trajectory.positions.double(), list(links))
        for contact, owner in enumerate(owners):
            if owner < 0:
                continue
            context[:, owner, 10:16] = torch.tensor(
                [radius, *foot_size, *sole.tolist()]
            )
            context[:, owner, 16] = 1
            if friction is not None:
                context[:, owner, 4:6] = torch.tensor([float(friction), 1.0])
            if pose_known:
                centers_base = (
                    poses[:, contact, None, :3, :3] @ offsets[None, :, :, None]
                ).squeeze(-1) + poses[:, contact, None, :3, 3]
                world = (rotation[:, None] @ centers_base[..., None]).squeeze(
                    -1
                ) + trajectory.base_position[:, None].double()
                gap = (
                    (
                        (world * normal).sum(-1)
                        - float(geometry.get("plane_offset", 0.0))
                        - radius
                    )
                    .amin(-1)
                    .float()
                )
                previous = context[:, owner, 1] > 0
                context[:, owner, 0] = torch.where(
                    previous, torch.minimum(context[:, owner, 0], gap), gap
                )
                context[:, owner, 1] = 1
                context[:, owner, 6:9] = normal_base.float()
                context[:, owner, 9] = 1
    return dict(
        fd_external_wrench=wrench,
        fd_external_wrench_known=known,
        fd_contact_context=context,
    )


def normalize_fd_context(
    wrench: torch.Tensor,
    wrench_known: torch.Tensor,
    contact: torch.Tensor,
    mass: torch.Tensor,
    length: torch.Tensor,
) -> torch.Tensor:
    """Normalize observed FD inputs while preserving availability flags.

    Args:
        wrench (Tensor): [B, 6] base-origin wrench in SI units.
        wrench_known (Tensor): [B] availability flags.
        contact (Tensor): [B, J, 17] unnormalized contact context.
        mass (Tensor): [B] positive supplied robot masses, in kg.
        length (Tensor): [B] positive characteristic lengths, in meters.

    Returns:
        Tensor: [B, J, 24] dimensionless FD-only context. Unknown wrench values
            are suppressed even if their buffers contain nonzero placeholders.
    """
    from model.dynamics import STANDARD_GRAVITY

    mass, length = mass.clamp_min(1e-9), length.clamp_min(1e-9)
    force = mass * STANDARD_GRAVITY
    scales = torch.stack(
        (force, force, force, force * length, force * length, force * length), -1
    )
    known = wrench_known.to(wrench.dtype)
    global_values = torch.cat((wrench / scales * known[:, None], known[:, None]), -1)
    local = contact.clone()
    local[..., 0] *= local[..., 1]
    local[..., 2] *= local[..., 3]
    local[..., 4] *= local[..., 5]
    local[..., 6:9] *= local[..., 9:10]
    local[..., 10:16] *= local[..., 16:17]
    local[..., list(FD_DISTANCE_COLUMNS)] /= length[:, None, None]
    return torch.cat((global_values[:, None].expand(-1, local.shape[1], -1), local), -1)
