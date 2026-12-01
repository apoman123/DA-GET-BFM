"""Process trajectory windows with the temporal context of their full episodes."""

from __future__ import annotations

import math
from dataclasses import fields, replace
from typing import Any

import torch

from model.training.episodes import EmbodimentRecord, Trajectory, process_episode


def _skip_draws(generator: torch.Generator, count: int, integer: bool) -> None:
    """Advance a CPU random stream using bounded temporary storage.

    Args:
        generator (torch.Generator): Mutable, seeded CPU random stream.
        count (int): Nonnegative number of scalar draws to discard.
        integer (bool): Use the proposal sign stream rather than float64 uniforms.

    Returns:
        None: Advances generator; allocates at most 65,536 scalar values at once.
    """
    while count:
        size = min(count, 65_536)
        if integer:
            torch.randint(0, 2, (size,), generator=generator)
        else:
            torch.empty(size, dtype=torch.float64).uniform_(
                math.log(0.02), math.log(2.0), generator=generator
            )
        count -= size


def proposal_slice(
    record: EmbodimentRecord, steps: int, count: int, seed: int, start: int, stop: int
) -> torch.Tensor:
    """Reproduce a slice of full-episode proposals without allocating the full array.

    Args:
        record (EmbodimentRecord): Robot supplying peak torque per joint.
        steps (int): Total episode frames, at least stop.
        count (int): Positive proposals per frame.
        seed (int): Original episode proposal seed.
        start (int): First requested frame, inclusive, nonnegative.
        stop (int): Last requested frame, exclusive, between start and steps.

    Returns:
        torch.Tensor: Float64 ``[stop-start, count, J]`` torques in N m,
        matching the CPU generator sequence used by full-episode processing.
        Temporary RNG storage is bounded independently of episode length.
    """
    generator = torch.Generator().manual_seed(seed)
    width = count * record.graph.num_joints
    shape = (stop - start, count, record.graph.num_joints)
    _skip_draws(generator, start * width, False)
    fraction = (
        torch.empty(shape, dtype=torch.float64)
        .uniform_(math.log(0.02), math.log(2.0), generator=generator)
        .exp_()
    )
    # Full episodes draw every fraction before drawing any signs.
    _skip_draws(generator, (steps - stop) * width, False)
    _skip_draws(generator, start * width, True)
    sign = torch.randint(0, 2, shape, generator=generator).to(torch.float64) * 2 - 1
    return sign * fraction * record.actuator["peak_torque"]


def process_window(
    record: EmbodimentRecord,
    trajectory: Trajectory,
    start: int,
    stop: int,
    seed: int,
    options: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Compute a frame range with derivative, contact, and transition halos.

    Args:
        record (EmbodimentRecord): Robot corresponding to trajectory.
        trajectory (Trajectory): Original episode, including optional probes.
        start (int): First output frame, inclusive, nonnegative.
        stop (int): Output end, exclusive, at most the episode length.
        seed (int): Original episode seed for proposal reproducibility.
        options (dict[str, Any]): Original process_episode keyword options.

    Returns:
        dict[str, torch.Tensor]: Independently owned per-frame tensors for
        ``[start, stop)`` and the scalar dt. Statistics are omitted. Only the
        requested range plus a small halo undergoes expensive physics processing.

    Raises:
        ValueError: The range is empty, out of bounds, or physics inputs are invalid.
    """
    steps = len(trajectory.positions)
    if not 0 <= start < stop <= steps:
        raise ValueError("window must satisfy 0 <= start < stop <= episode steps")
    # Two nested derivatives reach two frames away. Contact stability can
    # inspect margin frames away, whose inferred contacts need those derivatives.
    halo = max(3, int(options.get("contact_margin_steps", 2)) + 2)
    left, right = max(0, start - halo), min(steps, stop + halo)
    values = {}
    for item in fields(trajectory):
        value = getattr(trajectory, item.name)
        if torch.is_tensor(value):
            # Gravity is the only tensor field that also accepts a static vector.
            if item.name != "gravity" or (value.ndim > 1 and value.shape[0] != 1):
                value = value[left:right]
            values[item.name] = value
    sliced = replace(trajectory, **values)
    count = int(options.get("proposal_variants", 2))
    proposals = None
    if trajectory.probe_torques is None and count > 0:
        proposals = proposal_slice(record, steps, count, seed, left, right)
    with torch.no_grad():
        episode = process_episode(
            record, sliced, seed=seed, proposal_torques=proposals, **options
        )
    return {
        key: value.clone()
        if value.ndim == 0
        else value[start - left : stop - left].clone()
        for key, value in episode.items()
        if not key.startswith("_")
    }
