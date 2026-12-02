"""Calibrate FD angular readouts and separate executed anchors from action changes."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def command_reference_index(layout: dict) -> int:
    """Locate the most recent previous-command effort in a causal joint token.

    Args:
        layout (dict): Token metadata with positive history_size and lists
            variable_global, variable_local, and optional fixed_global. The
            local list must contain prev_action_torque; history is feature-major.

    Returns:
        int: Nonnegative observation-token column; no task label is consulted.

    Raises:
        ValueError: History or previous-command metadata is missing.
    """
    history = int(layout.get("history_size", 0))
    local = layout.get("variable_local", [])
    if history < 1 or "prev_action_torque" not in local:
        raise ValueError(
            "FD calibration requires causal previous-command token metadata"
        )
    return (
        history * len(layout.get("variable_global", []))
        + len(layout.get("fixed_global", []))
        + history * local.index("prev_action_torque")
        + history
        - 1
    )


def command_summary(
    applied: torch.Tensor, reference: torch.Tensor, active: torch.Tensor
) -> torch.Tensor:
    """Summarize current effort versus the causal previous requested effort.

    Args:
        applied (Tensor): Peak-normalized current applied efforts [V, J].
        reference (Tensor): Previous requested efforts / peak [V, J]; clipped
            to [-1, 1] to represent the command envelope, not a torque label.
        active (Tensor): Boolean actuated, nonpadded joint mask [V, J].

    Returns:
        Tensor: [V, 6] difference RMS, maximum absolute difference, cosine
        similarity, current RMS, reference RMS, and fraction within 5% of peak.
        Empty masks yield zeros. No acceleration or future state is read.
    """
    weights = active.to(applied.dtype)
    count = weights.sum(-1).clamp_min(1)
    current = applied * weights
    previous = reference.clamp(-1, 1) * weights
    delta = current - previous
    current_rms = (current.square().sum(-1) / count).clamp_min(1e-12).sqrt()
    previous_rms = (previous.square().sum(-1) / count).clamp_min(1e-12).sqrt()
    cosine = (current * previous).sum(-1) / count
    cosine = cosine / (current_rms * previous_rms).clamp_min(1e-6)
    values = torch.stack(
        (
            (delta.square().sum(-1) / count).clamp_min(1e-12).sqrt(),
            delta.abs().amax(-1),
            cosine,
            current_rms,
            previous_rms,
            ((delta.abs() < 0.05) * weights).sum(-1) / count,
        ),
        -1,
    )
    return values * active.any(-1, keepdim=True).to(values.dtype)


class FdAngularCalibration(nn.Module):
    """Apply a causal, identity-initialized angular gain and offset correction.

    Attributes:
        network (nn.Sequential): LayerNorm and two-layer GELU MLP. Input width
            is hidden_size + 9; output is three gain logits and three offsets.
    """

    def __init__(self, hidden_size: int, intermediate_size: int = 256) -> None:
        """Allocate a calibration MLP whose initial output preserves FD exactly.

        Args:
            hidden_size (int): Positive pooled graph-mixer feature width.
            intermediate_size (int): Positive MLP width; defaults to 256.

        Returns:
            None: Creates parameters and initializes the final layer to zero.

        Raises:
            ValueError: Either feature width is nonpositive.
        """
        super().__init__()
        if min(hidden_size, intermediate_size) < 1:
            raise ValueError("FD calibration widths must be positive")
        self.network = nn.Sequential(
            nn.LayerNorm(hidden_size + 9),
            nn.Linear(hidden_size + 9, intermediate_size),
            nn.GELU(),
            nn.Linear(intermediate_size, 6),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(
        self,
        pooled: torch.Tensor,
        base: torch.Tensor,
        applied: torch.Tensor,
        reference: torch.Tensor,
        active: torch.Tensor,
    ) -> torch.Tensor:
        """Correct angular acceleration while preserving linear prediction values.

        Args:
            pooled (Tensor): Action-mixed state features [V, hidden_size].
            base (Tensor): Original normalized base acceleration [V, 6].
            applied (Tensor): Current normalized efforts [V, J].
            reference (Tensor): Previous requested efforts / peak [V, J].
            active (Tensor): Boolean valid actuator mask [V, J].

        Returns:
            Tensor: [V, 6]; first three values are unchanged. Angular values
            use 2*sigmoid(gain)*base + offset. Inputs contain no task labels.
        """
        inputs = torch.cat(
            (
                pooled,
                torch.asinh(base[..., 3:]),
                command_summary(applied, reference, active),
            ),
            -1,
        )
        return self.from_features(inputs, base)

    def from_features(
        self, inputs: torch.Tensor, base: torch.Tensor
    ) -> torch.Tensor:
        """Apply calibration to precomputed causal features without running an encoder.

        Args:
            inputs (Tensor): [..., hidden_size+9] pooled features, asinh angular
                predictions, and six command-summary values in that order.
            base (Tensor): Corresponding original normalized predictions [...,6].

        Returns:
            Tensor: Same shape as base; its linear components are unchanged.
        """
        output = self.network(inputs)
        angular = (
            2 * output[..., :3].sigmoid() * base[..., 3:] + output[..., 3:]
        )
        return torch.cat((base[..., :3], angular), -1)


def paired_angular_objective(
    prediction: torch.Tensor,
    teacher: torch.Tensor,
    batch: dict[str, torch.Tensor],
    source_count: int,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Balance executed anchors, robust action changes, and probe preservation.

    Args:
        prediction (Tensor): Calibrated normalized base acceleration [V, 6].
        teacher (Tensor): Uncalibrated readout [V, 6]; detached for the guard.
        batch (dict[str, Tensor]): FD targets/masks and CPU-validated pairing
            metadata: fd_reference_rows [V], fd_is_probe [V], fd_source_index
            [V], fd_source_weight [V], fd_anchor_scale [V], fd_probe_scale [V].
            Scales and weights derive only from the original training split.
        source_count (int): Positive fixed number of supervised training sources.

    Returns:
        tuple[Tensor, dict[str, Tensor]]: Scalar angular objective and four
        weighted contributions: anchor, delta, probe, guard. Anchor uses Huber
        on executed error / source scale; delta uses 0.1*Huber on paired error
        normalized by sqrt(1 + target-change MSE); probe uses 0.3*Huber(delta=3)
        on error / training residual scale. Guard is 30 times the mean positive
        source-level probe MSE increase over the detached uncalibrated readout.
        Empty masks yield differentiable zeros. Raw evaluation MSE is unchanged.

    Raises:
        ValueError: Pairing metadata is missing or source_count is nonpositive.
    """
    keys = (
        "fd_reference_rows",
        "fd_is_probe",
        "fd_source_index",
        "fd_source_weight",
        "fd_anchor_scale",
        "fd_probe_scale",
    )
    if source_count < 1 or any(key not in batch for key in keys):
        raise ValueError(
            "Paired FD requires grouped variants and training-source statistics"
        )
    valid = batch["fd_base_mask"].bool()
    reference = batch["fd_reference_rows"]
    refs = reference.clamp_min(0)
    probe = batch["fd_is_probe"].bool()
    anchor_mask = valid & ~probe
    pair_mask = valid & probe & valid[refs] & (reference >= 0)
    probe_mask = valid & probe
    weight = batch["fd_source_weight"].to(prediction.dtype)
    error = prediction[:, 3:] - batch["fd_base_target"][:, 3:]
    scale = batch["fd_anchor_scale"].clamp_min(1e-6)
    probe_scale = batch["fd_probe_scale"].clamp_min(1e-6)
    anchor_value = F.huber_loss(
        error / scale[:, None], torch.zeros_like(error), reduction="none"
    ).mean(-1)
    change = batch["fd_base_target"][:, 3:] - batch["fd_base_target"][refs, 3:]
    change_scale = (1 + change.square().mean(-1, keepdim=True)).sqrt()
    pair_error = (error - error[refs]) / change_scale
    delta_value = F.huber_loss(
        pair_error, torch.zeros_like(pair_error), reduction="none"
    ).mean(-1)
    normalized = error / probe_scale[:, None]
    probe_value = F.huber_loss(
        normalized, torch.zeros_like(normalized), delta=3.0, reduction="none"
    ).mean(-1)
    anchor_weights = weight * anchor_mask
    delta_weights = weight * pair_mask
    probe_weights = weight * probe_mask
    anchor = (
        anchor_value * anchor_weights
    ).sum() / anchor_weights.sum().clamp_min(1e-12)
    delta = (
        0.1
        * (delta_value * delta_weights).sum()
        / delta_weights.sum().clamp_min(1e-12)
    )
    probe_term = (
        0.3
        * (probe_value * probe_weights).sum()
        / probe_weights.sum().clamp_min(1e-12)
    )
    teacher_error = (
        teacher[:, 3:].detach() - batch["fd_base_target"][:, 3:]
    ) / probe_scale[:, None]
    difference = normalized.square().mean(-1) - teacher_error.square().mean(-1)
    source = batch["fd_source_index"].clamp_min(0)
    counts = prediction.new_zeros(source_count).scatter_add(
        0, source, probe_mask.to(prediction.dtype)
    )
    sums = prediction.new_zeros(source_count).scatter_add(
        0, source, difference * probe_mask
    )
    guard = (
        30
        * (F.relu(sums / counts.clamp_min(1)) * (counts > 0)).sum()
        / (counts > 0).sum().clamp_min(1)
    )
    parts = dict(anchor=anchor, delta=delta, probe=probe_term, guard=guard)
    return sum(parts.values()), parts


def grouped_angular_statistics(
    prediction: torch.Tensor,
    batch: dict[str, torch.Tensor],
    source_names: list[str],
    coefficient: float,
) -> dict[str, torch.Tensor]:
    """Accumulate unchanged angular errors and Zero by source and variant kind.

    Args:
        prediction (Tensor): Normalized base predictions [V,6]; detached here.
        batch (dict[str, Tensor]): Base targets/mask and validated source indices
            and probe flags [V] from the grouped collator.
        source_names (list[str]): Nonempty source names in source-index order.
        coefficient (float): Nonnegative base-acceleration loss coefficient.

    Returns:
        dict[str, Tensor]: Scalar count, angular error sum, and Zero error sum
        for every source/kind. Squared angular errors divide by six, retaining
        the original FD metric; empty groups have zero counts and sums.
    """
    target = batch["fd_base_target"].detach()[:, 3:]
    error = (
        coefficient * (prediction.detach()[:, 3:] - target).square().sum(-1) / 6
    )
    zero = coefficient * target.square().sum(-1) / 6
    valid = batch["fd_base_mask"].to(error.dtype)
    index = (
        2 * batch["fd_source_index"].clamp_min(0) + batch["fd_is_probe"].long()
    )
    size = 2 * len(source_names)
    counts = error.new_zeros(size).scatter_add(0, index, valid)
    errors = error.new_zeros(size).scatter_add(0, index, error * valid)
    zeros = error.new_zeros(size).scatter_add(0, index, zero * valid)
    result = {}
    for source, name in enumerate(source_names):
        for kind, label in enumerate(("executed", "probe")):
            prefix = f"fd_stat_group_{name}_{label}"
            position = 2 * source + kind
            result[f"{prefix}_rows"] = counts[position]
            result[f"{prefix}_error"] = errors[position]
            result[f"{prefix}_zero"] = zeros[position]
    return result
