"""Summarize FD eligibility statistics without changing the training objective."""

from __future__ import annotations


def summarize_fd_statistics(
    means: dict[str, float], batches: int, prefix: str
) -> dict[str, float]:
    """Convert accumulated FD sufficient statistics into valid-label metrics.

    Args:
        means (dict[str, float]): Mean per-microbatch fd_stat_* numerators/counts.
        batches (int): Positive number of accumulated microbatches.
        prefix (str): Empty for training or eval_ for validation log keys.

    Returns:
        dict[str, float]: Total label counts, eligibility fractions, and
            valid-label-normalized component losses. Optional source/kind sums
            yield executed/probe MSE, Zero MSE, ratios, and counts; empty groups
            emit only counts. Base components retain lambda_base_acceleration.
            No unknown-data value is used as a label.
    """
    if "fd_stat_rows" not in means:
        return {}
    joint_weight = means["fd_stat_joint_weight"]
    base_rows = means["fd_stat_base_rows"]
    rows = max(means["fd_stat_rows"], 1.0)
    joint = (
        means["fd_stat_joint_error"] / joint_weight if joint_weight > 0 else 0.0
    )
    linear = (
        means["fd_stat_base_linear_error"] / base_rows if base_rows > 0 else 0.0
    )
    angular = (
        means["fd_stat_base_angular_error"] / base_rows
        if base_rows > 0
        else 0.0
    )
    values = dict(
        fd_joint_valid_loss=joint,
        fd_base_linear_valid_loss=linear,
        fd_base_angular_valid_loss=angular,
        fd_valid_loss=joint + linear + angular,
        fd_joint_label_count=round(means["fd_stat_joint_rows"] * batches),
        fd_base_label_count=round(base_rows * batches),
        fd_total_variant_count=round(means["fd_stat_rows"] * batches),
        fd_joint_valid_fraction=means["fd_stat_joint_rows"] / rows,
        fd_base_valid_fraction=base_rows / rows,
    )
    for field in ("wrench", "geometry", "contact"):
        key = f"fd_stat_{field}_known_rows"
        if key in means:
            denominator = means.get("fd_stat_eligible_rows", 0.0)
            values[f"fd_{field}_known_fraction"] = (
                means[key] / denominator if denominator > 0 else 0.0
            )
    for key, group_rows in means.items():
        if not key.startswith("fd_stat_group_") or not key.endswith("_rows"):
            continue
        stem = key[:-5]
        group = stem[len("fd_stat_group_") :]
        values[f"fd_base_angular_{group}_label_count"] = round(
            group_rows * batches
        )
        if group_rows <= 0:
            continue
        error, zero = means[f"{stem}_error"], means[f"{stem}_zero"]
        values[f"fd_base_angular_{group}_valid_loss"] = error / group_rows
        values[f"fd_base_angular_{group}_zero_loss"] = zero / group_rows
        if zero > 0:
            values[f"fd_base_angular_{group}_to_zero"] = error / zero
    return {
        f"{prefix}{name}": round(value, 6) for name, value in values.items()
    }
