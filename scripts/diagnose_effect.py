"""Audit effect errors on stratified validation frames without changing training.

Reports loss-weighted components using the training joint reduction, plus stationary,
velocity-persistence, and constant-twist baselines. Only existing cached data is
read. CPU is the default so the analysis can coexist with GPU training.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from model.dynamics import frame_velocities  # noqa: E402
from model.pretraining import (  # noqa: E402
    DaGetForPhysicsPretraining,
    geodesic_distance,
    rotation_from_6d,
)
from model.training import build_physics_datasets  # noqa: E402
from model.training.episodes import exp_rotation  # noqa: E402

TERMS = ("position", "rotation", "linear_velocity", "angular_velocity")
TARGETS = (
    "effect_delta_position",
    "effect_rotation",
    "effect_linear_velocity",
    "effect_angular_velocity",
)


def component_errors(
    predictions: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    coefficients: list[float],
) -> torch.Tensor:
    """Compute the four weighted per-variant effect components.

    Args:
        predictions (dict[str, Tensor]): Predictions keyed like effect labels.
        batch (dict[str, Tensor]): Labels and bool effect_mask of shape [V, J].
        coefficients (list[float]): Four task-internal lambda coefficients.

    Returns:
        Tensor: [V, 4] weighted errors, averaged over valid joints per variant.
            Empty-mask rows are zero and must be excluded by the caller.
    """
    errors = []
    mask = batch["effect_mask"]
    for key, coefficient in zip(TARGETS, coefficients):
        if key == "effect_rotation":
            value = geodesic_distance(predictions[key], batch[key]).square()
        else:
            value = (predictions[key] - batch[key]).square().sum(-1)
        errors.append(coefficient * (value * mask).sum(-1) / mask.sum(-1).clamp_min(1))
    return torch.stack(errors, -1)


def effect_predictions(
    model: DaGetForPhysicsPretraining,
    batch: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Run exactly the evaluation encoder and effect head, skipping other heads.

    Args:
        model (DaGetForPhysicsPretraining): Loaded checkpoint in evaluation mode.
        batch (dict[str, Tensor]): Unpacked collator output on the model device.

    Returns:
        dict[str, Tensor]: Four predictions keyed by their effect target names.
    """
    embeddings = model.encode(**batch)
    rows = batch["variant_rows"]
    distances = tuple(
        batch[name][rows]
        for name in (
            "spatial_distances",
            "ancestor_distances",
            "descendant_distances",
        )
    )
    mixed = model.effect_mixer(
        embeddings[rows],
        batch["effect_input"],
        distances,
        batch["joint_mask"][rows],
    )
    output = model.effect_head(mixed)
    predictions = dict(
        zip(
            TARGETS,
            (
                output[..., :3],
                rotation_from_6d(output[..., 3:9]),
                output[..., 9:12],
                output[..., 12:15],
            ),
        )
    )
    if model.config.effect_prediction_mode == "residual":
        for key in TARGETS:
            reference = batch[key.replace("effect_", "effect_reference_", 1)]
            predictions[key] = (predictions[key] @ reference if key == "effect_rotation"
                                else predictions[key] + reference)
    return predictions


def motion_baselines(
    record: Any,
    samples: list[dict[str, Any]],
    batch: dict[str, torch.Tensor],
) -> dict[str, dict[str, torch.Tensor]]:
    """Build causal motion baselines from current state, never next-step labels.

    Args:
        record (EmbodimentRecord): Common robot of all samples in this batch.
        samples (list[dict]): Unpadded dataset samples with q, qd, base history.
        batch (dict[str, Tensor]): Collated CPU batch with variant rows/scales.

    Returns:
        dict[str, dict[str, Tensor]]: Stationary (zero velocities), persistence
            (zero displacement, current velocities), and constant_twist
            (integrated current twist) predictions in the label normalization.
            Rotation persistence holds current FK orientation, not identity.
    """
    graph = record.graph
    length = graph.characteristic_length
    positions = torch.stack([s["positions"] for s in samples]).double()
    velocities = torch.stack([s["velocities"] for s in samples]).double()
    base = torch.stack([s["variable_global"][-1] for s in samples]).double()
    linear, angular = frame_velocities(
        graph,
        positions,
        velocities,
        base[:, 6:9] * length,
        base[:, 3:6],
    )
    rows = batch["variant_rows"]
    scales = batch["effect_scales"]
    rotation = graph.forward_kinematics(positions)[..., :3, :3][rows].float()
    linear, angular = (linear[rows] / length).float(), angular[rows].float()
    dt = batch["frame_dt"][rows, None, None]
    normalized_linear = linear / scales[:, None, None, 1]
    normalized_angular = angular / scales[:, None, None, 2]
    zero = torch.zeros_like(linear)
    return {
        "stationary": dict(zip(TARGETS, (zero, rotation, zero, zero))),
        "persistence": dict(
            zip(
                TARGETS,
                (
                    zero,
                    rotation,
                    normalized_linear,
                    normalized_angular,
                ),
            )
        ),
        "constant_twist": dict(
            zip(
                TARGETS,
                (
                    linear * dt / scales[:, None, None, 0],
                    exp_rotation(angular * dt) @ rotation,
                    normalized_linear,
                    normalized_angular,
                ),
            )
        ),
    }


def sample_indices(
    dataset: Any, count: int, seed: int
) -> dict[int, tuple[list[int], int]]:
    """Draw uniform frames within each represented record without reading tensors.

    Args:
        dataset (PhysicsTrajectoryDataset): Grouped-variant evaluation dataset.
        count (int): Maximum positive number of frames per record.
        seed (int): Deterministic random seed.

    Returns:
        dict[int, tuple[list[int], int]]: Record IDs mapped to sorted sample
            indices and population frame counts for inverse-probability weights.

    Raises:
        ValueError: Samples do not group all variants of a frame.
    """
    if not dataset.group_variants:
        raise ValueError("Effect diagnosis currently requires group_variants=true")
    episodes = defaultdict(list)
    for episode in range(len(dataset.episodes)):
        episodes[dataset.episodes.embodiment(episode)].append(episode)
    result = {}
    rng = random.Random(seed)
    for record, entries in sorted(episodes.items()):
        starts = [0]
        for episode in entries:
            starts.append(starts[-1] + dataset.episodes.steps(episode))
        chosen = rng.sample(range(starts[-1]), min(count, starts[-1]))
        indices = []
        for position in chosen:
            slot = bisect.bisect_right(starts, position) - 1
            indices.append(
                int(dataset.index.starts[entries[slot]]) + position - starts[slot]
            )
        result[record] = (sorted(indices), starts[-1])
    return result


def summarize_frames(path: Path) -> list[dict[str, Any]]:
    """Aggregate row errors without overrepresenting sources with more probes.

    Args:
        path (Path): Per-variant CSV produced by this diagnostic.

    Returns:
        list[dict[str, Any]]: Frame-weighted metrics by record/source/family and
            overall. Variant-only groups retain variant weighting. Frame means
            approximate Trainer's batch means for homogeneous batches; mixed
            batches and invalid labels can yield different reductions.
    """
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    counts = Counter((row["record"], row["sample"], row["method"]) for row in rows)
    accumulators = {}
    for row in rows:
        values = torch.tensor([float(row[name]) for name in TERMS], dtype=torch.float64)
        frame_variants = counts[(row["record"], row["sample"], row["method"])]
        for group, label in (
            ("record", row["record"]),
            ("source", row["source"]),
            ("family", row["family"] or "unspecified"),
            ("variant", "executed" if int(row["variant"]) == 0 else "probe"),
            ("overall", "all"),
        ):
            weight = float(row["weight"]) / (
                1 if group == "variant" else frame_variants
            )
            key = (group, label, row["method"])
            sums, denominator, count = accumulators.get(
                key, (torch.zeros(4, dtype=torch.float64), 0.0, 0)
            )
            accumulators[key] = (
                sums + weight * values,
                denominator + weight,
                count + 1,
            )
    metrics = []
    for (group, label, method), (sums, denominator, count) in accumulators.items():
        means = (sums / denominator).tolist()
        metrics.append(
            dict(
                group=group,
                label=label,
                method=method,
                sampled_valid_variants=count,
                estimated_weight=denominator,
                weight_unit="variants" if group == "variant" else "frames",
                **dict(zip(TERMS, means)),
                total=sum(means),
            )
        )
    return metrics


def main() -> None:
    """Write per-frame CSV and grouped effect diagnostic JSON from a checkpoint.

    Returns:
        None: Reads existing caches/checkpoint; writes artifacts under --output.

    Raises:
        ValueError: Config lacks grouped validation data or valid sample limits.
        OSError: Cache/checkpoint input or report output cannot be accessed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames-per-record", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--sources", nargs="+", help="Optional exact record-name source prefixes"
    )
    args = parser.parse_args()
    if min(args.frames_per_record, args.batch_size, args.threads) < 1:
        raise ValueError("Frame count, batch size, and thread count must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    config = json.loads(args.config.read_text())
    datasets = build_physics_datasets(
        config["data_config"],
        config["cache_dir"],
        workers=1,
        online_preprocessing=False,
        subset_config=config.get("subset_config"),
    )
    dataset = datasets.eval
    if dataset is None:
        raise ValueError("No evaluation dataset")
    model = DaGetForPhysicsPretraining.from_pretrained(args.checkpoint).eval()
    coefficients = [
        getattr(model.config, f"lambda_effect_{name}")
        for name in (
            "position",
            "rotation",
            "velocity",
            "angular_velocity",
        )
    ]
    selection = sample_indices(dataset, args.frames_per_record, args.seed)
    if args.sources:
        selection = {
            key: value
            for key, value in selection.items()
            if datasets.records[key].name.split("/")[0] in args.sources
        }
        if not selection:
            raise ValueError("No validation records match --sources")
    collator = datasets.collator(model.config.fd_statistics or None)
    args.output.mkdir(parents=True, exist_ok=True)
    fields = [
        "record_id",
        "record",
        "source",
        "family",
        "sample",
        "episode",
        "frame",
        "variant",
        "weight",
        "method",
        *TERMS,
        "total",
        "max_joint_speed",
    ]
    with (args.output / "frames.csv").open("w") as stream, torch.inference_mode():
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for number, (record_id, (indices, population)) in enumerate(
            selection.items(), 1
        ):
            record = datasets.records[record_id]
            source = record.name.split("/")[0]
            weight = population / len(indices)
            for start in range(0, len(indices), args.batch_size):
                chosen = indices[start : start + args.batch_size]
                samples = dataset.__getitems__(chosen)
                batch = collator(samples)
                predictions = effect_predictions(model, batch)
                # Verify the optimized diagnostic forward against the actual model.
                if number == 1 and start == 0:
                    actual = model(**batch)
                    for name, expected in zip(
                        TARGETS,
                        (
                            "effect_delta_position",
                            "effect_rotation",
                            "effect_linear_velocity",
                            "effect_angular_velocity",
                        ),
                    ):
                        torch.testing.assert_close(
                            predictions[name], actual.predictions[expected]
                        )
                    value = component_errors(predictions, batch, coefficients)
                    valid = batch["effect_mask"].any(-1)
                    torch.testing.assert_close(
                        value[valid].sum(-1).mean(), actual.loss_components["effect"]
                    )
                methods = {
                    "model": predictions,
                    **motion_baselines(record, samples, batch),
                }
                rows = batch["variant_rows"].tolist()
                variant_ids = defaultdict(int)
                variants = []
                for row in rows:
                    variants.append(variant_ids[row])
                    variant_ids[row] += 1
                for method, prediction in methods.items():
                    errors = component_errors(prediction, batch, coefficients)
                    for variant_row in (
                        torch.nonzero(batch["effect_mask"].any(-1)).flatten().tolist()
                    ):
                        sample_row = rows[variant_row]
                        index = chosen[sample_row]
                        episode, frame, _ = dataset.index[index]
                        values = errors[variant_row].double()
                        variant = variants[variant_row]
                        row = dict(zip(TERMS, values.tolist()))
                        row.update(
                            record_id=record_id,
                            record=record.name,
                            source=source,
                            family=record.family,
                            sample=index,
                            episode=episode,
                            frame=frame,
                            variant=variant,
                            weight=weight,
                            method=method,
                            total=float(values.sum()),
                            max_joint_speed=float(
                                samples[sample_row]["velocities"].abs().max()
                            ),
                        )
                        writer.writerow(row)
            print(
                f"[{number}/{len(selection)}] {record.name}: {len(indices)} frames",
                flush=True,
            )
            # Bound retained Arrow mappings across records during a live training run.
            dataset.episodes._shards._tables = {}
            dataset.episodes._shards._columns = {}
    metrics = summarize_frames(args.output / "frames.csv")
    report = dict(
        checkpoint=str(args.checkpoint),
        config=str(args.config),
        seed=args.seed,
        frames_per_record=args.frames_per_record,
        records=len(selection),
        sampled_frames=sum(len(value[0]) for value in selection.values()),
        evaluation_frames=len(dataset),
        coefficients=coefficients,
        normalization=datasets.settings.target_normalization,
        spec_noise=datasets.settings.spec_noise,
        reduction="valid joints per variant, then valid variants per frame; inverse-probability weighted frames; variant subgroups weight variants",
        source_grouping="record name prefix before /; record IDs retain source/spec aliases",
        metrics=metrics,
    )
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    for group in ("record", "source", "family", "variant", "overall"):
        table = [row for row in metrics if row["group"] == group]
        if table:
            with (args.output / f"{group}.csv").open("w") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
    print(json.dumps([row for row in metrics if row["group"] == "overall"], indent=2))


if __name__ == "__main__":
    main()
