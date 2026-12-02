"""Compare checkpoint and zero FD errors on identical held-out action variants.

Evaluates base angular acceleration using the original six-component loss
denominator. Reports source-by-executed/probe groups, physical RMSE, eligible
coverage, and exact sampled frame IDs. CPU inference does not alter live training.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from model.pretraining import DaGetForPhysicsPretraining  # noqa: E402
from model.training import build_physics_datasets  # noqa: E402


def release_mappings(store: Any) -> None:
    """Release diagnostic-owned Arrow column mappings across overlay layers.

    Args:
        store (Any): ProcessedEpisodes view or compatible in-memory test store.

    Returns:
        None: Clears only this process's cached mappings; disk data is unchanged.
    """
    while store is not None:
        shards = getattr(store, "_shards", None)
        if shards is not None:
            shards._tables.clear()
            shards._columns.clear()
        store = getattr(store, "_base", None)


def select_eligible_frames(
    dataset: Any,
    measured_weight: float,
    limit: int = 0,
    seed: int = 42,
) -> dict[int, tuple[list[int], int]]:
    """Select validation states with at least one eligible base-acceleration label.

    Args:
        dataset (Any): Grouped-variant PhysicsTrajectoryDataset validation view.
        measured_weight (float): Nonnegative measured-torque confidence weight.
        limit (int): Maximum frames per record; zero selects the full population.
        seed (int): Seed for uniform sampling without replacement within records.

    Returns:
        dict[int, tuple[list[int], int]]: Record ID to sorted dataset indices and
        eligible frame population, for inverse inclusion-probability weighting.

    Raises:
        ValueError: Variants are not grouped or the limit/weight is invalid.
        OSError: An existing validation cache cannot be read.
    """
    if not dataset.group_variants or limit < 0 or measured_weight < 0:
        raise ValueError(
            "Require grouped variants and nonnegative limit/weight"
        )
    by_record: dict[int, list[int]] = defaultdict(list)
    store = dataset.episodes
    for episode in range(len(store)):
        frames = store.frames(
            episode,
            0,
            store.steps(episode),
            ["torque_source", "base_acceleration_known"],
        )
        sources = frames["torque_source"]
        eligible = (sources == 2) | ((sources == 1) & (measured_weight > 0))
        eligible &= frames["base_acceleration_known"].bool()
        start = int(dataset.index.starts[episode])
        by_record[store.embodiment(episode)].extend(
            start + int(frame) for frame in eligible.any(-1).nonzero().flatten()
        )
        release_mappings(store)
    rng = random.Random(seed)
    return {
        record: (
            sorted(rng.sample(indices, limit))
            if limit and len(indices) > limit
            else indices,
            len(indices),
        )
        for record, indices in sorted(by_record.items())
        if indices
    }


def angular_errors(
    prediction: torch.Tensor,
    batch: dict[str, torch.Tensor],
    coefficient: float,
) -> dict[str, torch.Tensor]:
    """Compute paired normalized losses and physical angular MSE per variant.

    Args:
        prediction (Tensor): Normalized FD base prediction [V, 6], linear first.
        batch (dict[str, Tensor]): fd_base_target [V, 6], fd_base_mask [V], and
            positive base_acceleration_scale [V, 6], in the model's units.
        coefficient (float): Nonnegative lambda_base_acceleration coefficient.

    Returns:
        dict[str, Tensor]: Four float64 [V] vectors: model_loss and zero_loss
        divide three angular squared errors by six and apply coefficient;
        model_physical_mse and zero_physical_mse average three physical components
        in (rad/s²)². Ineligible rows are zero and must be excluded from counts.

    Raises:
        ValueError: Shapes/scales/coefficient are invalid or eligible data is not finite.
    """
    target = batch["fd_base_target"].double()
    scale = batch["base_acceleration_scale"].double()
    valid = batch["fd_base_mask"].bool()
    if (
        target.ndim != 2
        or prediction.shape != target.shape
        or scale.shape != target.shape
        or target.shape[-1] != 6
    ):
        raise ValueError(
            "Base prediction, target, and scale must have shape [V, 6]"
        )
    if (
        valid.shape != target.shape[:1]
        or not math.isfinite(coefficient)
        or coefficient < 0
    ):
        raise ValueError("Invalid base mask or base coefficient")
    if (
        not torch.isfinite(target[valid]).all()
        or not torch.isfinite(prediction[valid]).all()
    ):
        raise ValueError("Nonfinite eligible base prediction or target")
    if not torch.isfinite(scale[valid]).all() or not (scale[valid] > 0).all():
        raise ValueError(
            "Eligible acceleration scales must be positive and finite"
        )
    error = torch.where(valid[:, None], prediction.double() - target, 0)[:, 3:]
    zero = torch.where(valid[:, None], target, 0)[:, 3:]
    physical_scale = torch.where(valid[:, None], scale, 1)[:, 3:]
    return {
        "model_loss": coefficient * error.square().sum(-1) / 6,
        "zero_loss": coefficient * zero.square().sum(-1) / 6,
        "model_physical_mse": (error * physical_scale).square().mean(-1),
        "zero_physical_mse": (zero * physical_scale).square().mean(-1),
    }


def summarize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate paired errors by source/record and executed/probe/all variants.

    Args:
        rows (list[dict[str, Any]]): Eligible per-variant records containing source,
            record, sample, variant_kind, positive weight, and angular_errors fields.

    Returns:
        list[dict[str, Any]]: Weighted eligible-variant means, model/zero ratios,
        relative improvement, physical component RMSE, sample counts, and angular
        error contribution fractions. A zero baseline yields a null ratio.

    Raises:
        ValueError: A weight is nonpositive/nonfinite or an error is invalid.
    """
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    fields = (
        "model_loss",
        "zero_loss",
        "model_physical_mse",
        "zero_physical_mse",
    )
    for row in rows:
        if not math.isfinite(row["weight"]) or row["weight"] <= 0:
            raise ValueError("Inclusion weights must be positive and finite")
        if any(
            not math.isfinite(row[name]) or row[name] < 0 for name in fields
        ):
            raise ValueError("Squared errors must be nonnegative and finite")
        for group, label in (
            ("source", row["source"]),
            ("record", row["record"]),
            ("overall", "all"),
        ):
            for variant in (row["variant_kind"], "all"):
                groups[group, label, variant].append(row)
    grand_error = sum(row["weight"] * row["model_loss"] for row in rows)
    output = []
    for (group, label, variant), members in sorted(groups.items()):
        weight = sum(row["weight"] for row in members)
        means = {
            name: sum(row["weight"] * row[name] for row in members) / weight
            for name in fields
        }
        ratio = (
            means["model_loss"] / means["zero_loss"]
            if means["zero_loss"] > 0
            else None
        )
        output.append(
            dict(
                group=group,
                label=label,
                variant=variant,
                sampled_frames=len({row["sample"] for row in members}),
                sampled_variants=len(members),
                estimated_variants=weight,
                model_loss=means["model_loss"],
                zero_loss=means["zero_loss"],
                model_to_zero_ratio=ratio,
                improvement_fraction=None if ratio is None else 1 - ratio,
                model_rmse_rad_s2=math.sqrt(means["model_physical_mse"]),
                zero_rmse_rad_s2=math.sqrt(means["zero_physical_mse"]),
                model_error_share=(
                    means["model_loss"] * weight / grand_error
                    if grand_error > 0
                    else 0.0
                ),
            )
        )
    return output


def wait_for_checkpoint(path: Path, seconds: int) -> None:
    """Wait for a Trainer snapshot to finish without contacting the training process.

    Args:
        path (Path): Exact checkpoint directory expected to be written by Trainer.
        seconds (int): Maximum nonnegative wait; zero checks immediately.

    Returns:
        None: Existing config, trainer state, and local weights have stable file
        signatures over two checks. No files in the training run are modified.

    Raises:
        TimeoutError: A stable snapshot is unavailable before the deadline.
    """
    deadline = time.monotonic() + seconds
    previous = None
    while True:
        model = next(
            (
                path / name
                for name in ("model.safetensors", "pytorch_model.bin")
                if (path / name).is_file()
            ),
            None,
        )
        files = [path / "config.json", path / "trainer_state.json"]
        if model is not None and all(
            file.is_file() and file.stat().st_size > 0 for file in files
        ):
            try:
                state = json.loads(files[1].read_text())
                json.loads(files[0].read_text())
                signature = tuple(
                    (file.stat().st_size, file.stat().st_mtime_ns)
                    for file in [*files, model]
                )
                if isinstance(state.get("global_step"), int) and (
                    signature == previous or seconds == 0
                ):
                    return
                previous = signature
            except (OSError, ValueError):
                previous = None
        if time.monotonic() >= deadline:
            raise TimeoutError(f"No completed training checkpoint at {path}")
        time.sleep(min(10, max(0, deadline - time.monotonic())))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a nonempty rectangular diagnostic table as UTF-8 CSV.

    Args:
        path (Path): Output file inside the requested report directory.
        rows (list[dict[str, Any]]): Nonempty rows sharing the first row's fields.

    Returns:
        None: Creates or replaces the CSV; input rows are unchanged.

    Raises:
        ValueError: Rows are empty or do not share a schema.
        OSError: The destination cannot be written.
    """
    if not rows:
        raise ValueError("Cannot write an empty diagnostic table")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Evaluate a fixed checkpoint on paired held-out FD angular targets.

    Returns:
        None: Writes selection.json, frames.csv, source.csv, record.csv, summary.json,
        and top_errors.csv under --output. Uses CPU and a fixed local random seed.

    Raises:
        ValueError: Inputs, cache, checkpoint modes, or metric contracts do not match.
        TimeoutError: The requested checkpoint is not saved within --wait-seconds.
        OSError: Cache/checkpoint data or report destinations cannot be accessed.
        AssertionError: Model loss differs from independently computed angular loss.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config", type=Path, help="Existing training JSON with a prepared cache"
    )
    parser.add_argument(
        "checkpoint", type=Path, help="Exact local Trainer checkpoint directory"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Report directory; matching diagnostic filenames are replaced",
    )
    parser.add_argument(
        "--frames-per-record",
        type=int,
        default=0,
        help="0 evaluates all eligible validation frames",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Positive states per CPU inference batch; default 8",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=2,
        help="Positive PyTorch CPU thread count; default 2",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Integer selection/noise seed; default 42",
    )
    parser.add_argument(
        "--collator-rng-state",
        type=Path,
        help="Optional CPU RNG tensor saved by cache_fd_readout.py for identical input noise; use its batch size",
    )
    parser.add_argument(
        "--wait-seconds",
        type=int,
        default=0,
        help="Nonnegative checkpoint wait in seconds; default 0 checks immediately",
    )
    args = parser.parse_args()
    if (
        min(args.batch_size, args.threads) < 1
        or min(args.frames_per_record, args.wait_seconds) < 0
    ):
        raise ValueError(
            "Require positive batch/thread counts and nonnegative frame limit/wait"
        )
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    config = json.loads(args.config.read_text())
    data_config = json.loads(Path(config["data_config"]).read_text())
    if not data_config.get("prepared_cache"):
        raise ValueError(
            "Use an existing prepared_cache; diagnostics must not generate training data"
        )
    data = build_physics_datasets(
        config["data_config"],
        config.get("cache_dir"),
        workers=1,
        online_preprocessing=False,
        subset_config=config.get("subset_config"),
    )
    dataset = data.eval
    if dataset is None:
        raise ValueError("No held-out evaluation split")
    selection = select_eligible_frames(
        dataset,
        data.settings.measured_torque_weight,
        args.frames_per_record,
        args.seed,
    )
    if not selection:
        raise ValueError(
            "No validation frames have eligible base-acceleration supervision"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    selection_report = dict(
        config=str(args.config),
        checkpoint=str(args.checkpoint),
        seed=args.seed,
        evaluation_frames=len(dataset),
        eligible_frames=sum(population for _, population in selection.values()),
        sampled_frames=sum(len(indices) for indices, _ in selection.values()),
        records=[
            dict(
                record_id=record,
                record=data.records[record].name,
                eligible_frames=population,
                indices=indices,
            )
            for record, (indices, population) in selection.items()
        ],
    )
    (args.output / "selection.json").write_text(
        json.dumps(selection_report, indent=2) + "\n"
    )
    print(
        f"Selected {selection_report['sampled_frames']} of {selection_report['eligible_frames']} eligible validation frames; waiting for {args.checkpoint}",
        flush=True,
    )
    wait_for_checkpoint(args.checkpoint, args.wait_seconds)
    model = (
        DaGetForPhysicsPretraining.from_pretrained(
            args.checkpoint, local_files_only=True
        )
        .cpu()
        .eval()
    )
    if model.config.fd_context_mode != config.get("fd_context_mode", "none"):
        raise ValueError(
            "Checkpoint FD context mode differs from requested run"
        )
    if model.config.encoder["input_size"] != data.token_size:
        raise ValueError("Checkpoint token width differs from validation data")
    for field in (
        "target_normalization",
        "dimensionless_inputs",
        "history_size",
        "control_dt",
    ):
        if model.config.token_layout.get(field) != data.token_layout().get(
            field
        ):
            raise ValueError(f"Checkpoint token layout differs in {field}")
    coefficient = model.config.lambda_base_acceleration
    collator = data.collator(model.config.fd_statistics or None)
    if args.collator_rng_state is not None:
        torch.set_rng_state(
            torch.load(
                args.collator_rng_state, weights_only=True, map_location="cpu"
            )
        )
    rows = []
    maximum_reduction_difference = 0.0
    started = time.monotonic()
    with torch.inference_mode():
        for number, (record_id, (indices, population)) in enumerate(
            selection.items(), 1
        ):
            record = data.records[record_id]
            for start in range(0, len(indices), args.batch_size):
                chosen = indices[start : start + args.batch_size]
                samples = dataset.__getitems__(chosen)
                batch = collator(samples)
                output = model(**batch)
                errors = angular_errors(
                    output.predictions["fd_base_acceleration"],
                    batch,
                    coefficient,
                )
                if "fd_uncalibrated_base_acceleration" in output.predictions:
                    before = angular_errors(
                        output.predictions["fd_uncalibrated_base_acceleration"],
                        batch,
                        coefficient,
                    )
                    errors["before_model_loss"] = before["model_loss"]
                    errors["before_model_physical_mse"] = before[
                        "model_physical_mse"
                    ]
                valid = batch["fd_base_mask"].bool()
                expected = errors["model_loss"][valid].mean()
                if "fd_base_angular" in output.loss_components:
                    actual = output.loss_components["fd_base_angular"].double()
                    torch.testing.assert_close(
                        expected, actual, rtol=2e-5, atol=1e-5
                    )
                    maximum_reduction_difference = max(
                        maximum_reduction_difference,
                        float((expected - actual).abs()),
                    )
                else:
                    raise ValueError(
                        "Checkpoint must emit FD base-angular diagnostics"
                    )
                variant_ids: dict[int, int] = defaultdict(int)
                for variant_row, sample_row in enumerate(
                    batch["variant_rows"].tolist()
                ):
                    variant = variant_ids[sample_row]
                    variant_ids[sample_row] += 1
                    if not bool(valid[variant_row]):
                        continue
                    index = chosen[sample_row]
                    episode, frame, _ = dataset.index[index]
                    metadata = dataset.episodes._meta(episode)
                    rows.append(
                        dict(
                            record_id=record_id,
                            record=record.name,
                            source=record.name.split("/")[0],
                            family=record.family,
                            sample=index,
                            episode=episode,
                            original_episode_id=metadata.get(
                                "original_episode_id"
                            ),
                            frame=frame,
                            variant=variant,
                            variant_kind="executed"
                            if variant == 0
                            else "probe",
                            weight=population / len(indices),
                            **{
                                name: float(value[variant_row])
                                for name, value in errors.items()
                            },
                        )
                    )
            release_mappings(dataset.episodes)
            print(
                f"[{number}/{len(selection)}] {record.name}: {len(indices)} frames; {time.monotonic() - started:.1f}s",
                flush=True,
            )
    metrics = summarize_rows(rows)
    uncalibrated_metrics = None
    if rows and "before_model_loss" in rows[0]:
        uncalibrated_metrics = summarize_rows(
            [
                {
                    **row,
                    "model_loss": row["before_model_loss"],
                    "model_physical_mse": row["before_model_physical_mse"],
                }
                for row in rows
            ]
        )
    state = json.loads((args.checkpoint / "trainer_state.json").read_text())
    weights = next(
        args.checkpoint / name
        for name in ("model.safetensors", "pytorch_model.bin")
        if (args.checkpoint / name).is_file()
    )
    hasher = hashlib.sha256()
    with weights.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    report = dict(
        protocol="Paired checkpoint/zero predictions on identical held-out eligible base-acceleration variants",
        checkpoint=str(args.checkpoint),
        checkpoint_step=state["global_step"],
        weights_sha256=digest,
        seed=args.seed,
        collator_rng_state=str(args.collator_rng_state)
        if args.collator_rng_state
        else None,
        collator_rng_sha256=hashlib.sha256(
            args.collator_rng_state.read_bytes()
        ).hexdigest()
        if args.collator_rng_state
        else None,
        batch_size=args.batch_size,
        device="cpu",
        dtype="float32",
        evaluation_frames=len(dataset),
        eligible_frames=selection_report["eligible_frames"],
        sampled_frames=selection_report["sampled_frames"],
        sampled_variants=len(rows),
        complete_eligible_population=args.frames_per_record == 0,
        normalization=data.settings.target_normalization,
        spec_noise=data.settings.spec_noise,
        base_coefficient=coefficient,
        maximum_reduction_difference=maximum_reduction_difference,
        elapsed_seconds=time.monotonic() - started,
        reduction="lambda_base * sum of 3 normalized angular squared errors / 6; weighted mean over eligible variants, not means of original Trainer batches",
        ratio_definition="group model error sum / same-group zero error sum; lower is better; 1 means equal to zero prediction",
        limitations=[
            "One fixed checkpoint; does not establish an improvement caused by FD context without a matched no-context checkpoint.",
            "Specification noise retained as in the current collator; physics token masking disabled by model.eval().",
            "Availability of context fields does not establish that all contact-solver state is observable.",
        ],
        metrics=metrics,
        uncalibrated_metrics=uncalibrated_metrics,
    )
    write_csv(args.output / "frames.csv", rows)
    write_csv(
        args.output / "source.csv",
        [row for row in metrics if row["group"] == "source"],
    )
    write_csv(
        args.output / "record.csv",
        [row for row in metrics if row["group"] == "record"],
    )
    write_csv(
        args.output / "top_errors.csv",
        sorted(
            rows,
            key=lambda row: row["model_loss"] * row["weight"],
            reverse=True,
        )[:100],
    )
    (args.output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            [row for row in metrics if row["group"] in ("source", "overall")],
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
