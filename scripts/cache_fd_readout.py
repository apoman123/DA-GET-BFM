"""Cache frozen FD features on original, disjoint training/validation splits.

Only existing prepared data is read. Each split stores pooled [N,D], phi [N,D],
prediction/target/scale [N,6], record/probe/episode/frame int64 [N], record_names
{int: str}, and head_state {str: Tensor}. Descriptor files hold causal [N,6]
command summaries. Labels are used for supervision/eligibility, never descriptors.
manifest.json pins the exact base weights, configuration, and raw split IDs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from model.fd_training import command_reference_index, command_summary  # noqa: E402
from model.pretraining import DaGetForPhysicsPretraining  # noqa: E402
from model.training import build_physics_datasets  # noqa: E402
from scripts.diagnose_fd_model import release_mappings, select_eligible_frames  # noqa: E402


def file_digest(path: Path) -> str:
    """Hash a local file without retaining its contents in memory.

    Args:
        path (Path): Existing readable file.

    Returns:
        str: SHA-256 hexadecimal digest.

    Raises:
        OSError: The file cannot be read.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def cache_split(
    model: DaGetForPhysicsPretraining,
    dataset: Any,
    collator: Any,
    output: Path,
    split: str,
    limit: int,
    seed: int,
    device: str,
    dense_sources: set[str] | None = None,
) -> dict[str, Any]:
    """Write one split's frozen features and the exact raw episode provenance.

    Args:
        model (DaGetForPhysicsPretraining): Uncalibrated model in evaluation mode.
        dataset (PhysicsTrajectoryDataset): Original grouped-variant split.
        collator (PhysicsDataCollator): Original normalization/spec-noise settings.
        output (Path): Existing destination directory; derived split files are replaced.
        split (str): train or eval, used in filenames and RNG seeding.
        limit (int): Maximum eligible states per record; zero means all.
        seed (int): Deterministic selection seed; training noise uses seed+1.
        device (str): cpu or cuda, already initialized with the requested memory cap.
        dense_sources (set[str] | None): Optional source names whose training
            records retain every eligible state instead of the per-record cap.

    Returns:
        dict[str, Any]: Sampled/eligible states, source populations, and original
        raw episode IDs. Writes split.pt and split_descriptors.pt atomically.

    Raises:
        ValueError: Data lacks grouped FD supervision or an eligible split.
        OSError: A prepared cache or derived feature file cannot be accessed.
    """
    selection = select_eligible_frames(
        dataset, collator.settings.measured_torque_weight, 0, seed
    )
    rng = random.Random(seed)
    if limit:
        selection = {
            rid: (
                sorted(rng.sample(indices, limit))
                if len(indices) > limit
                and dataset.records[rid].name.split("/")[0]
                not in (dense_sources or set())
                else indices,
                population,
            )
            for rid, (indices, population) in selection.items()
        }
    if not selection:
        raise ValueError(f"No eligible FD states in {split}")
    if split == "train":
        torch.manual_seed(seed + 1)
    torch.save(torch.get_rng_state(), output / f"{split}_collator_rng.pt")
    arrays = {
        key: []
        for key in (
            "pooled",
            "phi",
            "prediction",
            "target",
            "scale",
            "record",
            "probe",
            "episode",
            "frame",
        )
    }
    descriptors, names, populations = [], {}, {}
    column = command_reference_index(model.config.token_layout)
    with torch.inference_mode():
        for number, (rid, (indices, population)) in enumerate(
            selection.items(), 1
        ):
            record = dataset.records[rid]
            names[rid] = record.name
            source = record.name.split("/")[0]
            populations[source] = populations.get(source, 0) + population
            for start in range(0, len(indices), 8):
                chosen = indices[start : start + 8]
                batch = {
                    key: value.to(device) if torch.is_tensor(value) else value
                    for key, value in collator(
                        dataset.__getitems__(chosen)
                    ).items()
                }
                result = model(**batch, return_fd_features=True)
                pooled = result.predictions["fd_pooled_features"]
                rows = batch["variant_rows"]
                active = batch["joint_mask"][rows] & (
                    batch["actuator_features"][rows, :, 0] > 0
                )
                summary = command_summary(
                    batch["fd_torque"],
                    batch["input_values"][:, :, column][rows],
                    active,
                )
                valid = batch["fd_base_mask"].cpu()
                counters, variants = {}, []
                for row in rows.tolist():
                    variants.append(counters.get(row, 0))
                    counters[row] = variants[-1] + 1
                identities = [
                    dataset.index[chosen[row]] for row in rows.tolist()
                ]
                values = dict(
                    pooled=pooled,
                    phi=model.fd_base_head[:-1](pooled),
                    prediction=result.predictions["fd_base_acceleration"],
                    target=batch["fd_base_target"],
                    scale=batch["base_acceleration_scale"],
                    record=torch.full((len(rows),), rid),
                    probe=torch.tensor(variants),
                    episode=torch.tensor([entry[0] for entry in identities]),
                    frame=torch.tensor([entry[1] for entry in identities]),
                )
                for key, value in values.items():
                    arrays[key].append(value.detach().cpu()[valid].clone())
                descriptors.append(summary.cpu()[valid].clone())
            release_mappings(dataset.episodes)
            print(
                f"{split} {number}/{len(selection)} {record.name}", flush=True
            )
    payload = {key: torch.cat(values) for key, values in arrays.items()}
    payload["record_names"] = names
    payload["head_state"] = {
        key: value.detach().cpu().clone()
        for key, value in model.fd_base_head.state_dict().items()
    }
    for filename, value in (
        (f"{split}.pt", payload),
        (f"{split}_descriptors.pt", torch.cat(descriptors)),
    ):
        temporary = output / (filename + ".tmp")
        torch.save(value, temporary)
        temporary.replace(output / filename)
    episodes = {int(entry) for entry in payload["episode"].tolist()}
    return dict(
        sampled_states=sum(len(value[0]) for value in selection.values()),
        eligible_states=sum(value[1] for value in selection.values()),
        source_populations=populations,
        raw_episode_ids=sorted(
            dataset.episodes._meta(episode)["original_episode_id"]
            for episode in episodes
        ),
    )


def main() -> None:
    """Create reproducible frozen features while leaving live training untouched.

    Returns:
        None: Writes CPU tensor caches and a checkpoint/data provenance manifest.

    Raises:
        ValueError: Configuration lacks prepared/grouped data or uses calibrated weights.
        OSError: Inputs or output paths cannot be accessed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config", type=Path, help="Training JSON with existing prepared data"
    )
    parser.add_argument(
        "checkpoint",
        type=Path,
        help="Existing uncalibrated local model directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Derived feature-cache directory",
    )
    parser.add_argument(
        "--train-frames-per-record",
        type=int,
        default=64,
        help="Positive uniform train-state cap per record; default 64",
    )
    parser.add_argument(
        "--dense-source",
        action="append",
        default=["g1_ground"],
        help="Training source retaining all eligible states; repeatable; default g1_ground",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
        help="Inference device; default cuda",
    )
    parser.add_argument(
        "--gpu-fraction",
        type=float,
        default=0.08,
        help="CUDA allocator fraction in (0,1]; default .08",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Integer selection/noise seed; default 42",
    )
    args = parser.parse_args()
    if args.train_frames_per_record < 1 or not 0 < args.gpu_fraction <= 1:
        raise ValueError(
            "Positive frame count and GPU fraction in (0,1] are required"
        )
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    config = json.loads(args.config.read_text())
    if not json.loads(Path(config["data_config"]).read_text()).get(
        "prepared_cache"
    ):
        raise ValueError("Read-only diagnostics require prepared_cache")
    data = build_physics_datasets(
        config["data_config"],
        config.get("cache_dir"),
        workers=1,
        subset_config=config.get("subset_config"),
    )
    model = (
        DaGetForPhysicsPretraining.from_pretrained(
            args.checkpoint, local_files_only=True
        )
        .to(args.device)
        .eval()
    )
    if (
        model.config.fd_angular_calibration
        or model.config.head_type == "linear"
    ):
        raise ValueError(
            "Feature preparation requires an uncalibrated graph readout"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    details = {}
    for split, dataset, limit in (
        ("eval", data.eval, 0),
        ("train", data.train, args.train_frames_per_record),
    ):
        details[split] = cache_split(
            model,
            dataset,
            data.collator(),
            args.output,
            split,
            limit,
            args.seed,
            args.device,
            set(args.dense_source) if split == "train" else None,
        )
    if set(details["train"]["raw_episode_ids"]) & set(
        details["eval"]["raw_episode_ids"]
    ):
        raise ValueError("Training/evaluation episode provenance overlaps")
    manifest = dict(
        format="fd-readout-features-1",
        checkpoint=str(args.checkpoint.resolve()),
        weights_sha256=file_digest(args.checkpoint / "model.safetensors"),
        config=str(args.config.resolve()),
        config_sha256=file_digest(args.config),
        seed=args.seed,
        inference_batch_size=8,
        train_frames_per_record=args.train_frames_per_record,
        dense_sources=args.dense_source,
        splits=details,
    )
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
