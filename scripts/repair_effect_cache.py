"""Repair selected PoC probe labels without reprocessing recorded-data sources.

Replays only represented MuJoCo/procedural sources with their original seeds,
checks that executed states are unchanged, then writes a separate Arrow cache.
Recorded labels, selected episode IDs, and split memberships are retained.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from model.dynamics import frame_velocities  # noqa: E402
from model.training.dataset import (  # noqa: E402
    _cache_key,
    joint_feature_config,
    load_data_config,
    load_source,
)
from model.training.episodes import _effect_targets  # noqa: E402
from model.training.frame_store import EpisodeWriter, ProcessedEpisodes, entry_complete  # noqa: E402


def replay_source(job: dict[str, Any]) -> str:
    """Replay a source deterministically and save only selected probe rollouts.

    Args:
        job (dict[str, Any]): Source config/base, raw cache path, original record
            names and raw metadata, selected raw IDs, and output work directory.

    Returns:
        str: Source name, after writing rollout files and a completion marker.

    Raises:
        ValueError: Replay changes a selected executed state or omits an episode.
        OSError: Original trajectories or new rollout files cannot be accessed.
    """
    torch.set_num_threads(1)
    source = job["source"]
    name = source["name"]
    folder = Path(job["work"])
    marker = folder / f"{name}.done"
    if marker.exists():
        return name
    by_record = defaultdict(list)
    for identity, metadata in enumerate(job["metadata"]):
        by_record[metadata["embodiment"]].append(identity)
    record_ids = {name: index for index, name in enumerate(job["record_names"])}
    records, trajectories = load_source(
        source,
        Path(job["base"]) if job["base"] else None,
        joint_feature_config(job["features"]),
        job["control_dt"],
    )
    selected = set(job["selected"])
    ordinal = defaultdict(int)
    written = []
    for trajectory in trajectories:
        record_name = records[trajectory.embodiment].name
        global_record = record_ids[record_name]
        position = ordinal[global_record]
        ordinal[global_record] += 1
        identity = by_record[global_record][position]
        if identity not in selected:
            continue
        original = torch.load(
            Path(job["raw"]) / f"trajectory-{identity:08d}.pt",
            weights_only=False,
            map_location="cpu",
        )
        for field in ("positions", "velocities", "base_orientation", "base_position"):
            before, after = getattr(original, field), getattr(trajectory, field)
            if before is not None:
                try:
                    torch.testing.assert_close(after, before, rtol=0, atol=1e-8)
                except AssertionError as exc:
                    raise ValueError(
                        f"Replay changed {name} episode {identity} {field}"
                    ) from exc
        if trajectory.probe_next_positions is None:
            raise ValueError(f"{name} does not provide simulator probe rollouts")
        temporary = folder / f".{identity:08d}.tmp"
        torch.save(trajectory, temporary)
        temporary.replace(folder / f"trajectory-{identity:08d}.pt")
        written.append(identity)
    expected = [
        identity
        for identity in selected
        if job["record_names"][job["metadata"][identity]["embodiment"]].split("/")[0]
        == name
    ]
    if set(written) != set(expected):
        raise ValueError(f"Replay did not cover every selected episode for {name}")
    marker.write_text(json.dumps({"episodes": written}))
    return name


def replace_probe_targets(
    record: Any, episode: dict[str, torch.Tensor], trajectory: Any
) -> None:
    """Replace probe dynamics/effect labels with one consistent motor rollout.

    Args:
        record (EmbodimentRecord): Original cached graph and physical spec.
        episode (dict[str, Tensor]): Writable processed episode; mutated in place.
        trajectory (Trajectory): Deterministic replay with next probe states.

    Returns:
        None: Updates probe-only labels; executed variant labels remain intact.
    """
    graph = record.graph
    q = trajectory.positions.double()
    poses = graph.forward_kinematics(q)
    rotation = trajectory.base_orientation.double()
    for variant in range(trajectory.probe_torques.shape[1]):
        relative = (
            rotation.transpose(-1, -2)
            @ trajectory.probe_next_base_orientation[:, variant]
        )
        shift = (
            rotation.transpose(-1, -2)
            @ (
                trajectory.probe_next_base_position[:, variant]
                - trajectory.base_position
            )[..., None]
        ).squeeze(-1)
        base = (
            relative,
            shift,
            trajectory.probe_next_base_linear_velocity[:, variant],
            trajectory.probe_next_base_angular_velocity[:, variant],
        )
        delta, orientation, linear, angular = _effect_targets(
            graph,
            poses,
            trajectory.probe_next_positions[:, variant],
            trajectory.probe_next_velocities[:, variant],
            base,
        )
        for name, value in (
            ("effect_delta_position", delta / graph.characteristic_length),
            ("effect_rotation", orientation),
            ("effect_linear_velocity", linear / graph.characteristic_length),
            ("effect_angular_velocity", angular),
            ("applied_torque", trajectory.probe_executed[:, variant]),
            ("required_torque", trajectory.probe_executed[:, variant]),
            ("acceleration", trajectory.probe_accelerations[:, variant]),
            ("base_acceleration", trajectory.probe_base_accelerations[:, variant]),
        ):
            episode[name][:, variant + 1] = value.to(episode[name])
        episode["effect_valid"][:, variant + 1] = trajectory.probe_next_valid[
            :, variant
        ]


def add_current_velocities(record: Any, episode: dict[str, torch.Tensor]) -> None:
    """Compute bounded chunks of causal current-state reference velocities.

    Args:
        record (EmbodimentRecord): Original cached graph and length scale.
        episode (dict[str, Tensor]): Writable frames including q, qd/base features.

    Returns:
        None: Adds current linear-over-length and angular velocity frame tensors.
    """
    linear_parts, angular_parts = [], []
    for start in range(0, len(episode["positions"]), 512):
        sl = slice(start, start + 512)
        base = episode["base_features"][sl].double()
        linear, angular = frame_velocities(
            record.graph,
            episode["positions"][sl].double(),
            episode["velocities"][sl].double(),
            base[:, 6:9] * record.graph.characteristic_length,
            base[:, 3:6],
        )
        linear_parts.append((linear / record.graph.characteristic_length).float())
        angular_parts.append(angular.float())
    episode["effect_current_linear_velocity"] = torch.cat(linear_parts)
    episode["effect_current_angular_velocity"] = torch.cat(angular_parts)


def main() -> None:
    """Replay selected simulated sources and atomically publish an independent cache.

    Returns:
        None: Writes work trajectories, resumable Arrow output, and provenance.

    Raises:
        ValueError: Config, replay, original provenance, or normalization is invalid.
        OSError: Inputs or output cannot be read or written.
        RuntimeError: A simulation worker fails.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config",
        type=Path,
        help="New training JSON referencing a prepared_cache data JSON",
    )
    parser.add_argument("--source-cache", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--replay-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    train = json.loads(args.config.read_text())
    config, base = load_data_config(train["data_config"])
    if (
        config.get("target_normalization") != "physics"
        or config.get("effect_targets_version") != 2
    ):
        raise ValueError(
            "Repair requires physics normalization and effect_targets_version=2"
        )
    output = Path(config["prepared_cache"])
    output.parent.mkdir(parents=True, exist_ok=True)
    work = output.with_name(output.name + ".rollouts")
    work.mkdir(exist_ok=True)
    fingerprint = _cache_key(
        {k: v for k, v in config.items() if k != "prepared_cache"}, base
    )
    identity = hashlib.sha256(
        (fingerprint + str(args.source_cache.resolve())).encode()
    ).hexdigest()
    if (work / "identity").exists() and (work / "identity").read_text() != identity:
        raise ValueError("Rollout work directory belongs to a different configuration")
    (work / "identity").write_text(identity)
    if entry_complete(output):
        existing = json.loads((output / "subset_manifest.json").read_text())
        if existing.get("effect_repair", {}).get("data_key") != fingerprint:
            raise ValueError(
                "Existing repaired cache belongs to a different data configuration"
            )
        print(f"Repaired cache is ready: {output}", flush=True)
        return
    store = ProcessedEpisodes(args.source_cache)
    records = store.records()
    manifest = json.loads((args.source_cache / "subset_manifest.json").read_text())
    raw = Path(manifest["original_cache"])
    metadata = json.loads((raw / "episodes.json").read_text())
    selected = [item["original_episode_id"] for item in store._meta_all["episodes"]]
    names = [record.name for record in records]
    represented = {names[metadata[i]["embodiment"]].split("/")[0] for i in selected}
    jobs = [
        dict(
            source=source,
            base=str(base) if base else None,
            features=config.get("joint_features"),
            control_dt=config.get("control_dt"),
            raw=str(raw),
            metadata=metadata,
            selected=selected,
            record_names=names,
            work=str(work),
        )
        for source in config["sources"]
        if source["type"] in ("mujoco", "procedural") and source["name"] in represented
    ]
    print(
        f"Replaying {len(jobs)} simulated sources; recorded sources are reused.",
        flush=True,
    )
    with ProcessPoolExecutor(
        max_workers=max(1, args.workers),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        futures = [pool.submit(replay_source, job) for job in jobs]
        for future in as_completed(futures):
            print(f"Replay verified: {future.result()}", flush=True)
    if args.replay_only:
        return
    partial = output.with_name(output.name + ".incomplete")
    if (partial / "checkpoint.json").exists():
        writer, _, completed = EpisodeWriter.resume(partial)
    else:
        writer, completed = EpisodeWriter(partial), 0
    simulated = {job["source"]["name"] for job in jobs}
    with torch.inference_mode():
        for index in range(completed, len(store)):
            record_id = store.embodiment(index)
            record = records[record_id]
            keys = {"positions", "velocities", "base_features", "applied_torque"}
            identity_number = selected[index]
            if record.name.split("/")[0] in simulated:
                keys.update(
                    (
                        "effect_delta_position",
                        "effect_rotation",
                        "effect_linear_velocity",
                        "effect_angular_velocity",
                        "effect_valid",
                        "required_torque",
                        "acceleration",
                        "base_acceleration",
                    )
                )
            episode = store.frames(index, 0, store.steps(index), sorted(keys))
            if record.name.split("/")[0] in simulated:
                trajectory = torch.load(
                    work / f"trajectory-{identity_number:08d}.pt",
                    weights_only=False,
                    map_location="cpu",
                )
                replace_probe_targets(record, episode, trajectory)
            add_current_velocities(record, episode)
            patch = {
                key: value
                for key, value in episode.items()
                if key not in ("positions", "velocities", "base_features")
            }
            patch["dt"] = torch.tensor(store.scalar(index, "dt"))
            writer.add(record_id, patch)
            writer.episodes[-1]["original_episode_id"] = identity_number
            if (index + 1) % 32 == 0:
                writer.checkpoint(records, index + 1)
                print(f"Repaired {index + 1}/{len(store)} episodes", flush=True)
            store._lazy.clear()
            store._shards._tables = {}
            store._shards._columns = {}
    writer.close(records)
    metadata_path = partial / "episodes.json"
    overlay = json.loads(metadata_path.read_text())
    overlay["base_cache"] = str(args.source_cache.resolve())
    metadata_path.write_text(json.dumps(overlay))
    manifest["processed_cache"] = str(output.resolve())
    manifest["effect_repair"] = dict(
        version=2,
        data_key=fingerprint,
        source_cache=str(args.source_cache.resolve()),
        storage="Column overlay; the original cache must remain available",
        changes="Full-period motor probe rollouts and causal current-state references",
    )
    for split in ("train", "eval"):
        if manifest[split] is not None:
            manifest[split]["source_cache"] = str(output.resolve())
    (partial / "subset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    os.rename(partial, output)
    print(f"Repaired cache is ready: {output}", flush=True)


if __name__ == "__main__":
    main()
