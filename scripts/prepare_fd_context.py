"""Add causal FD context as a small overlay on a verified effect-v2 PoC cache.

Only selected raw trajectories are opened. Existing observations, labels,
episode order, and train/eval membership remain in the read-only base cache.
Legacy replay friction is marked unknown rather than guessed from its range.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from model.fd_context import observed_fd_context  # noqa: E402
from model.training.dataset import _cache_key, load_data_config  # noqa: E402
from model.training.frame_store import EpisodeWriter, ProcessedEpisodes, entry_complete  # noqa: E402
from model.training.ground_sim import ContactGeometry  # noqa: E402


def main() -> None:
    """Publish a resumable context overlay over exactly the original PoC episodes.

    Returns:
        None: Writes changed columns and a manifest with observed-field coverage.

    Raises:
        ValueError: Config, source cache, or context provenance is incompatible.
        OSError: Input trajectories or output files cannot be accessed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config", type=Path, help="Training JSON for the context-enabled profile"
    )
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train = json.loads(args.config.read_text())
    config, base = load_data_config(train["data_config"])
    if not config.get("fd_context") or train.get("fd_context_mode") != "observed":
        raise ValueError("Profile must enable fd_context and fd_context_mode=observed")
    output = Path(config["prepared_cache"])
    fingerprint = _cache_key(
        {k: v for k, v in config.items() if k != "prepared_cache"}, base
    )
    if entry_complete(output):
        manifest = json.loads((output / "subset_manifest.json").read_text())
        if manifest.get("effect_repair", {}).get("data_key") != fingerprint:
            raise ValueError("Prepared context cache fingerprint differs")
        print(f"FD context cache ready: {output}", flush=True)
        return
    store = ProcessedEpisodes(args.source_cache)
    records = store.records()
    manifest = json.loads((args.source_cache / "subset_manifest.json").read_text())
    if not manifest.get("effect_repair"):
        raise ValueError("Source must be the verified effect-v2 selected cache")
    raw = Path(manifest["original_cache"])
    sources = {source["name"]: source for source in config["sources"]}
    partial = output.with_name(output.name + ".incomplete")
    if (partial / "checkpoint.json").exists():
        writer, _, completed = EpisodeWriter.resume(partial)
        coverage = json.loads(
            (partial / f"context-coverage-{completed:08d}.json").read_text()
        )
        if coverage["episodes"] != completed:
            raise ValueError(
                "Context checkpoint coverage does not match completed episodes"
            )
    else:
        writer, completed = EpisodeWriter(partial), 0
        coverage = dict(
            episodes=0,
            frames=0,
            wrench_known_frames=0,
            geometry_known_frames=0,
            contact_known_frames=0,
            friction_known_frames=0,
        )
    with torch.inference_mode():
        for index in range(completed, len(store)):
            identity = store._meta(index)["original_episode_id"]
            rid = store.embodiment(index)
            record = records[rid]
            source = sources[record.name.split("/")[0]]
            path = args.rollouts / f"trajectory-{identity:08d}.pt"
            replayed = path.is_file()
            if not replayed:
                path = raw / f"trajectory-{identity:08d}.pt"
            trajectory = torch.load(
                path, weights_only=False, map_location="cpu", mmap=True
            )
            if len(trajectory.positions) != store.steps(index):
                raise ValueError(
                    f"Raw episode {identity} length differs from selected cache"
                )
            if replayed and getattr(trajectory, "fd_ground_geometry", None) is None:
                # Geometry is fixed by the source/generated robot. Per-episode
                # randomized friction was not saved in old replay files.
                geometry = source.get(
                    "contact_geometry",
                    record.metadata.get("env", {}).get("contact_geometry", {}),
                )
                trajectory.fd_ground_geometry = {
                    **asdict(ContactGeometry(**geometry)),
                    "normal_world": [0.0, 0.0, 1.0],
                    "plane_offset": 0.0,
                }
                trajectory.fd_ground_friction = None
            observed = observed_fd_context(record, trajectory)
            frames = store.steps(index)
            patch = store.frames(index, 0, frames, ["applied_torque"])
            patch["dt"] = torch.tensor(store.scalar(index, "dt"))
            contact = observed["fd_contact_context"]
            known_geometry = (contact[..., 16] > 0).any(-1)
            known_contact = (contact[..., 3] > 0).any(-1)
            known_friction = (contact[..., 5] > 0).any(-1)
            known_wrench = observed["fd_external_wrench_known"]
            if known_geometry.any() or known_contact.any() or known_wrench.any():
                patch.update(observed)
            writer.add(rid, patch)
            writer.episodes[-1]["original_episode_id"] = identity
            coverage["episodes"] = index + 1
            coverage["frames"] += frames
            for name, values in (
                ("geometry", known_geometry),
                ("contact", known_contact),
                ("friction", known_friction),
                ("wrench", known_wrench),
            ):
                coverage[f"{name}_known_frames"] += int(values.sum())
            if (index + 1) % 64 == 0:
                (partial / f"context-coverage-{index + 1:08d}.json").write_text(
                    json.dumps(coverage)
                )
                writer.checkpoint(records, index + 1)
                print(f"FD context {index + 1}/{len(store)} episodes", flush=True)
            store._shards._tables = {}
            store._shards._columns = {}
            if store._base is not None:
                store._base._shards._tables = {}
                store._base._shards._columns = {}
    writer.close(records)
    path = partial / "episodes.json"
    metadata = json.loads(path.read_text())
    metadata["base_cache"] = str(args.source_cache.resolve())
    path.write_text(json.dumps(metadata))
    manifest["processed_cache"] = str(output.resolve())
    manifest["effect_repair"] = dict(manifest["effect_repair"], data_key=fingerprint)
    manifest["fd_context"] = dict(
        version=1,
        source_cache=str(args.source_cache.resolve()),
        coverage=coverage,
        legacy_friction="unknown",
        fields="Observed current wrench and contact context; no acceleration/next-state targets",
    )
    for split in ("train", "eval"):
        if manifest[split] is not None:
            manifest[split]["source_cache"] = str(output.resolve())
    (partial / "subset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (partial / "context-coverage.json").write_text(
        json.dumps(coverage, indent=2) + "\n"
    )
    os.rename(partial, output)
    print(f"FD context cache ready: {output}", flush=True)


if __name__ == "__main__":
    main()
