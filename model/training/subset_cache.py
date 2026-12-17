"""Build an offline PoC cache after selecting raw episode metadata."""

from __future__ import annotations

import fcntl
import hashlib
import json
import multiprocessing
import pickle
import random
import shutil
import sys
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import torch

from model.training.dataset import (
    PARALLEL_MIN_FRAMES,
    SERIAL_THREADS,
    WORKER_THREADS,
    CollatorSettings,
    PhysicsDatasets,
    PhysicsTrajectoryDataset,
    _cache_key,
    _from_worker,
    _init_worker,
    _optional_float,
    _process_in_worker,
    _write_online_entry,
    default_preprocess_workers,
    joint_feature_config,
    load_data_config,
)
from model.training.episodes import finalize_acceleration_scales, process_episode
from model.training.frame_store import EpisodeWriter, ProcessedEpisodes, entry_complete
from model.training.online_store import OnlineEpisodes, online_entry_complete
from model.training.subsets import apply_episode_subset, load_subset_configuration


def _selected_results(
    raw: OnlineEpisodes,
    identities: list[int],
    workers: int,
) -> Iterator[tuple[int, dict[str, torch.Tensor]]]:
    """Compute only selected episodes with original options and proposal seeds.

    Args:
        raw (OnlineEpisodes): Complete raw-input cache in global episode order.
        identities (list[int]): Selected global episode IDs in desired write order.
        workers (int): Positive maximum CPU process count; one runs locally.

    Yields:
        tuple[int, dict[str, torch.Tensor]]: Original episode ID and physics data.
        Raw inputs and completed results are bounded by the process count.

    Raises:
        OSError: A selected raw trajectory cannot be read.
        ValueError: Selected physics inputs are invalid.
        RuntimeError: A preprocessing worker fails.
    """
    parallel = (
        workers > 1 and sum(raw.steps(i) for i in identities) >= PARALLEL_MIN_FRAMES
    )
    pool = (
        ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(WORKER_THREADS,),
        )
        if parallel
        else None
    )
    previous_threads = torch.get_num_threads()
    pending: deque = deque()
    try:
        if pool is None:
            torch.set_num_threads(min(previous_threads, SERIAL_THREADS))
        for identity in identities:
            metadata = raw._metadata[identity]
            trajectory = torch.load(
                raw.path / f"trajectory-{identity:08d}.pt",
                weights_only=False,
                map_location="cpu",
                mmap=True,
            )
            record = raw.records()[metadata["embodiment"]]
            if pool is None:
                with torch.no_grad():
                    yield (
                        identity,
                        process_episode(
                            record,
                            trajectory,
                            seed=metadata["seed"],
                            **metadata["options"],
                        ),
                    )
            else:
                payload = pickle.dumps(
                    (record, trajectory, metadata["options"], metadata["seed"]),
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
                pending.append((identity, pool.submit(_process_in_worker, payload)))
                if len(pending) >= workers:
                    number, future = pending.popleft()
                    yield number, _from_worker(future.result())
        while pending:
            number, future = pending.popleft()
            yield number, _from_worker(future.result())
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
        else:
            torch.set_num_threads(previous_threads)


def _load_entry(
    entry: Path, config: dict[str, Any], cache_dir: str | Path | None = None,
) -> PhysicsDatasets:
    """Open fixed subset partitions instead of randomly splitting them again.

    Args:
        entry (Path): Complete selected Arrow cache including subset_manifest.json.
        config (dict[str, Any]): Original data settings for histories and collation.
        cache_dir (str | Path | None): Optional current root for moved base
            caches; relative paths use the working directory.

    Returns:
        PhysicsDatasets: Original record IDs and fixed train/eval cache row views.

    Raises:
        OSError: Cache or provenance files cannot be read.
        ValueError: The manifest/cache layout is inconsistent.
    """
    report = json.loads((entry / "subset_manifest.json").read_text(encoding="utf-8"))
    store = ProcessedEpisodes(entry, cache_dir=cache_dir)
    records = store.records()
    history = int(config.get("history_size", 3))
    arguments = (
        history,
        bool(config.get("include_probe_variants", True)),
        bool(config.get("group_variants", False)),
    )
    train = PhysicsTrajectoryDataset(
        records, store.subset(report["train"]["cache_episode_ids"]), *arguments
    )
    evaluation = (
        PhysicsTrajectoryDataset(
            records, store.subset(report["eval"]["cache_episode_ids"]), *arguments
        )
        if report["eval"] is not None
        else None
    )
    return PhysicsDatasets(
        train,
        evaluation,
        records,
        history,
        joint_feature_config(config.get("joint_features")),
        CollatorSettings.from_config(config),
        {
            "sampling_alpha": _optional_float(config.get("sampling_alpha")),
            "sampling_group": str(config.get("sampling_group", "embodiment")),
        },
        report,
    )


def build_offline_subset(
    config_source: str | Path | dict,
    cache_dir: str | Path | None,
    rebuild: bool,
    workers: int | None,
    progress: bool,
    subset_config: str | Path | dict[str, Any],
) -> PhysicsDatasets:
    """Select whole raw episodes before creating an independent offline cache.

    Args:
        config_source (str | Path | dict): Original full data configuration.
        cache_dir (str | Path | None): Cache root override, or configuration default.
        rebuild (bool): Rebuild this derived subset only, retaining original caches.
        workers (int | None): Positive preprocessing workers, or the standard default.
        progress (bool): Print original/selected counts and selected-only progress.
        subset_config (str | Path | dict[str, Any]): Valid versioned PoC selection.

    Returns:
        PhysicsDatasets: Selected-only Arrow datasets with original partitions,
        episode seeds, static records, and a provenance manifest. Existing compact
        inputs are reused; cold input preparation visits all sources for metadata
        and raw trajectories, never for unselected physics statistics. data_rms
        normalization is fitted only on selected training episodes.

    Raises:
        ValueError: Selection, source data, or resumed checkpoint is inconsistent.
        OSError: Raw inputs, processed shards, locks, or manifests cannot be accessed.
        RuntimeError: A selected episode fails preprocessing.
    """
    selection = load_subset_configuration(subset_config)
    config, base = load_data_config(config_source)
    root = Path(cache_dir or config.get("cache_dir") or ".cache/physics_data")
    parent_key = _cache_key(config, base)
    digest = hashlib.sha256(
        json.dumps({"version": 1, "selection": selection}, sort_keys=True).encode()
    ).hexdigest()[:16]
    entry = root / f"subset-{parent_key}-{digest}"
    if entry_complete(entry) and not rebuild:
        if progress:
            print(
                f"Using selected-only offline cache: {entry}",
                file=sys.stderr,
                flush=True,
            )
        return _load_entry(entry, config)
    full = root / parent_key
    if (
        entry_complete(full)
        and not rebuild
        and config.get("target_normalization", "data_rms") == "physics"
    ):
        # Already-derived data needs no further preprocessing or copying.
        from model.training.dataset import build_physics_datasets

        data = build_physics_datasets(
            config_source, root, workers=workers, progress=progress
        )
        return apply_episode_subset(data, selection)[0]
    root.mkdir(parents=True, exist_ok=True)
    with (root / f"{entry.name}.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if entry_complete(entry) and not rebuild:
            return _load_entry(entry, config)
        raw_path = root / f"online-{parent_key}"
        if not online_entry_complete(raw_path):
            # RMS statistics are deferred until after selection. Keep this input
            # namespace separate from normal online RMS caches.
            if config.get("target_normalization", "data_rms") == "data_rms":
                raw_path = root / f"inputs-{parent_key}"
            with (root / f"{raw_path.name}.lock").open("a+b") as raw_lock:
                fcntl.flock(raw_lock, fcntl.LOCK_EX)
                if not online_entry_complete(raw_path):
                    if progress:
                        print(
                            "Preparing compact inputs for selection; physical labels are deferred.",
                            file=sys.stderr,
                            flush=True,
                        )
                    _write_online_entry(
                        raw_path,
                        {**config, "target_normalization": "physics"},
                        base,
                        joint_feature_config(config.get("joint_features")),
                        _optional_float(config.get("control_dt")),
                        progress,
                        False,
                    )
        raw = OnlineEpisodes(raw_path, 1)
        records = raw.records()
        order = list(range(len(raw)))
        random.Random(int(config.get("seed", 0))).shuffle(order)
        count = int(round(float(config.get("eval_fraction", 0.05)) * len(order)))
        if (
            count == 0
            and float(config.get("eval_fraction", 0.05)) > 0
            and len(order) > 1
        ):
            count = 1
        history = int(config.get("history_size", 3))
        args = (
            history,
            bool(config.get("include_probe_variants", True)),
            bool(config.get("group_variants", False)),
        )
        candidates = PhysicsDatasets(
            PhysicsTrajectoryDataset(records, raw.subset(order[count:]), *args),
            PhysicsTrajectoryDataset(records, raw.subset(order[:count]), *args)
            if count
            else None,
            records,
            history,
            joint_feature_config(config.get("joint_features")),
            CollatorSettings.from_config(config),
        )
        _, report = apply_episode_subset(candidates, selection)
        training_ids = set(report["train"]["global_episode_ids"])
        evaluation_ids = (
            set(report["eval"]["global_episode_ids"]) if report["eval"] else set()
        )
        chosen = sorted(training_ids | evaluation_ids)
        if not chosen:
            raise ValueError("subset selection produced no episodes")
        if progress:
            print(
                f"PoC offline physics: {len(chosen)}/{len(raw)} selected episodes; "
                f"skipping {len(raw) - len(chosen)} unselected episodes. Source coverage is retained.",
                file=sys.stderr,
                flush=True,
            )
        partial = entry.with_name(f"{entry.name}.incomplete")
        if rebuild and partial.exists():
            shutil.rmtree(partial)
        if entry_complete(partial):
            if entry.exists():
                shutil.rmtree(entry)
            partial.rename(entry)
            return _load_entry(entry, config)
        if (partial / "checkpoint.json").is_file():
            writer, records, completed = EpisodeWriter.resume(partial)
            statistics = torch.load(
                partial / f"subset-statistics-{completed:08d}.pt", weights_only=False
            )
            if [item.get("original_episode_id") for item in writer.episodes] != chosen[
                :completed
            ]:
                raise ValueError(
                    "subset checkpoint episode IDs do not match this selection"
                )
        else:
            writer = EpisodeWriter(partial)
            completed, statistics = 0, {}
        processes = (
            default_preprocess_workers() if workers is None else max(1, int(workers))
        )
        try:
            for number, (identity, episode) in enumerate(
                _selected_results(raw, chosen[completed:], processes),
                start=completed + 1,
            ):
                embodiment = raw.embodiment(identity)
                writer.add(embodiment, episode)
                writer.episodes[-1]["original_episode_id"] = identity
                if (
                    identity in training_ids
                    and config.get("target_normalization", "data_rms") == "data_rms"
                ):
                    sums = statistics.setdefault(embodiment, {})
                    for key, value in episode.items():
                        if key.startswith("_"):
                            sums[key] = (
                                sums[key] + value if key in sums else value.clone()
                            )
                if number % 16 == 0 or number == len(chosen):
                    state = partial / f"subset-statistics-{number:08d}.pt"
                    temporary = state.with_suffix(".tmp")
                    torch.save(statistics, temporary)
                    temporary.replace(state)
                    writer.checkpoint(records, number)
                    if progress:
                        print(
                            f"PoC offline physics: {number}/{len(chosen)} selected episodes ready",
                            file=sys.stderr,
                            flush=True,
                        )
        finally:
            writer._close_shard()
        if config.get("target_normalization", "data_rms") == "data_rms":
            finalize_acceleration_scales(records, list(statistics.items()))
        positions = {identity: position for position, identity in enumerate(chosen)}
        for split in ("train", "eval"):
            if report[split] is not None:
                report[split]["cache_episode_ids"] = [
                    positions[i] for i in report[split]["global_episode_ids"]
                ]
                report[split]["source_cache"] = str(entry)
                report[split]["episode_id_scope"] = "original_cache"
        report.update(
            original_cache=str(raw_path),
            processed_cache=str(entry),
            preprocessing="selected_episodes_only",
            normalization_statistics="selected_training_only"
            if config.get("target_normalization", "data_rms") == "data_rms"
            else "physics_units",
        )
        (partial / "subset_manifest.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        writer.close(records)
        if entry.exists():
            shutil.rmtree(entry)
        partial.rename(entry)
        return _load_entry(entry, config)
