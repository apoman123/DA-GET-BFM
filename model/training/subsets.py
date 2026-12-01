"""Select reproducible whole-episode PoC views without rebuilding physics caches."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from model.training.dataset import PhysicsDatasets, PhysicsTrajectoryDataset
from model.training.frame_store import MemoryEpisodes


@dataclass(frozen=True)
class EpisodeSubsetLimits:
    """Bound trajectory redundancy while retaining each represented embodiment.

    Attributes:
        max_frames_per_embodiment (int | None): Optional positive soft frame
            budget. A final complete episode may exceed it; no episode is sliced.
        max_episodes_per_embodiment (int | None): Optional positive episode cap.
    """

    max_frames_per_embodiment: int | None = None
    max_episodes_per_embodiment: int | None = None

    def __post_init__(self) -> None:
        """Reject limits that could silently remove an entire embodiment.

        Returns:
            None: Validates both optional limits without reading dataset tensors.

        Raises:
            ValueError: A limit is not a positive integer or None.
        """
        for name in ("max_frames_per_embodiment", "max_episodes_per_embodiment"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer or null")

    @classmethod
    def parse(cls, values: Mapping[str, Any]) -> EpisodeSubsetLimits:
        """Validate one split's optional metadata-only episode limits.

        Args:
            values (Mapping[str, Any]): A train/eval JSON object with only the
                two documented fields; None leaves that limit unbounded.

        Returns:
            EpisodeSubsetLimits: Validated immutable limits.

        Raises:
            ValueError: A key is unknown or a limit is not a positive integer.
        """
        fields = {"max_frames_per_embodiment", "max_episodes_per_embodiment"}
        if not isinstance(values, Mapping) or set(values) - fields:
            raise ValueError(
                "subset limits must contain only documented frame/episode limits"
            )
        for key, value in values.items():
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise ValueError(f"{key} must be a positive integer or null")
        return cls(**values)


def select_episodes(
    dataset: PhysicsTrajectoryDataset,
    limits: EpisodeSubsetLimits,
    seed: int,
) -> tuple[PhysicsTrajectoryDataset, dict[str, Any]]:
    """Select complete episodes independently inside each existing split.

    Args:
        dataset (PhysicsTrajectoryDataset): Original train or evaluation dataset.
        limits (EpisodeSubsetLimits): Optional per-record frame/episode budgets.
        seed (int): Fixed nonnegative subset seed, independent of model seeds.

    Returns:
        tuple[PhysicsTrajectoryDataset, dict[str, Any]]: Cache-sharing subset and
        audit metadata, including global episode IDs, per-record coverage, and
        frame/sample counts. Keeps every record with nonempty candidate episodes.
        Preserves original relative episode order after deterministic selection.
        Existing train/eval membership is never changed and frame tensors are
        never loaded from online or Arrow stores by this function.

    Raises:
        ValueError: seed is not a nonnegative integer.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("subset seed must be a nonnegative integer")
    store = dataset.episodes
    groups: dict[int, list[int]] = defaultdict(list)
    for episode in range(len(store)):
        if store.steps(episode) > 0:
            groups[store.embodiment(episode)].append(episode)
    selected = []
    coverage = []
    for embodiment, episodes in sorted(groups.items()):
        candidates = list(episodes)
        random.Random(seed + embodiment * 1_000_003).shuffle(candidates)
        kept = []
        frames = 0
        for episode in candidates:
            if (
                limits.max_episodes_per_embodiment is not None
                and len(kept) >= limits.max_episodes_per_embodiment
            ):
                break
            if (
                limits.max_frames_per_embodiment is not None
                and frames >= limits.max_frames_per_embodiment
            ):
                break
            kept.append(episode)
            frames += store.steps(episode)
        selected.extend(kept)
        record = dataset.records[embodiment]
        coverage.append(
            {
                "record_id": embodiment,
                "name": record.name,
                "family": record.family,
                "candidate_episodes": len(episodes),
                "selected_episodes": len(kept),
                "selected_frames": frames,
            }
        )
    selected.sort()
    episodes = (
        MemoryEpisodes([store[index] for index in selected])
        if isinstance(store, MemoryEpisodes)
        else store.subset(selected)
    )
    view = PhysicsTrajectoryDataset(
        dataset.records,
        episodes,
        dataset.history_size,
        dataset.include_probes,
        dataset.group_variants,
    )
    report = {
        "candidate_episodes": len(store),
        "selected_episodes": len(selected),
        "candidate_frames": int(dataset.index.steps.sum()),
        "selected_frames": int(view.index.steps.sum()),
        "candidate_samples": len(dataset),
        "selected_samples": len(view),
        "source_cache": str(store.path) if hasattr(store, "path") else None,
        "represented_records_before": len(groups),
        "represented_records_after": len(coverage),
        "coverage_preserved": all(row["selected_episodes"] > 0 for row in coverage),
        "global_episode_ids": [
            int(store.ids[index]) if hasattr(store, "ids") else index
            for index in selected
        ],
        "episode_id_scope": "cache" if hasattr(store, "ids") else "view",
        "coverage": coverage,
    }
    return view, report


def load_subset_configuration(
    configuration: str | Path | Mapping[str, Any],
) -> dict[str, Any]:
    """Read and validate selection rules before preparing any cache.

    Args:
        configuration (str | Path | Mapping[str, Any]): Versioned JSON path or object.

    Returns:
        dict[str, Any]: Canonical JSON-compatible configuration with validated limits.

    Raises:
        ValueError: Schema, version, seed, or limits are invalid.
        OSError: The JSON file cannot be read.
        json.JSONDecodeError: The file contains invalid JSON.
    """
    config = (
        json.loads(Path(configuration).read_text(encoding="utf-8"))
        if isinstance(configuration, (str, Path))
        else configuration
    )
    if not isinstance(config, Mapping) or set(config) - {
        "version",
        "seed",
        "train",
        "eval",
    }:
        raise ValueError("unknown subset configuration fields")
    if type(config.get("version")) is not int or config["version"] != 1:
        raise ValueError("subset configuration requires version=1")
    seed = config.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("subset seed must be a nonnegative integer")
    EpisodeSubsetLimits.parse(config.get("train", {}))
    EpisodeSubsetLimits.parse(config.get("eval", {}))
    return json.loads(json.dumps(config))


def apply_episode_subset(
    datasets: PhysicsDatasets,
    configuration: str | Path | Mapping[str, Any],
) -> tuple[PhysicsDatasets, dict[str, Any]]:
    """Apply an auditable PoC view without changing the full dataset or cache key.

    Args:
        datasets (PhysicsDatasets): Original fully split online/offline datasets.
        configuration (str | Path | Mapping[str, Any]): JSON path or object with
            version=1, fixed nonnegative seed, and optional train/eval limits.
            Omitted split limits retain all nonempty episodes in that split.

    Returns:
        tuple[PhysicsDatasets, dict[str, Any]]: Cache-sharing datasets and a
        versioned manifest. Records, collator settings, history, variants, and
        sample weighting options are unchanged. Validation comes exclusively
        from the original validation partition; it is not an unseen-robot test.

    Raises:
        ValueError: The schema version, fields, seed, or limits are invalid.
        OSError: The JSON path cannot be read.
        json.JSONDecodeError: The configuration is not valid JSON.
    """
    config = load_subset_configuration(configuration)
    seed = config.get("seed", 0)
    train_limits = EpisodeSubsetLimits.parse(config.get("train", {}))
    eval_limits = EpisodeSubsetLimits.parse(config.get("eval", {}))
    train, train_report = select_episodes(datasets.train, train_limits, seed)
    evaluation, eval_report = None, None
    if datasets.eval is not None:
        evaluation, eval_report = select_episodes(datasets.eval, eval_limits, seed + 1)
    report = {
        "version": 1,
        "selection": dict(config),
        "train": train_report,
        "eval": eval_report,
    }
    return replace(datasets, train=train, eval=evaluation, subset_report=report), report
