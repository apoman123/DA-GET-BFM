"""Compute physics episodes on demand from compact trajectory files.

Only trajectory inputs, static robot records, and an episode index live on disk.
Derived features stay in a process-local LRU cache. Optional windows include
temporal halos to preserve differences, contacts, next-frame targets, and seeds.
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch

from model.training.episodes import EmbodimentRecord, process_episode
from model.training.windowing import process_window

ONLINE_FORMAT = "da-get-bfm-online-1"


def online_entry_complete(path: Path) -> bool:
    """Check whether trajectory preparation completed in the supported format.

    Args:
        path (Path): Candidate online cache directory; it may not exist.

    Returns:
        bool: Whether the directory has the expected completion marker.

    Raises:
        OSError: An existing completion marker cannot be read.
    """
    marker = path / "complete"
    return marker.is_file() and marker.read_text() == ONLINE_FORMAT


class OnlineEpisodes(Sequence):
    """Expose processed episodes through a worker-local, byte-budgeted cache.

    Attributes:
        path (Path): Complete compact trajectory cache directory.
        ids (list[int]): Global episode IDs in this view, in split order.
        cache_bytes (int): Positive cache budget in bytes. One episode is always
            retained, even if larger than the budget, to serve all sample keys.
        window_frames (int): Core frames per processed window; zero keeps whole
            episode processing. A single oversized window is retained.
        history_size (int): Nonnegative history prefix retained per window.
        _metadata (list[dict[str, Any]]): Input descriptors including embodiment,
            frame/variant counts, timestep, deterministic seed, and options.
        _records (list[EmbodimentRecord]): Static robots and normalization scales.
        _cache (OrderedDict): Episode ID or (episode ID, window ID) to tensors.
        _cache_size (int): Logical tensor bytes retained by this view.
        _pid (int): Owning process ID; forked workers discard inherited entries.
        prefetch_plan (list[dict] | None): Optional per-rank/worker next-window
            links for loss-only evaluation; nodes are (view episode, core ID).
        prefetch_rank (int): Nonnegative rank selecting a worker lane.
        prefetch_world_size (int): Positive number of distributed ranks.
        _executor (ThreadPoolExecutor | None): Worker-local single CPU prefetch thread.
        _prefetch_task (tuple | None): One (window node, Future) pending result.
            At most one extra processed window and its bounded temporaries live
            outside the LRU budget. No background thread mutates the LRU.
    """

    def __init__(
        self,
        path: str | Path,
        cache_bytes: int,
        ids: Sequence[int] | None = None,
        _shared: tuple | None = None,
        window_frames: int = 0,
        history_size: int = 0,
    ) -> None:
        """Open a compact cache without computing any physics labels.

        Args:
            path (str | Path): Complete online entry directory.
            cache_bytes (int): Positive processed-tensor budget per view/process.
            ids (Sequence[int] | None): Optional global episode IDs; all by default.
            _shared (tuple | None): Internal metadata/record pair for split views.
            window_frames (int): Nonnegative core frames per physics window;
                zero processes whole episodes, preserving legacy behavior.
            history_size (int): Nonnegative extra frames before a window's core.

        Returns:
            None: Loads metadata and static records, leaving the LRU empty.

        Raises:
            ValueError: A budget or window/history size is invalid.
            FileNotFoundError: The directory is not a complete online entry.
            OSError: Metadata or static records cannot be read.
        """
        if cache_bytes < 1:
            raise ValueError("online cache byte budget must be positive")
        for name, value in (("window_frames", window_frames), ("history_size", history_size)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        self.path = Path(path)
        self.cache_bytes = cache_bytes
        self.window_frames = window_frames
        self.history_size = history_size
        if _shared is None:
            if not online_entry_complete(self.path):
                raise FileNotFoundError(f"{self.path} is not a complete online entry")
            _shared = (
                json.loads((self.path / "episodes.json").read_text()),
                torch.load(
                    self.path / "records.pt", weights_only=False, map_location="cpu"
                ),
            )
        self._metadata, self._records = _shared
        self.ids = list(range(len(self._metadata))) if ids is None else list(ids)
        self._cache: OrderedDict[int | tuple[int, int], dict[str, torch.Tensor]] = OrderedDict()
        self._cache_size = 0
        self._pid = os.getpid()
        self.prefetch_plan: list[dict[tuple[int, int], tuple[int, int]]] | None = None
        self.prefetch_rank = 0
        self.prefetch_world_size = 1
        self._executor: ThreadPoolExecutor | None = None
        self._prefetch_task: tuple[tuple[int, int], Future[dict[str, torch.Tensor]]] | None = None

    def __getstate__(self) -> dict[str, Any]:
        """Serialize only inputs so spawned workers begin with an empty cache.

        Returns:
            dict[str, Any]: Instance state with processed tensors removed.
        """
        return {**self.__dict__, "_cache": OrderedDict(), "_cache_size": 0,
                "_executor": None, "_prefetch_task": None}

    def _compute_window(self, index: int, core: int) -> dict[str, torch.Tensor]:
        """Compute a window without mutating caches or the global random stream.

        Args:
            index (int): Existing episode index in this view.
            core (int): Nonnegative existing core-window index.

        Returns:
            dict[str, torch.Tensor]: Independently owned CPU window tensors,
            including history context. Safe to compute in one background thread.

        Raises:
            OSError: The raw trajectory cannot be read.
            ValueError: Physics inputs are invalid.
        """
        identity = self.ids[index]
        metadata = self._metadata[identity]
        trajectory = torch.load(self.path / f"trajectory-{identity:08d}.pt",
                                weights_only=False, map_location="cpu", mmap=True)
        return process_window(
            self._records[metadata["embodiment"]], trajectory,
            max(0, core * self.window_frames - self.history_size),
            min(self.steps(index), (core + 1) * self.window_frames),
            metadata["seed"], metadata["options"],
        )

    def _prefetch_next(self, index: int, core: int) -> None:
        """Prepare a worker's next assigned window while its current one is consumed.

        Args:
            index (int): Current episode index in this view.
            core (int): Current core-window index.

        Returns:
            None: Starts at most one CPU-only task in DataLoader workers. Never
            starts threads in the parent or queues multiple future windows.
            Prefetch exceptions are raised only when that window is requested.
        """
        worker = torch.utils.data.get_worker_info()
        if self.prefetch_plan is None or worker is None:
            return
        lane = worker.id * self.prefetch_world_size + self.prefetch_rank
        target = self.prefetch_plan[lane].get((index, core))
        if target is None or (self.ids[target[0]], target[1]) in self._cache:
            return
        if self._prefetch_task is not None:
            old, future = self._prefetch_task
            if old == target or not future.done():
                return
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="physics-window")
        self._prefetch_task = (target, self._executor.submit(self._compute_window, *target))

    def records(self) -> list[EmbodimentRecord]:
        """Return static robot records shared by the episode views.

        Returns:
            list[EmbodimentRecord]: Records indexed by episode embodiment IDs.
        """
        return self._records

    def subset(self, ids: Sequence[int]) -> OnlineEpisodes:
        """Create a split view with its own empty processed cache.

        Args:
            ids (Sequence[int]): Episode indices relative to this view.

        Returns:
            OnlineEpisodes: View sharing compact metadata and static robots.

        Raises:
            IndexError: A requested episode does not exist in this view.
        """
        return OnlineEpisodes(
            self.path,
            self.cache_bytes,
            [self.ids[index] for index in ids],
            (self._metadata, self._records),
            window_frames=self.window_frames,
            history_size=self.history_size,
        )

    def _window(self, index: int, step: int) -> tuple[int, dict[str, torch.Tensor]]:
        """Get a cached core window and its history prefix for one frame.

        Args:
            index (int): Existing episode index in this view.
            step (int): Frame within that episode; must be nonnegative.

        Returns:
            tuple[int, dict[str, torch.Tensor]]: Global starting frame and
            read-only tensors. Cache misses compute physics only in this window.
            Eviction obeys cache_bytes except for one oversized retained entry.

        Raises:
            IndexError: The episode or frame does not exist.
            OSError: The raw trajectory cannot be read.
            ValueError: Physics inputs are invalid.
        """
        if not 0 <= step < self.steps(index):
            raise IndexError(step)
        identity = self.ids[index]
        core = step // self.window_frames
        start = max(0, core * self.window_frames - self.history_size)
        if self._pid != os.getpid():
            self._cache.clear()
            self._cache_size = 0
            self._pid = os.getpid()
            self._executor = None
            self._prefetch_task = None
        key = (identity, core)
        if key in self._cache:
            self._cache.move_to_end(key)
            self._prefetch_next(index, core)
            return start, self._cache[key]
        if self._prefetch_task is not None and self._prefetch_task[0] == (index, core):
            episode = self._prefetch_task[1].result()
            self._prefetch_task = None
        else:
            episode = self._compute_window(index, core)
        size = sum(value.numel() * value.element_size() for value in episode.values())
        while self._cache and self._cache_size + size > self.cache_bytes:
            _, removed = self._cache.popitem(last=False)
            self._cache_size -= sum(value.numel() * value.element_size() for value in removed.values())
        self._cache[key] = episode
        self._cache_size += size
        self._prefetch_next(index, core)
        return start, episode

    def __len__(self) -> int:
        """Return the number of episodes in this view.

        Returns:
            int: Nonnegative episode count, without loading trajectories.
        """
        return len(self.ids)

    def __getitem__(
        self,
        index: int | slice,
    ) -> (
        tuple[int, Mapping[str, torch.Tensor]]
        | list[tuple[int, Mapping[str, torch.Tensor]]]
    ):
        """Load and process requested complete episodes if absent from the LRU.

        Args:
            index (int | slice): Episode index or slice in this view; negative
                indices are allowed. A slice step must be nonzero.

        Returns:
            tuple | list[tuple]: Embodiment ID and derived episode tensors,
            or a list of such pairs for a slice. Cached tensors are read-only.

        Raises:
            IndexError: The episode index is outside this view.
            OSError: The trajectory file cannot be read.
            ValueError: Trajectory inputs fail physics validation or the slice
                step is zero.
        """
        if isinstance(index, slice):
            return [self[position] for position in range(*index.indices(len(self)))]
        identity = self.ids[index]
        if self._pid != os.getpid():
            self._cache = OrderedDict()
            self._cache_size = 0
            self._pid = os.getpid()
        if identity in self._cache:
            self._cache.move_to_end(identity)
            return self.embodiment(index), self._cache[identity]
        metadata = self._metadata[identity]
        trajectory = torch.load(
            self.path / f"trajectory-{identity:08d}.pt",
            weights_only=False,
            map_location="cpu",
            mmap=True,
        )
        with torch.no_grad():
            episode = process_episode(
                self._records[metadata["embodiment"]],
                trajectory,
                seed=metadata["seed"],
                **metadata["options"],
            )
        episode = {
            key: value for key, value in episode.items() if not key.startswith("_")
        }
        size = sum(value.numel() * value.element_size() for value in episode.values())
        while self._cache and self._cache_size + size > self.cache_bytes:
            _, removed = self._cache.popitem(last=False)
            self._cache_size -= sum(
                value.numel() * value.element_size() for value in removed.values()
            )
        self._cache[identity] = episode
        self._cache_size += size
        return metadata["embodiment"], episode

    def embodiment(self, index: int) -> int:
        """Read a robot index without processing the episode.

        Args:
            index (int): Existing episode index in this view.

        Returns:
            int: Index into the static robot records.

        Raises:
            IndexError: The episode index is outside this view.
        """
        return self._metadata[self.ids[index]]["embodiment"]

    def steps(self, index: int) -> int:
        """Read an episode's frame count without loading its inputs.

        Args:
            index (int): Existing episode index in this view.

        Returns:
            int: Number of recorded frames.

        Raises:
            IndexError: The episode index is outside this view.
        """
        return self._metadata[self.ids[index]]["steps"]

    def variants(self, index: int) -> int:
        """Read the executed-plus-proposal variant count without preprocessing.

        Args:
            index (int): Existing episode index in this view.

        Returns:
            int: Positive number of action variants per frame.

        Raises:
            IndexError: The episode index is outside this view.
        """
        return self._metadata[self.ids[index]]["variants"]

    def keys(self, index: int, step: int = 0) -> set[str]:
        """Process an episode if necessary and list its available tensors.

        Args:
            index (int): Existing episode index in this view.
            step (int): Optional frame selecting a window; defaults to zero.
                Ignored when window processing is disabled.

        Returns:
            set[str]: Tensor/scalar names, excluding internal statistics.

        Raises:
            IndexError: The episode index is outside this view.
            OSError: The trajectory cannot be read.
            ValueError: The trajectory has invalid physics inputs.
        """
        return set(self._window(index, step)[1] if self.window_frames else self[index][1])

    def scalar(
        self, index: int, key: str, default: float | None = None
    ) -> float | None:
        """Read an episode scalar without preprocessing.

        Args:
            index (int): Existing episode index in this view.
            key (str): Scalar name; only ``dt`` is stored.
            default (float | None): Optional fallback for an unknown name.

        Returns:
            float | None: Timestep in seconds, or the supplied fallback.

        Raises:
            IndexError: The episode index is outside this view.
        """
        return self._metadata[self.ids[index]]["dt"] if key == "dt" else default

    def frames(
        self, index: int, start: int, stop: int, keys: Sequence[str]
    ) -> dict[str, torch.Tensor]:
        """Copy a frame range so downstream mutation cannot corrupt the LRU.

        Args:
            index (int): Existing episode index in this view.
            start (int): First frame, inclusive, between zero and ``stop``.
            stop (int): Frame after the last, at most the episode frame count.
            keys (Sequence[str]): Existing per-frame tensor names.

        Returns:
            dict[str, torch.Tensor]: Independently writable ``[stop-start, ...]``
            tensors. Window mode computes only intersecting windows and their
            context; whole-episode mode computes once per episode cache miss.

        Raises:
            IndexError: The episode index is outside this view.
            KeyError: A requested tensor does not exist.
            OSError: The trajectory cannot be read.
            ValueError: The trajectory has invalid physics inputs.
        """
        if not self.window_frames:
            episode = self[index][1]
            return {key: episode[key][start:stop].clone() for key in keys}
        if not 0 <= start <= stop <= self.steps(index):
            raise ValueError("frame range is outside the episode")
        offset, episode = self._window(index, max(0, stop - 1))
        if start >= offset or start == stop:
            return {key: episode[key][start-offset:stop-offset].clone() for key in keys}
        # General store callers can request ranges spanning several cores.
        parts: dict[str, list[torch.Tensor]] = {key: [] for key in keys}
        cursor = start
        while cursor < stop:
            offset, episode = self._window(index, cursor)
            end = min(stop, (cursor // self.window_frames + 1) * self.window_frames)
            for key in keys:
                parts[key].append(episode[key][cursor-offset:end-offset])
            cursor = end
        return {key: torch.cat(values) for key, values in parts.items()}
