"""Processed physics episodes on disk as Hugging Face ``datasets`` Arrow files.

``build_physics_datasets`` processes every trajectory once (``process_episode``) and
writes the result frame by frame to memory-mapped Arrow files, so the training set can
be larger than the RAM: only the frames a batch needs are read. A cache entry
``<cache_dir>/<key>/`` holds:

* ``frames-00000.arrow``, ``frames-00001.arrow``, ...: one row per frame, one list column
  per per-frame tensor of ``process_episode`` (flattened; shapes are in
  ``episodes.json``). Each file is a Hugging Face dataset:
  ``datasets.Dataset.from_file(path)`` opens it, ``ProcessedEpisodes.dataset()`` all of
  them;
* ``episodes.json``: for every episode its embodiment, shard, first row, number of
  frames, tensor layout and scalars (``dt``);
* ``records.pt``: the embodiment records, including the data scales of
  ``finalize_acceleration_scales``;
* ``complete``: written last; an entry without it can resume from its last
  source checkpoint in ``<key>.incomplete/``.

``MemoryEpisodes`` gives the same interface over episodes held in memory (the physics
replay of RL, and tests).

References:
    * Hugging Face ``datasets`` (memory-mapped Arrow tables, ``Dataset.from_file``):
      Lhoest et al., "Datasets: A Community Library for Natural Language Processing",
      EMNLP 2021 System Demonstrations, pp. 175-184, DOI 10.18653/v1/2021.emnlp-demo.21;
      https://github.com/huggingface/datasets (Apache-2.0).
    * Apache Arrow columnar format and IPC streaming format, written with PyArrow:
      https://arrow.apache.org/docs/format/Columnar.html (Apache-2.0). No code of either
      project is copied.
"""

from __future__ import annotations

import json
import shutil
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

from model.training.online_store import OnlineEpisodes

FORMAT = "da-get-bfm-frames-1"
SHARD_BYTES = 1 << 30
"""Start a new Arrow file after about this many bytes (also keeps list offsets in int32)."""
LAZY_CACHE = 8
"""Episodes whose loaded columns are kept by ``ProcessedEpisodes.__getitem__``."""

_ARROW_TYPES = {
    "torch.float16": "float16",
    "torch.float32": "float32",
    "torch.float64": "float64",
    "torch.bool": "bool_",
    "torch.int8": "int8",
    "torch.int16": "int16",
    "torch.int32": "int32",
    "torch.int64": "int64",
    "torch.uint8": "uint8",
}
_TORCH_TYPES = {name: getattr(torch, name.split(".")[1]) for name in _ARROW_TYPES}


def _split_episode(episode: Mapping[str, torch.Tensor]) -> tuple[int, dict[str, torch.Tensor], dict[str, float]]:
    """Separate per-frame tensors ``[T, ...]`` from scalars; statistics (``_*``) are dropped."""
    steps = int(episode["applied_torque"].shape[0])
    frames, scalars = {}, {}
    for key, value in episode.items():
        if key.startswith("_") or not torch.is_tensor(value):
            continue
        if value.dim() == 0:
            scalars[key] = float(value)
            continue
        if value.shape[0] != steps:
            raise ValueError(f"episode key {key!r} has {value.shape[0]} frames, expected {steps}")
        frames[key] = value
    return steps, frames, scalars


class EpisodeWriter:
    """Write episodes to Arrow shards and checkpoint completed sources.

    Args:
        path (str | Path): Folder of the entry; an existing folder is replaced.

    Attributes:
        path (Path): Directory containing Arrow shards and cache metadata.
        episodes (list[dict[str, Any]]): Per-episode shard, row, and layout data.
        layouts (list[dict[str, Any]]): Tensor shapes and dtypes by layout ID.
        _layout_ids (dict[tuple, int]): Layout signatures mapped to IDs.
        _writer (Any | None): Open Arrow stream writer, if a shard is active.
        _sink (Any | None): Open Arrow file sink, if a shard is active.
        _schema (Any | None): Schema of the active shard.
        _shard (int): Index of the latest shard, or -1 before the first.
        _rows (int): Number of frames in the active shard.
        _bytes (int): Approximate uncompressed bytes in the active shard.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if self.path.exists():
            shutil.rmtree(self.path)
        self.path.mkdir(parents=True)
        self.episodes: list[dict[str, Any]] = []
        self.layouts: list[dict[str, Any]] = []
        self._layout_ids: dict[tuple, int] = {}
        self._writer = None
        self._sink = None
        self._schema = None
        self._shard = -1
        self._rows = 0
        self._bytes = 0

    @classmethod
    def resume(cls, path: str | Path) -> tuple[EpisodeWriter, list[Any], int]:
        """Restore a writer from the last completed source checkpoint.

        Args:
            path (str | Path): Incomplete cache directory with a checkpoint.

        Returns:
            tuple[EpisodeWriter, list[Any], int]: Writer ready for a new shard,
            saved embodiment records, and number of completed sources.

        Raises:
            FileNotFoundError: Checkpoint metadata, records, or a saved shard
                is missing.
            ValueError: The checkpoint uses an incompatible cache format.
            json.JSONDecodeError: Checkpoint metadata is malformed JSON.
        """
        folder = Path(path)
        marker = json.loads((folder / "checkpoint.json").read_text())
        completed_sources = int(marker["completed_sources"])
        prefix = f"checkpoint-{completed_sources:04d}"
        metadata = json.loads((folder / f"{prefix}-episodes.json").read_text())
        if metadata["format"] != FORMAT:
            raise ValueError(f"Incompatible processed-data checkpoint in {folder}")
        shard_count = int(metadata["shards"])
        for index in range(shard_count):
            shard = folder / f"frames-{index:05d}.arrow"
            if not shard.is_file():
                raise FileNotFoundError(f"Missing checkpoint shard: {shard}")
        records = torch.load(folder / f"{prefix}-records.pt", weights_only=False)
        for shard in folder.glob("frames-*.arrow"):
            if int(shard.stem.split("-")[-1]) >= shard_count:
                shard.unlink()

        writer = cls.__new__(cls)
        writer.path = folder
        writer.episodes = metadata["episodes"]
        writer.layouts = metadata["layouts"]
        writer._layout_ids = {
            tuple((key, tuple(value["shape"]), value["dtype"]) for key, value in layout.items()): index
            for index, layout in enumerate(writer.layouts)
        }
        writer._writer = None
        writer._sink = None
        writer._schema = None
        writer._shard = shard_count - 1
        writer._rows = 0
        writer._bytes = 0
        return writer, records, completed_sources

    def checkpoint(self, records: Sequence[Any], completed_sources: int) -> None:
        """Persist a source boundary so interrupted preprocessing can resume.

        The marker is replaced last, leaving the previous checkpoint valid if
        writing the new metadata is interrupted.

        Args:
            records (Sequence[Any]): Embodiment records with finalized scales
                for every completed source.
            completed_sources (int): Number of sources fully written to shards.

        Returns:
            None: Closes the current shard and writes checkpoint metadata.

        Raises:
            OSError: A shard or checkpoint file cannot be written.
            TypeError: Episode metadata cannot be encoded as JSON.
        """
        self._close_shard()
        prefix = f"checkpoint-{completed_sources:04d}"
        metadata_path = self.path / f"{prefix}-episodes.json"
        records_path = self.path / f"{prefix}-records.pt"
        metadata_tmp = self.path / f".{prefix}-episodes.tmp"
        records_tmp = self.path / f".{prefix}-records.tmp"
        marker_tmp = self.path / ".checkpoint.tmp"
        metadata = {
            "format": FORMAT,
            "shards": self._shard + 1,
            "layouts": self.layouts,
            "episodes": self.episodes,
        }
        metadata_tmp.write_text(json.dumps(metadata))
        torch.save(list(records), records_tmp)
        metadata_tmp.replace(metadata_path)
        records_tmp.replace(records_path)
        marker_tmp.write_text(json.dumps({"completed_sources": completed_sources}))
        marker_tmp.replace(self.path / "checkpoint.json")
        for old in self.path.glob("checkpoint-*-episodes.json"):
            if old != metadata_path:
                old.unlink()
        for old in self.path.glob("checkpoint-*-records.pt"):
            if old != records_path:
                old.unlink()

    def _open_shard(self, schema) -> None:
        """Close the current file and start the next one."""
        import pyarrow as pa

        self._close_shard()
        self._shard += 1
        self._sink = pa.OSFile(str(self.path / f"frames-{self._shard:05d}.arrow"), "wb")
        self._writer = pa.ipc.new_stream(self._sink, schema)
        self._schema = schema
        self._rows = 0
        self._bytes = 0

    def _close_shard(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._sink.close()
        self._writer = self._sink = None

    def add(self, embodiment: int, episode: Mapping[str, torch.Tensor]) -> None:
        """Append one processed episode.

        Args:
            embodiment (int): Index of its record.
            episode (Mapping[str, torch.Tensor]): ``process_episode`` output.
        """
        import pyarrow as pa

        steps, frames, scalars = _split_episode(episode)
        keys = sorted(frames)
        layout = {key: {"shape": list(frames[key].shape[1:]), "dtype": str(frames[key].dtype)} for key in keys}
        signature = tuple((key, tuple(entry["shape"]), entry["dtype"]) for key, entry in layout.items())
        if signature not in self._layout_ids:
            self._layout_ids[signature] = len(self.layouts)
            self.layouts.append(layout)
        columns = {}
        for key in keys:
            value = frames[key].detach().cpu().contiguous()
            dtype = str(value.dtype)
            if dtype not in _ARROW_TYPES:
                raise TypeError(f"episode key {key!r} has unsupported dtype {dtype}")
            width = int(np.prod(value.shape[1:], dtype=np.int64))
            flat = value.reshape(steps * width).numpy()
            offsets = pa.array(np.arange(steps + 1, dtype=np.int32) * width, type=pa.int32())
            columns[key] = pa.ListArray.from_arrays(offsets, pa.array(flat, type=getattr(pa, _ARROW_TYPES[dtype])()))
        table = pa.table(columns)
        if self._writer is None or table.schema != self._schema or (self._rows and self._bytes + table.nbytes > SHARD_BYTES):
            self._open_shard(table.schema)
        self._writer.write_table(table)
        self.episodes.append(
            {
                "embodiment": int(embodiment),
                "shard": self._shard,
                "row": self._rows,
                "steps": steps,
                "variants": int(episode["applied_torque"].shape[1]),
                "layout": self._layout_ids[signature],
                "scalars": scalars,
            }
        )
        self._rows += steps
        self._bytes += table.nbytes

    def close(self, records: Sequence[Any]) -> None:
        """Finish the files, save the records and mark the entry complete.

        Args:
            records (Sequence): Embodiment records the episodes index.
        """
        self._close_shard()
        torch.save(list(records), self.path / "records.pt")
        meta = {"format": FORMAT, "shards": self._shard + 1, "layouts": self.layouts, "episodes": self.episodes}
        (self.path / "episodes.json").write_text(json.dumps(meta))
        (self.path / "complete").write_text(FORMAT)


def entry_complete(path: str | Path) -> bool:
    """Return whether a cache entry was fully written in the current format."""
    marker = Path(path) / "complete"
    return marker.exists() and marker.read_text().strip() == FORMAT


def _resolve_base_cache(path: Path, reference: str, cache_dir: str | Path | None) -> Path:
    """Locate an overlay's base after a cache directory has moved.

    Args:
        path (Path): Overlay directory containing the base reference.
        reference (str): Base directory path recorded in episodes.json.
        cache_dir (str | Path | None): Optional current cache root, relative to
            the working directory when not absolute.

    Returns:
        Path: Complete entry with the same name under cache_dir, or the recorded
        entry or a sibling of the overlay. Metadata is left unchanged.

    Raises:
        FileNotFoundError: No candidate has a valid completion marker.
        OSError: A completion marker cannot be read.
    """
    original = Path(reference)
    candidates = []
    if cache_dir is not None:
        candidates.append(Path(cache_dir) / original.name)
    candidates.append(original)
    candidates.append(path.parent / original.name)
    for candidate in candidates:
        if entry_complete(candidate):
            return candidate
    searched = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(
        f"Base cache for {path} is unavailable; searched: {searched}. "
        "Move the complete base entry into cache_dir, or restore its recorded path."
    )


class _Shards:
    """Memory-mapped Arrow tables of a cache entry.

    The first shard is mapped on open and additional shards are mapped on demand.
    Already mapped tables remain valid after unlinking on POSIX systems; unopened
    shards must remain accessible. Spawned workers lazily reopen requested shards.

    Attributes:
        path (Path): Directory containing the memory-mapped Arrow shards.
        count (int): Number of shard files.
        _tables (dict[int, Any] | None): Requested shard IDs and memory-mapped
            PyArrow tables; None before first access after worker serialization.
        _columns (dict): Per-(shard, key) chunk boundaries and pairs of list
            offsets and Arrow value arrays. Only metadata is cached; frame
            values remain memory-mapped until a requested range is copied.
    """

    def __init__(self, path: Path, count: int) -> None:
        """Map the cache and initialize a process-local column metadata cache.

        Args:
            path (Path): Existing processed-episode directory.
            count (int): Nonnegative number of Arrow shard files.

        Returns:
            None: Maps shards when count is positive without copying frames.

        Raises:
            OSError: A shard cannot be opened.
        """
        self.path, self.count = path, count
        self._tables: dict[int, Any] | None = None
        self._columns: dict[tuple[int, str], tuple[np.ndarray, list[tuple[np.ndarray, Any]]]] = {}
        self.table(0) if count else None

    def __getstate__(self) -> dict[str, Any]:
        """Exclude mapped data and column views from worker serialization.

        Returns:
            dict[str, Any]: Path and count with empty process-local caches;
            spawned workers reopen the files on their first read.
        """
        return {"path": self.path, "count": self.count, "_tables": None, "_columns": {}}

    def read_column(self, shard: int, key: str, start: int, stop: int) -> np.ndarray:
        """Copy a column's flattened frame range using cached list offsets.

        Args:
            shard (int): Zero-based shard index.
            key (str): Name of an existing list column.
            start (int): First row, inclusive; within the shard.
            stop (int): Last row, exclusive; start <= stop <= shard row count.

        Returns:
            np.ndarray: Writable, independently owned flat values of the
            requested rows. Handles ranges spanning Arrow record batches and
            variable list widths without materializing the whole column.

        Raises:
            KeyError: The column is missing.
            OSError: A shard cannot be opened.
        """
        identity = (shard, key)
        if identity not in self._columns:
            chunks = self.table(shard).column(key).chunks
            ends = np.cumsum([len(chunk) for chunk in chunks])
            views = [(chunk.offsets.to_numpy(), chunk.values) for chunk in chunks]
            self._columns[identity] = (ends, views)
        ends, views = self._columns[identity]
        first = int(np.searchsorted(ends, start, side="right"))
        pieces = []
        position = start
        while position < stop:
            origin = int(ends[first - 1]) if first else 0
            limit = min(stop, int(ends[first]))
            offsets, values = views[first]
            begin, end = int(offsets[position - origin]), int(offsets[limit - origin])
            pieces.append(values.slice(begin, end - begin).to_numpy(zero_copy_only=False))
            position = limit
            first += 1
        if not pieces:
            # Preserve the column dtype for an empty frame range.
            return np.array(views[0][1].slice(0, 0).to_numpy(zero_copy_only=False), copy=True)
        return np.array(pieces[0], copy=True) if len(pieces) == 1 else np.concatenate(pieces)

    def table(self, shard: int):
        """Map only the requested shard and retain its zero-copy Arrow table.

        Args:
            shard (int): Existing zero-based shard number.

        Returns:
            Any: Memory-mapped PyArrow table. Other shards remain unopened until
            requested, avoiding repeated full-cache startup work in spawned workers.

        Raises:
            OSError: The requested shard cannot be opened.
        """
        if self._tables is None:
            self._tables = {}
        if shard not in self._tables:
            from datasets import Dataset

            self._tables[shard] = Dataset.from_file(str(self.path / f"frames-{shard:05d}.arrow")).data.table
        return self._tables[shard]


class LazyEpisode(Mapping):
    """Read-only mapping of one stored episode whose columns load on first access."""

    def __init__(self, store: "ProcessedEpisodes", episode: int) -> None:
        self._store, self._episode = store, episode
        self._loaded: dict[str, torch.Tensor] = {}

    def __getitem__(self, key: str) -> torch.Tensor:
        if key not in self._loaded:
            scalars = self._store._meta(self._episode)["scalars"]
            if key in scalars:
                self._loaded[key] = torch.tensor(scalars[key], dtype=torch.float32)
            elif key in self._store._layout(self._episode):
                self._loaded[key] = self._store._read(self._episode, 0, self._store._meta(self._episode)["steps"], [key])[key]
            else:
                raise KeyError(key)
        return self._loaded[key]

    def __iter__(self) -> Iterator[str]:
        yield from self._store._layout(self._episode)
        yield from self._store._meta(self._episode)["scalars"]

    def __len__(self) -> int:
        return len(self._store._layout(self._episode)) + len(self._store._meta(self._episode)["scalars"])


class ProcessedEpisodes(Sequence):
    """Episodes of a cache entry, optionally a subset (train or evaluation split).

    Indexing gives ``(embodiment, episode)`` pairs like a list of processed episodes;
    the episode is a ``LazyEpisode``. Training reads frames with ``frames``.

    Args:
        path (str | Path): Complete cache entry.
        ids (Sequence[int] | None): Episodes of the entry in this view; all by default.

    Attributes:
        _batch_reads (dict): Temporary per-episode/key frame ranges owned by one
            synchronous DataLoader batch. Empty between batches and after pickling.
        _read_windows (OrderedDict): Worker-local LRU of processed frame windows.
        _read_window_bytes (int): Bytes retained by the window LRU.
        _read_cache_limit (int): Nonnegative byte budget; zero disables the LRU.
        _read_window_frames (int): Positive core frames per cached window.
        _base (ProcessedEpisodes | None): Read-only base cache for a column
            overlay, in identical episode order; None for standalone entries.
        _merged_layouts (dict[int, dict]): Cached union of base/overlay layouts.
    """

    def __init__(
        self, path: str | Path, ids: Sequence[int] | None = None,
        _shared: tuple | None = None, *, cache_dir: str | Path | None = None,
    ) -> None:
        """Open an Arrow-backed episode view without loading full tensor columns.

        Args:
            path (str | Path): Existing complete processed-cache directory.
            ids (Sequence[int] | None): Optional global episode IDs; all by default.
            _shared (tuple | None): Internal metadata, shard maps, and optional
                base store reused by split views; None opens the cache metadata.
            cache_dir (str | Path | None): Optional current cache root to search
                for moved bases by directory name, through every overlay layer.
                This root takes precedence, followed by recorded paths and siblings.

        Returns:
            None: Opens metadata and initializes empty lazy and batch-read caches.

        Raises:
            FileNotFoundError: The path or a required base cache is unavailable.
            ValueError: Overlay and base episode counts do not match.
            OSError: Metadata or an Arrow shard cannot be opened.
        """
        self.path = Path(path)
        if _shared is None:
            if not entry_complete(self.path):
                raise FileNotFoundError(f"{self.path} is not a complete processed-episode entry")
            meta = json.loads((self.path / "episodes.json").read_text())
            _shared = (meta, _Shards(self.path, int(meta["shards"])))
        self._meta_all, self._shards = _shared[:2]
        base_path = self._meta_all.get("base_cache")
        self._base: ProcessedEpisodes | None = None
        if len(_shared) > 2:
            self._base = _shared[2]
        elif base_path:
            resolved = _resolve_base_cache(self.path, base_path, cache_dir)
            self._base = ProcessedEpisodes(resolved, cache_dir=cache_dir)
        if self._base is not None and len(self._base) != len(self._meta_all["episodes"]):
            raise ValueError("Overlay and base cache must have identical episode order/count")
        self._merged_layouts: dict[int, dict[str, Any]] = {}
        self.ids = list(range(len(self._meta_all["episodes"]))) if ids is None else [int(index) for index in ids]
        self._lazy: OrderedDict[int, LazyEpisode] = OrderedDict()
        self._batch_reads: dict[tuple[int, str], list[tuple[int, int, torch.Tensor]]] = {}
        self._read_windows: OrderedDict[tuple, tuple[int, int, dict[str, torch.Tensor]]] = OrderedDict()
        self._read_window_bytes = 0
        self._read_cache_limit = 0
        self._read_window_frames = 128

    def __getstate__(self) -> dict[str, Any]:
        """Serialize input metadata while dropping process-local tensor caches.

        Returns:
            dict[str, Any]: State with empty lazy and temporary batch caches;
            spawned workers lazily reopen Arrow mappings through _Shards.
        """
        state = dict(self.__dict__)
        state["_lazy"] = OrderedDict()
        state["_batch_reads"] = {}
        state["_read_windows"] = OrderedDict()
        state["_read_window_bytes"] = 0
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore worker state, including views serialized before overlay support.

        Args:
            state (dict[str, Any]): Pickled instance attributes from __getstate__.

        Returns:
            None: Restores attributes and initializes optional layout metadata.
        """
        self.__dict__.update(state)
        self._base = state.get("_base")
        self._merged_layouts = {}

    def configure_read_windows(self, frames: int, cache_mb: int) -> None:
        """Enable bounded worker-local reuse of already-processed Arrow windows.

        Args:
            frames (int): Positive core window size matching the locality sampler.
            cache_mb (int): Nonnegative per-worker MiB budget; zero disables reuse.

        Returns:
            None: Clears previous cached tensors and stores new limits. One
            oversized window can exceed the budget. Current-batch views and
            Arrow metadata are additional memory, not part of this LRU budget.

        Raises:
            ValueError: Limits are not integers in their accepted ranges.
        """
        if (isinstance(frames, bool) or not isinstance(frames, int) or frames < 1
                or isinstance(cache_mb, bool) or not isinstance(cache_mb, int) or cache_mb < 0):
            raise ValueError("read window frames must be positive and cache MiB nonnegative integers")
        self._read_window_frames = frames
        self._read_cache_limit = cache_mb * (1 << 20)
        self._read_windows.clear()
        self._read_window_bytes = 0

    def _window_batch_reads(
        self, episodes: dict[int, list[int]], history_size: int,
        history_keys: Sequence[str], label_keys: Sequence[str],
    ) -> None:
        """Fill a batch's independent-read map from a bounded Arrow window LRU.

        Args:
            episodes (dict[int, list[int]]): View episode IDs and requested frames.
            history_size (int): Nonnegative observation-history context.
            history_keys (Sequence[str]): Columns needed for history slices.
            label_keys (Sequence[str]): Optional per-frame/variant label columns.

        Returns:
            None: Populates the current batch map and updates the worker LRU.
            Tensor values are copied only when frames() returns a sample slice.

        Raises:
            OSError: A requested Arrow range cannot be read.
        """
        width = self._read_window_frames
        for episode, frames in episodes.items():
            keys = tuple(dict.fromkeys(key for key in (*history_keys, *label_keys) if key in self._layout(episode)))
            for core in sorted({frame // width for frame in frames}):
                identity = (self.ids[episode], core, history_size, keys)
                cached = self._read_windows.pop(identity, None)
                if cached is None:
                    start = max(0, core * width - history_size)
                    stop = min(self.steps(episode), (core + 1) * width)
                    values = self._read(episode, start, stop, keys)
                    size = sum(value.numel() * value.element_size() for value in values.values())
                    while self._read_windows and self._read_window_bytes + size > self._read_cache_limit:
                        _, (_, _, removed) = self._read_windows.popitem(last=False)
                        self._read_window_bytes -= sum(value.numel() * value.element_size() for value in removed.values())
                    cached = (start, stop, values)
                    self._read_window_bytes += size
                self._read_windows[identity] = cached
                start, stop, values = cached
                for key, value in values.items():
                    self._batch_reads.setdefault((episode, key), []).append((start, stop, value))

    @contextmanager
    def batch_reads(
        self, requests: Sequence[tuple[int, int]], history_size: int,
        history_keys: Sequence[str], label_keys: Sequence[str],
    ) -> Iterator[None]:
        """Coalesce overlapping Arrow ranges for one unchanged sampler batch.

        Args:
            requests (Sequence[tuple[int, int]]): Episode/frame pairs in this view.
            history_size (int): Nonnegative observation-history context length.
            history_keys (Sequence[str]): Columns needed over history ranges.
            label_keys (Sequence[str]): Optional columns needed at target frames.

        Yields:
            None: Makes independently copied frame slices available to frames().
            Only overlapping requested ranges are merged; gaps and whole episodes
            are never loaded unnecessarily. Temporary tensors are released on exit.

        Raises:
            ValueError: The scope is nested or history_size is negative.
            IndexError: A requested episode/frame does not exist.
            OSError: An Arrow shard cannot be read.
        """
        if self._batch_reads or history_size < 0:
            raise ValueError("batch reads require a fresh scope and nonnegative history")
        episodes: dict[int, list[int]] = {}
        for episode, frame in requests:
            if not 0 <= frame < self.steps(episode):
                raise IndexError((episode, frame))
            episodes.setdefault(episode, []).append(frame)
        try:
            if self._read_cache_limit:
                self._window_batch_reads(episodes, history_size, history_keys, label_keys)
                yield
                return
            for episode, frames in episodes.items():
                if len(frames) == 1:
                    # Isolated random training reads cannot be coalesced.
                    continue
                for keys, context in ((history_keys, history_size), (label_keys, 0)):
                    selected = [key for key in keys if key in self._layout(episode)]
                    if not selected:
                        continue
                    ranges: list[tuple[int, int]] = []
                    for frame in sorted(set(frames)):
                        start, stop = max(0, frame - context), frame + 1
                        if ranges and start <= ranges[-1][1]:
                            ranges[-1] = (ranges[-1][0], max(stop, ranges[-1][1]))
                        else:
                            ranges.append((start, stop))
                    for start, stop in ranges:
                        for key, value in self._read(episode, start, stop, selected).items():
                            self._batch_reads.setdefault((episode, key), []).append((start, stop, value))
            yield
        finally:
            self._batch_reads.clear()

    def records(self) -> list[Any]:
        """Return the saved embodiment records."""
        return torch.load(self.path / "records.pt", weights_only=False)

    def subset(self, ids: Sequence[int]) -> "ProcessedEpisodes":
        """Create a metadata-sharing view with the same window-cache limits.

        Args:
            ids (Sequence[int]): Episode positions relative to this view.

        Returns:
            ProcessedEpisodes: New view with empty tensor caches and inherited limits.
        """
        view = ProcessedEpisodes(self.path, [self.ids[int(index)] for index in ids],
                                 (self._meta_all, self._shards, self._base))
        view.configure_read_windows(self._read_window_frames, self._read_cache_limit // (1 << 20))
        return view

    def _meta(self, index: int) -> dict[str, Any]:
        return self._meta_all["episodes"][self.ids[index]]

    def _layout(self, index: int) -> dict[str, Any]:
        """Return available base and overlay tensor descriptions for an episode.

        Args:
            index (int): Episode index relative to this view.

        Returns:
            dict[str, Any]: Tensor shapes/dtypes; overlay columns take precedence.
        """
        layout = self._meta_all["layouts"][self._meta(index)["layout"]]
        if self._base is None:
            return layout
        identity = self.ids[index]
        if identity not in self._merged_layouts:
            self._merged_layouts[identity] = {**self._base._layout(identity), **layout}
        return self._merged_layouts[identity]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[position] for position in range(*index.indices(len(self)))]
        index = int(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = self._lazy.pop(index, None) or LazyEpisode(self, index)
        self._lazy[index] = episode
        while len(self._lazy) > LAZY_CACHE:
            self._lazy.popitem(last=False)
        return self.embodiment(index), episode

    def embodiment(self, index: int) -> int:
        """Return the record index of an episode."""
        return int(self._meta(index)["embodiment"])

    def steps(self, index: int) -> int:
        """Return the number of frames of an episode."""
        return int(self._meta(index)["steps"])

    def variants(self, index: int) -> int:
        """Return the number of action variants per frame."""
        return int(self._meta(index)["variants"])

    def keys(self, index: int) -> set[str]:
        """Return the tensor and scalar keys of an episode."""
        return set(self._layout(index)) | set(self._meta(index)["scalars"])

    def scalar(self, index: int, key: str, default: float | None = None) -> float | None:
        """Return a scalar of an episode (``dt``)."""
        fallback = self._base.scalar(self.ids[index], key, default) if self._base is not None else default
        return self._meta(index)["scalars"].get(key, fallback)

    def frames(self, index: int, start: int, stop: int, keys: Sequence[str]) -> dict[str, torch.Tensor]:
        """Read frames ``start:stop`` of an episode for the given keys.

        Args:
            index (int): Episode in this view.
            start (int): First frame.
            stop (int): Frame after the last.
            keys (Sequence[str]): Per-frame keys to read.

        Returns:
            dict[str, torch.Tensor]: Independently writable ``[stop - start, ...]``
            tensors, using coalesced batch reads when all requested keys are cached.

        Raises:
            KeyError: A requested key is missing.
            OSError: An Arrow shard cannot be read.
        """
        if self._batch_reads:
            output = {}
            for key in keys:
                match = next((value[start - left:stop - left]
                              for left, right, value in self._batch_reads.get((index, key), [])
                              if left <= start <= stop <= right), None)
                if match is None:
                    break
                output[key] = match.clone()
            else:
                return output
        return self._read(index, start, stop, keys)

    def _read(self, index: int, start: int, stop: int, keys: Sequence[str]) -> dict[str, torch.Tensor]:
        """Read requested frame tensors without repeatedly flattening Arrow lists.

        Args:
            index (int): Episode index in this view.
            start (int): First episode frame, inclusive.
            stop (int): Last episode frame, exclusive.
            keys (Sequence[str]): Existing per-frame tensor keys.

        Returns:
            dict[str, torch.Tensor]: Independently writable tensors with shape
            ``[stop - start, *stored_shape]`` and each column's stored dtype.

        Raises:
            KeyError: A requested key is not in the episode layout.
            OSError: A shard cannot be opened.
        """
        meta, layout = self._meta(index), self._layout(index)
        count = stop - start
        output = {}
        if self._base is not None:
            overrides = self._meta_all["layouts"][meta["layout"]]
            inherited = [key for key in keys if key not in overrides]
            if inherited:
                output.update(self._base._read(self.ids[index], start, stop, inherited))
            keys = [key for key in keys if key in overrides]
        for key in keys:
            entry = layout[key]
            array = self._shards.read_column(meta["shard"], key, meta["row"] + start, meta["row"] + stop)
            output[key] = torch.from_numpy(array).to(_TORCH_TYPES[entry["dtype"]]).reshape(count, *entry["shape"])
        return output

    def dataset(self) -> Any:
        """Return concatenated raw frames for a standalone cache.

        Returns:
            datasets.Dataset: All standalone Arrow shards, without episode keys.

        Raises:
            ValueError: A column overlay requires the episode-aware frames API.
        """
        if self._base is not None:
            raise ValueError("Column overlays require frames(), not a flattened dataset()")
        from datasets import Dataset, concatenate_datasets

        shards = [Dataset.from_file(str(self.path / f"frames-{index:05d}.arrow")) for index in range(self._shards.count)]
        return shards[0] if len(shards) == 1 else concatenate_datasets(shards)


class MemoryEpisodes(Sequence):
    """The ``ProcessedEpisodes`` interface over ``(embodiment, episode)`` pairs in memory.

    Args:
        episodes (Sequence): ``(embodiment, processed episode)`` pairs.
    """

    def __init__(self, episodes: Sequence[tuple[int, Mapping[str, torch.Tensor]]]) -> None:
        self.items = list(episodes)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]

    def embodiment(self, index: int) -> int:
        return int(self.items[index][0])

    def steps(self, index: int) -> int:
        return int(self.items[index][1]["applied_torque"].shape[0])

    def variants(self, index: int) -> int:
        return int(self.items[index][1]["applied_torque"].shape[1])

    def keys(self, index: int) -> set[str]:
        return set(self.items[index][1])

    def scalar(self, index: int, key: str, default: float | None = None) -> float | None:
        episode = self.items[index][1]
        return float(episode[key]) if key in episode else default

    def frames(self, index: int, start: int, stop: int, keys: Sequence[str]) -> dict[str, torch.Tensor]:
        episode = self.items[index][1]
        return {key: episode[key][start:stop] for key in keys}


def as_episode_store(
    episodes: ProcessedEpisodes | MemoryEpisodes | OnlineEpisodes | Sequence,
) -> ProcessedEpisodes | MemoryEpisodes | OnlineEpisodes:
    """Preserve episode stores and wrap in-memory processed episode pairs.

    Args:
        episodes (ProcessedEpisodes | MemoryEpisodes | OnlineEpisodes | Sequence):
            Existing store or sequence of ``(embodiment, tensor mapping)`` pairs.

    Returns:
        ProcessedEpisodes | MemoryEpisodes | OnlineEpisodes: Store interface
        without materializing online or memory-mapped episodes.
    """
    if isinstance(episodes, (ProcessedEpisodes, MemoryEpisodes, OnlineEpisodes)):
        return episodes
    return MemoryEpisodes(episodes)


class SampleIndex(Sequence):
    """``(episode, frame, variant)`` of every sample, computed from per-episode counts.

    It replaces a list of tuples, which needs about 100 bytes per sample. ``variant`` is
    -1 when a sample holds all variants of its frame (``group_variants``).

    Args:
        steps (Sequence[int]): Frames per episode.
        per_step (Sequence[int]): Samples per frame of each episode.
        grouped (bool): Whether samples hold all variants.
    """

    def __init__(self, steps: Sequence[int], per_step: Sequence[int], grouped: bool) -> None:
        self.steps = np.asarray(steps, dtype=np.int64)
        self.per_step = np.asarray(per_step, dtype=np.int64)
        self.grouped = grouped
        self.starts = np.concatenate(([0], np.cumsum(self.steps * self.per_step)))

    def __len__(self) -> int:
        return int(self.starts[-1])

    def __getitem__(self, item):
        if isinstance(item, slice):
            return [self[position] for position in range(*item.indices(len(self)))]
        item = int(item)
        if item < 0:
            item += len(self)
        if not 0 <= item < len(self):
            raise IndexError(item)
        episode = int(np.searchsorted(self.starts, item, side="right") - 1)
        local = item - int(self.starts[episode])
        per_step = int(self.per_step[episode])
        step, variant = divmod(local, per_step)
        return episode, step, -1 if self.grouped else variant

    def __iter__(self) -> Iterator[tuple[int, int, int]]:
        for episode, (steps, per_step) in enumerate(zip(self.steps.tolist(), self.per_step.tolist())):
            for step in range(steps):
                if self.grouped:
                    yield episode, step, -1
                else:
                    for variant in range(per_step):
                        yield episode, step, variant

    def episodes(self) -> np.ndarray:
        """Return the episode of every sample (vectorized)."""
        return np.repeat(np.arange(len(self.steps)), self.steps * self.per_step)
