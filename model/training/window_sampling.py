"""Shuffle all training samples while reusing physics windows within batches."""

from __future__ import annotations

import heapq
import math
import random
from collections.abc import Iterator
from itertools import pairwise

import numpy as np
import torch
from torch.utils.data import Sampler

from model.training.frame_store import SampleIndex


class WindowGroupedSampler(Sampler[int]):
    """Visit each sample once per epoch, mixing shuffled window streams.

    Attributes:
        index (SampleIndex): Compact per-episode sample layout.
        window_frames (int): Positive number of frames per physics core window.
        samples_per_window (int): Positive consecutive samples drawn from a
            window before rotating to another active window.
        batch_size (int): Positive training microbatch size; controls the number
            of active windows, not the number of samples in an epoch.
        lanes (int): Positive worker/rank lanes; each lane owns separate windows.
        seed (int): Base seed shared by ranks before Accelerate shards batches.
        epoch (int): Nonnegative epoch, added to seed for deterministic shuffling.
        _starts (np.ndarray): Cumulative window counts per episode, int64.

    The marginal sample counts are unchanged, but samples within a microbatch
    are correlated. Accelerate handles rank sharding and its usual final-batch
    padding. No per-frame permutation of the entire corpus is allocated.
    """

    def __init__(
        self,
        index: SampleIndex,
        window_frames: int,
        samples_per_window: int,
        batch_size: int,
        seed: int,
        lanes: int = 1,
    ) -> None:
        """Configure locality without loading trajectories or computing physics.

        Args:
            index (SampleIndex): Dataset sample layout, including action variants.
            window_frames (int): Positive core frame count matching the store.
            samples_per_window (int): Positive samples per window visit, at most
                batch_size. Values above one change within-batch correlations.
            batch_size (int): Positive microbatch size before rank sharding.
            seed (int): Deterministic base seed, normally Trainer's data seed.
            lanes (int): Positive rank-count times worker-count (one for a
                synchronous loader). Round-robin batches revisit each lane's
                windows in the same DataLoader worker, avoiding duplicate physics.

        Returns:
            None: Builds episode-level cumulative counts only.

        Raises:
            ValueError: Sizes are nonpositive or samples_per_window exceeds batch_size.
        """
        if min(window_frames, samples_per_window, batch_size, lanes) < 1:
            raise ValueError("window and sampling sizes must be positive")
        if samples_per_window > batch_size:
            raise ValueError(
                "online_samples_per_window must not exceed the train batch size"
            )
        self.index = index
        self.window_frames = window_frames
        self.samples_per_window = samples_per_window
        self.batch_size = batch_size
        self.seed = seed
        self.lanes = lanes
        self.epoch = 0
        counts = (index.steps + window_frames - 1) // window_frames
        self._starts = np.concatenate(([0], counts.cumsum()))

    def set_epoch(self, epoch: int) -> None:
        """Choose an epoch's deterministic sample order.

        Args:
            epoch (int): Nonnegative epoch supplied by Accelerate or the caller.

        Returns:
            None: Updates the seed offset for subsequent iterations.

        Raises:
            ValueError: epoch is negative.
        """
        if epoch < 0:
            raise ValueError("epoch must be nonnegative")
        self.epoch = epoch

    def __len__(self) -> int:
        """Return the number of samples yielded before distributed batch padding.

        Returns:
            int: Total dataset samples; every sample appears exactly once.
        """
        return len(self.index)

    def __iter__(self) -> Iterator[int]:
        """Mix small shuffled window permutations without replacement.

        Returns:
            Iterator[int]: Global dataset indices in reproducible epoch order.
            Storage scales with the window count and a few active windows.
        """
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        visits = random.Random(self.seed + self.epoch)
        windows = iter(
            torch.randperm(int(self._starts[-1]), generator=generator).tolist()
        )

        def next_window() -> Iterator[int] | None:
            """Construct the next window's shuffled sample iterator.

            Returns:
                Iterator[int] | None: One window's indices, or None after all
                windows have been assigned. Advances the shared CPU RNG.
            """
            identity = next(windows, None)
            if identity is None:
                return None
            episode = int(np.searchsorted(self._starts, identity, side="right") - 1)
            frame = (identity - int(self._starts[episode])) * self.window_frames
            count = min(self.window_frames, int(self.index.steps[episode]) - frame)
            width = int(self.index.per_step[episode])
            first = int(self.index.starts[episode]) + frame * width
            return iter(
                (torch.randperm(count * width, generator=generator) + first).tolist()
            )

        width = math.ceil(self.batch_size / self.samples_per_window)
        pools = [[next_window() for _ in range(width)] for _ in range(self.lanes)]
        # Standard DataLoader assignment is round-robin by batch. Accelerate
        # shards that batch stream by rank, so rank*worker lanes preserve ownership.
        while any(stream is not None for pool in pools for stream in pool):
            for pool in pools:
                produced = 0
                while produced < self.batch_size and any(
                    stream is not None for stream in pool
                ):
                    # Stagger window exhaustion. Visiting every window equally
                    # in each batch makes workers replace all windows together,
                    # emptying the prefetch queue periodically.
                    position = visits.randrange(width)
                    stream = pool[position]
                    if stream is None:
                        continue
                    for _ in range(
                        min(self.samples_per_window, self.batch_size - produced)
                    ):
                        sample = next(stream, None)
                        if sample is None:
                            pool[position] = next_window()
                            break
                        produced += 1
                        yield sample


class WindowEvaluationSampler(Sampler[int]):
    """Assign intact sequential evaluation batches to worker-owned windows.

    Attributes:
        index (SampleIndex): Evaluation sample layout.
        batch_size (int): Unchanged positive evaluation microbatch size.
        window_frames (int): Positive core-window length used by the episode store.
        _lanes (list[list[tuple[int, int]]]): Per-worker/rank batch-ID ranges,
            assigned by physics window and balanced by total batch count.

    Only batch order changes: every full batch retains its original sample
    membership and order, and the partial final batch remains last. This keeps
    batch-mean loss reductions intact. Use only for loss-only evaluation, since
    predictions would follow the reordered batches. Final uneven lane tails can
    lose worker affinity without changing coverage or batch boundaries.
    """

    def __init__(
        self, index: SampleIndex, window_frames: int, batch_size: int, lanes: int
    ) -> None:
        """Build a compact schedule of evaluation batch ranges.

        Args:
            index (SampleIndex): Original ordered sample layout.
            window_frames (int): Positive physics window size matching the store.
            batch_size (int): Positive evaluation microbatch size.
            lanes (int): Positive rank count times worker count, or one.

        Returns:
            None: Assigns whole windows' batch ranges to lanes without reading data.

        Raises:
            ValueError: A window, batch, or lane count is nonpositive.
        """
        if min(window_frames, batch_size, lanes) < 1:
            raise ValueError("window, batch, and lane sizes must be positive")
        self.index = index
        self.batch_size = batch_size
        self.window_frames = window_frames
        self._lanes: list[list[tuple[int, int]]] = [[] for _ in range(lanes)]
        loads = [(0, lane) for lane in range(lanes)]
        heapq.heapify(loads)
        full_batches = len(index) // batch_size
        for episode, steps in enumerate(index.steps.tolist()):
            width = int(index.per_step[episode])
            base = int(index.starts[episode])
            for start in range(0, steps, window_frames):
                left = (base + start * width + batch_size - 1) // batch_size
                right = min(
                    full_batches,
                    (base + min(steps, start + window_frames) * width + batch_size - 1)
                    // batch_size,
                )
                if left >= right:
                    continue
                load, lane = heapq.heappop(loads)
                self._lanes[lane].append((left, right))
                heapq.heappush(loads, (load + right - left, lane))

    def prefetch_plan(self) -> list[dict[tuple[int, int], tuple[int, int]]]:
        """Link consecutive windows assigned to each rank/worker lane.

        Returns:
            list[dict[tuple[int, int], tuple[int, int]]]: One next-window map per
            lane. A node contains the episode's view index and core-window ID.
            Short final uneven lane tails may ignore hints without affecting data.
        """
        plans = []
        for ranges in self._lanes:
            nodes = []
            for left, _ in ranges:
                episode, frame, _ = self.index[left * self.batch_size]
                nodes.append((episode, frame // self.window_frames))
            plans.append(dict(pairwise(nodes)))
        return plans

    def __len__(self) -> int:
        """Return all evaluation samples before distributed final-batch padding.

        Returns:
            int: Original dataset length, with no dropped or repeated samples.
        """
        return len(self.index)

    def __iter__(self) -> Iterator[int]:
        """Visit worker-affine full batches and append the original partial batch.

        Returns:
            Iterator[int]: Reordered sample indices preserving every original
            batch's membership and within-batch ordering.
        """
        streams = [
            iter(batch for left, right in ranges for batch in range(left, right))
            for ranges in self._lanes
        ]
        active = list(streams)
        while active:
            remaining = []
            for stream in active:
                batch = next(stream, None)
                if batch is not None:
                    yield from range(
                        batch * self.batch_size, (batch + 1) * self.batch_size
                    )
                    remaining.append(stream)
            active = remaining
        yield from range(
            len(self.index) // self.batch_size * self.batch_size, len(self.index)
        )
