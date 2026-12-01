"""Transfer complete physics windows while preserving evaluation microbatches."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import pairwise
from typing import Any

from torch.utils.data import DataLoader, Sampler

from model.training.frame_store import SampleIndex
from model.training.online_store import OnlineEpisodes
from model.training.transport import (
    PackedEvaluationBlock,
    PackedPhysicsBatch,
    PhysicsBatchView,
)
from model.training.window_sampling import WindowEvaluationSampler


class EvaluationWindowBatches(Sampler[list[int]]):
    """Group intact original evaluation batches into window-sized worker messages.

    Attributes:
        index (SampleIndex): Original sample layout.
        logical_batch_size (int): Positive unchanged model evaluation batch size.
        batch_size (int): Window frame count used for transport bookkeeping only.
        drop_last (bool): Always False; all original samples are preserved.
        ranges (list[tuple[int, int]]): Original full-batch ID ranges by window,
            followed by the optional original partial batch.
    """

    def __init__(self, index: SampleIndex, window_frames: int, batch_size: int) -> None:
        """Build compact transport ranges without changing model batch membership.

        Args:
            index (SampleIndex): Evaluation samples in their original order.
            window_frames (int): Positive core window size matching online storage.
            batch_size (int): Positive original evaluation microbatch size.

        Returns:
            None: Builds window-level metadata only; reads no trajectories.

        Raises:
            ValueError: Window or batch size is nonpositive.
        """
        schedule = WindowEvaluationSampler(index, window_frames, batch_size, 1)
        self.index = index
        self.logical_batch_size = batch_size
        self.batch_size = window_frames
        self.drop_last = False
        self.ranges = list(schedule._lanes[0])
        if len(index) % batch_size:
            tail = len(index) // batch_size
            self.ranges.append((tail, tail + 1))

    def __len__(self) -> int:
        """Return transport messages, rather than model evaluation steps.

        Returns:
            int: Number of window messages including an optional final partial batch.
        """
        return len(self.ranges)

    def __iter__(self) -> Iterator[list[int]]:
        """Yield window messages containing consecutive original batches.

        Returns:
            Iterator[list[int]]: All original sample indices exactly once.
        """
        for left, right in self.ranges:
            yield list(
                range(
                    left * self.logical_batch_size,
                    min(len(self.index), right * self.logical_batch_size),
                )
            )

    def prefetch_plan(self, lanes: int) -> list[dict[tuple[int, int], tuple[int, int]]]:
        """Describe each worker's next window for bounded CPU lookahead.

        Args:
            lanes (int): Positive worker count for this single-device loader.

        Returns:
            list[dict]: Window-node links per worker, where a node is a view
            episode index and a core-window ID. Final partial batches are included.

        Raises:
            ValueError: lanes is nonpositive.
        """
        if lanes < 1:
            raise ValueError("worker lanes must be positive")
        plans = []
        for lane in range(lanes):
            nodes = []
            for left, _ in self.ranges[lane::lanes]:
                episode, frame, _ = self.index[left * self.logical_batch_size]
                nodes.append((episode, frame // self.batch_size))
            plans.append(dict(pairwise(nodes)))
        return plans


class EvaluationWindowCollator:
    """Collate each unchanged model batch, then join only their transport bytes.

    Attributes:
        collator (Any): Original PhysicsDataCollator, including its RNG behavior.
        batch_size (int): Positive unchanged evaluation model batch size.
    """

    def __init__(self, collator: Any, batch_size: int) -> None:
        """Retain the original collator and model batch size.

        Args:
            collator (Any): Original physics collator callable.
            batch_size (int): Positive model microbatch size.

        Returns:
            None: Initializes transport-only grouping.
        """
        self.collator, self.batch_size = collator, batch_size

    def __call__(self, samples: list[dict[str, Any]]) -> PackedEvaluationBlock:
        """Call the original collator separately for every original microbatch.

        Args:
            samples (list[dict[str, Any]]): Consecutive original batch samples
                from one window message, including a possible final partial batch.

        Returns:
            PackedEvaluationBlock: Original per-batch tensors packed in one storage.

        Raises:
            ValueError: Samples violate the original physics collator's validation.
        """
        batches = []
        for start in range(0, len(samples), self.batch_size):
            batch = self.collator(samples[start : start + self.batch_size])
            batches.append(
                batch
                if isinstance(batch, PackedPhysicsBatch)
                else PackedPhysicsBatch(batch)
            )
        return PackedEvaluationBlock(batches)


class EvaluationWindowLoader:
    """Expose original evaluation batches from larger worker/transfer messages.

    Attributes:
        loader (Any): Accelerate-prepared single-device window DataLoader.
        dataset (Any): Original full evaluation dataset.
        batch_size (int): Unchanged original model evaluation microbatch size.
    """

    def __init__(self, loader: Any, dataset: Any, batch_size: int) -> None:
        """Retain logical model step counts around the transport loader.

        Args:
            loader (Any): Prepared window transport loader.
            dataset (Any): Original sample-indexed evaluation dataset.
            batch_size (int): Original positive evaluation microbatch size.

        Returns:
            None: Stores references without consuming data or allocating GPU tensors.
        """
        self.loader, self.dataset, self.batch_size = loader, dataset, batch_size

    def __len__(self) -> int:
        """Return the original number of model evaluation steps.

        Returns:
            int: Original ceiling of sample count divided by evaluation batch size.
        """
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[PhysicsBatchView]:
        """Yield each unchanged batch with correct final-sample metric trimming.

        Returns:
            Iterator[PhysicsBatchView]: Original model batches in original order.
            Accelerate sees end_of_dataloader only for the final logical batch,
            preserving loss weighting when the final batch is partial.
        """
        for block in self.loader:
            final_block = self.loader.end_of_dataloader
            for position, batch in enumerate(block):
                self.loader.end_of_dataloader = (
                    final_block and position == len(block) - 1
                )
                self.loader.remainder = len(self.dataset) % self.batch_size
                yield batch
            self.loader.end_of_dataloader = final_block


def evaluation_window_loader(trainer: Any, dataset: Any) -> EvaluationWindowLoader:
    """Prepare window transport with unchanged workers, prefetch, and model batches.

    Args:
        trainer (Any): Single-device FP32 physics Trainer with original arguments.
        dataset (Any): Online-window or processed Arrow evaluation dataset.

    Returns:
        EvaluationWindowLoader: Logical batches identical to ordinary evaluation.
        CPU window results are transferred together, without increasing model
        microbatch size or allocating a full-corpus cache.

    Raises:
        ValueError: Dataset or DataLoader settings are invalid.
        RuntimeError: Worker, device preparation, or allocation fails.
    """
    from accelerate.data_loader import prepare_data_loader

    args = trainer.args
    sampler = EvaluationWindowBatches(
        dataset.index,
        dataset.episodes.window_frames
        if isinstance(dataset.episodes, OnlineEpisodes)
        else 128,
        args.eval_batch_size,
    )
    if isinstance(dataset.episodes, OnlineEpisodes):
        dataset.episodes.prefetch_plan = sampler.prefetch_plan(
            max(1, args.dataloader_num_workers)
        )
        dataset.episodes.prefetch_rank, dataset.episodes.prefetch_world_size = 0, 1
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=EvaluationWindowCollator(
            trainer.data_collator, args.eval_batch_size
        ),
        num_workers=args.dataloader_num_workers,
        pin_memory=args.dataloader_pin_memory,
        persistent_workers=args.dataloader_persistent_workers,
        prefetch_factor=args.dataloader_prefetch_factor,
        multiprocessing_context=getattr(
            args, "dataloader_multiprocessing_context", None
        )
        or (
            "spawn"
            if args.device.type == "cuda"
            and not isinstance(dataset.episodes, OnlineEpisodes)
            else None
        ),
    )
    prepared = prepare_data_loader(
        loader,
        device=args.device,
        num_processes=1,
        process_index=0,
        put_on_device=True,
        even_batches=False,
        non_blocking=trainer.accelerator.dataloader_config.non_blocking,
    )
    return EvaluationWindowLoader(prepared, dataset, args.eval_batch_size)
