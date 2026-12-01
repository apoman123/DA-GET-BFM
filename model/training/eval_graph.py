"""Replay loss-only evaluation without changing batch membership or reductions."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from model.training.transport import PackedPhysicsBatch


class PhysicsEvaluationGraph:
    """Capture a fixed-shape FP32 evaluation forward and component accumulation.

    Attributes:
        storage (PackedPhysicsBatch): Stable CUDA inputs grouped by dtype.
        inputs (dict[str, torch.Tensor]): Views read by the captured forward.
        names (tuple[str, ...]): Component order in the shared totals vector.
        totals (torch.Tensor): Shared ordinary CUDA accumulator, mutated by replay.
        graph (torch.cuda.CUDAGraph): Captured eager, no-grad evaluation workload.
        loss (torch.Tensor): Static scalar output, cloned for each caller.

    The graph reads parameter storage in place, so optimizer updates remain
    visible. The owning Trainer invalidates captures after storage/config changes
    and limits the number of cached shapes. Dropout and physics masking are off.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        batch: Mapping[str, torch.Tensor],
        names: tuple[str, ...] | None,
        totals: torch.Tensor | None,
    ) -> None:
        """Warm up and capture one batch shape outside autograd.

        Args:
            model (torch.nn.Module): CUDA pretraining model in evaluation mode;
                its original forward method is used without nested compilation.
            batch (Mapping[str, torch.Tensor]): CPU-validated CUDA input tensors.
            names (tuple[str, ...] | None): Existing component order, or None
                for the first capture of this evaluation stream.
            totals (torch.Tensor | None): Existing matching FP32 totals, or None
                to create a new persistent accumulator outside capture.

        Returns:
            None: Creates stable inputs and captures an evaluation graph. Warmup
            does not update totals; each subsequent run adds components once.

        Raises:
            ValueError: Model is training, inputs are not CUDA, or component
                names change across shapes.
            RuntimeError: CUDA capture or allocation fails, including OOM.
        """
        if (
            model.training
            or not batch
            or any(value.device.type != "cuda" for value in batch.values())
        ):
            raise ValueError("evaluation graphs require an eval model and CUDA tensors")
        self.storage = PackedPhysicsBatch(batch)
        device = next(iter(batch.values())).device
        self.inputs = self.storage.to(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(3):
                output = model.forward(**self.inputs, validate_inputs=False)
            self.names = tuple(output.loss_components)
            del output
        torch.cuda.current_stream(device).wait_stream(stream)
        if names is not None and names != self.names:
            raise ValueError(
                "evaluation component names must be identical across captures"
            )
        self.totals = (
            totals
            if totals is not None
            else torch.zeros(len(self.names), device=device)
        )
        self.graph = torch.cuda.CUDAGraph()
        # The DataLoader pinning thread can allocate pinned host storage while
        # this thread captures independent model work on its private stream.
        with (
            torch.no_grad(),
            torch.cuda.graph(
                self.graph, stream=stream, capture_error_mode="thread_local"
            ),
        ):
            output = model.forward(**self.inputs, validate_inputs=False)
            self.loss = output.loss
            self.totals.add_(
                torch.stack([output.loss_components[name] for name in self.names])
            )

    def run(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Refresh static data, replay evaluation, and retain an independent loss.

        Args:
            batch (Mapping[str, torch.Tensor]): Same tensor names, shapes, dtypes,
                and device as capture; values may change every call.

        Returns:
            torch.Tensor: Independent scalar loss. Mutates shared component
            totals once; the Trainer separately counts evaluated batches.

        Raises:
            KeyError: A captured input key is missing.
            RuntimeError: An input shape/device is incompatible or replay fails.
        """
        self.storage.copy_from(batch)
        self.graph.replay()
        return self.loss.clone()
