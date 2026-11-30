"""Bounded, opt-in profiling of pretraining input loading and device execution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments


class PretrainingProfiler(TrainerCallback):
    """Capture complete optimizer steps, including DataLoader waits.

    Attributes:
        steps (int): Positive number of active optimizer steps to record after
            one skipped step and one warmup step. Includes all microbatches.
        _profiler (Any | None): Active PyTorch profiler, released after capture.
        _elapsed (int): Completed optimizer steps since training began.
        _directory (Path | None): Per-rank output directory, set at train start.
    """

    def __init__(self, steps: int) -> None:
        """Configure a bounded capture without changing the training duration.

        Args:
            steps (int): Number of active optimizer steps; must be positive.

        Returns:
            None: Initializes callback state without starting the profiler.

        Raises:
            ValueError: steps is not positive.
        """
        if steps < 1:
            raise ValueError("profile_steps must be positive")
        self.steps = steps
        self._profiler: Any | None = None
        self._elapsed = 0
        self._directory: Path | None = None

    def _save_trace(self, profiler: Any) -> None:
        """Save a Chrome trace and CPU/device operator timing tables.

        Args:
            profiler (Any): Completed torch.profiler capture supplied by PyTorch.

        Returns:
            None: Writes trace.json and operators.txt under the per-rank output
            directory and prints its location. Short runs export partial traces.

        Raises:
            OSError: The output directory or a profiling file cannot be written.
        """
        directory = self._directory
        assert directory is not None
        directory.mkdir(parents=True, exist_ok=True)
        profiler.export_chrome_trace(str(directory / "trace.json"))
        averages = profiler.key_averages()
        tables = averages.table(sort_by="self_cpu_time_total", row_limit=40)
        if torch.profiler.ProfilerActivity.CUDA in profiler.activities:
            tables += "\n" + averages.table(sort_by="self_cuda_time_total", row_limit=40)
        (directory / "operators.txt").write_text(tables, encoding="utf-8")
        print(f"Pretraining profile: {directory}", flush=True)

    def on_train_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        """Start CPU profiling and CUDA profiling when training uses CUDA.

        Args:
            args (TrainingArguments): Trainer settings and selected device.
            state (TrainerState): Current training state, including resume state.
            control (TrainerControl): Unmodified Trainer flow control.
            **kwargs (Any): Additional callback objects supplied by Trainer.

        Returns:
            None: Starts a fresh bounded profiler and chooses per-rank output.
        """
        self._directory = Path(args.output_dir) / "profiler" / f"rank-{args.process_index}"
        self._elapsed = 0
        activities = [torch.profiler.ProfilerActivity.CPU]
        if args.device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        self._profiler = torch.profiler.profile(
            activities=activities,
            schedule=torch.profiler.schedule(wait=1, warmup=1, active=self.steps, repeat=1),
            on_trace_ready=self._save_trace,
        )
        self._profiler.start()

    def on_step_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        """Advance the profiler and release it once the capture is complete.

        Args:
            args (TrainingArguments): Current Trainer settings.
            state (TrainerState): State after a completed optimizer step.
            control (TrainerControl): Unmodified Trainer flow control.
            **kwargs (Any): Additional Trainer callback objects.

        Returns:
            None: Advances the recording schedule; training continues normally.
        """
        if self._profiler is not None:
            self._profiler.step()
            self._elapsed += 1
            if self._elapsed >= self.steps + 2:
                self._profiler.stop()
                self._profiler = None

    def on_train_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        """Close any partial recording when training ends early.

        Args:
            args (TrainingArguments): Current Trainer settings.
            state (TrainerState): Final training state.
            control (TrainerControl): Unmodified Trainer flow control.
            **kwargs (Any): Additional Trainer callback objects.

        Returns:
            None: Releases the profiler and saves any active partial capture.
        """
        if self._profiler is not None:
            self._profiler.stop()
            self._profiler = None
