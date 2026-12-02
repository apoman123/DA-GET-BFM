"""Measure the real pretraining entry point without editing its run configuration.

Uses the original model, precision, microbatch, accumulation, optimizer, and
workers. Only run length, output/logging destinations, checkpoint/evaluation
scheduling, and optional online implementation settings differ. All diagnostic
files must stay inside the repository. No existing training process is stopped.
"""

from __future__ import annotations

import argparse
import cProfile
import json
import os
import pstats
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest import mock

import torch
from transformers import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import train_physics_da_get as entry


class ThroughputMonitor(TrainerCallback):
    """Record steady training throughput, sampled GPU load, and allocator peaks.

    Attributes:
        output (Path): Workspace-local JSON result path.
        warmup (int): Nonnegative optimizer steps excluded from steady metrics.
        times (list[float]): Monotonic timestamps at completed optimizer steps.
        samples (list[tuple[float, float, float]]): Time, GPU utilization percent,
            and total device memory in MiB; sampled every 0.5 seconds.
        monitor_process (subprocess.Popen | None): Independent nvidia-smi process.
        telemetry_file (Any): Optional output handle for timestamped GPU samples.
        clock_offset (float): Seconds translating wall time to monotonic time.
        telemetry_error (str | None): First telemetry error, if querying fails.
        evaluating (bool): Whether prediction batches rather than optimizer steps
            are currently measured.
        evaluation_samples (int | None): Original bounded evaluation sample count.
    """

    def __init__(self, output: Path, warmup: int) -> None:
        """Configure diagnostic output and warmup exclusion.

        Args:
            output (Path): JSON file within the benchmark output directory.
            warmup (int): Nonnegative number of initial optimizer steps to omit.

        Returns:
            None: Initializes empty measurements without querying the GPU.
        """
        self.output = output
        self.warmup = warmup
        self.times: list[float] = []
        self.samples: list[tuple[float, float, float]] = []
        self.monitor_process: subprocess.Popen | None = None
        self.telemetry_file: Any = None
        self.clock_offset = time.perf_counter() - time.time()
        self.telemetry_error: str | None = None
        self.evaluating = False
        self.evaluation_samples: int | None = None

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Start measurements at the first training step.

        Args:
            args (TrainingArguments): Original device and training parameters.
            state (TrainerState): Current training state.
            control (TrainerControl): Unmodified Trainer flow control.
            **kwargs (Any): Additional callback objects provided by Trainer.

        Returns:
            None: Resets CUDA allocator peaks and starts optional GPU telemetry.
        """
        self.times = [time.perf_counter()]
        print(
            f"Benchmark device: {args.device}; CUDA available: {torch.cuda.is_available()}",
            flush=True,
        )
        if args.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(args.device)
            try:
                self.telemetry_file = self.output.with_suffix(".gpu.csv").open("w")
                self.monitor_process = subprocess.Popen(
                    [
                        "nvidia-smi",
                        "--query-gpu=timestamp,utilization.gpu,memory.used",
                        "--format=csv,noheader,nounits",
                        "-i",
                        "0",
                        "--loop-ms=500",
                    ],
                    stdout=self.telemetry_file,
                    stderr=subprocess.STDOUT,
                )
            except OSError as error:
                self.telemetry_error = str(error)

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Mark a completed optimizer step including its DataLoader waits.

        Args:
            args (TrainingArguments): Training settings.
            state (TrainerState): State after an optimizer step.
            control (TrainerControl): Unmodified Trainer flow control.
            **kwargs (Any): Additional callback objects provided by Trainer.

        Returns:
            None: Appends a wall-clock timestamp without synchronizing CUDA.
        """
        self.times.append(time.perf_counter())

    def on_prediction_step(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Mark evaluation batches when an explicitly bounded evaluation is active.

        Args:
            args (TrainingArguments): Unchanged evaluation batch/device settings.
            state (TrainerState): Current evaluation state.
            control (TrainerControl): Unmodified Trainer flow control.
            **kwargs (Any): Additional callback objects supplied by Trainer.

        Returns:
            None: Records a timestamp only in bounded evaluation mode.
        """
        if self.evaluating:
            self.times.append(time.perf_counter())

    def close(self) -> None:
        """Release the telemetry subprocess after normal completion or failure.

        Returns:
            None: Terminates nvidia-smi and closes its output file, if started.
            Repeated calls are safe and do not affect other GPU processes.
        """
        if self.monitor_process is not None and self.monitor_process.poll() is None:
            self.monitor_process.terminate()
            try:
                self.monitor_process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.monitor_process.kill()
                self.monitor_process.wait()
        if self.telemetry_file is not None:
            self.telemetry_file.close()

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Save steady throughput and measured memory after successful training.

        Args:
            args (TrainingArguments): Training settings, including batch and device.
            state (TrainerState): Final state after the diagnostic run.
            control (TrainerControl): Unmodified Trainer flow control.
            **kwargs (Any): Additional callback objects provided by Trainer.

        Returns:
            None: Stops telemetry, writes benchmark.json, and prints its metrics.

        Raises:
            OSError: The result file cannot be written.
        """
        self.close()
        if self.telemetry_file is not None:
            for line in self.output.with_suffix(".gpu.csv").read_text().splitlines():
                try:
                    stamp, load, memory = line.split(",")
                    moment = datetime.strptime(
                        stamp.strip(), "%Y/%m/%d %H:%M:%S.%f"
                    ).timestamp()
                    self.samples.append(
                        (moment + self.clock_offset, float(load), float(memory))
                    )
                except ValueError:
                    self.telemetry_error = line
        if not self.samples and args.device.type == "cuda":
            print(
                f"GPU telemetry unavailable: {self.telemetry_error}",
                file=sys.stderr,
                flush=True,
            )
        completed = len(self.times) - 1
        warmup = min(self.warmup, max(0, completed - 1))
        start, end = self.times[warmup], self.times[-1]
        seconds = end - start
        telemetry = [row for row in self.samples if start <= row[0] <= end]
        batch = (
            args.train_batch_size * args.gradient_accumulation_steps * args.world_size
        )
        sample_count = (completed - warmup) * batch
        if self.evaluating:
            batch = args.eval_batch_size * args.world_size
            sample_count = max(
                0, (self.evaluation_samples or completed * batch) - warmup * batch
            )
        metrics = {
            "evaluation_batches" if self.evaluating else "optimizer_steps": completed,
            "warmup_steps": warmup,
            "steady_seconds": seconds,
            "steady_samples_per_second": sample_count / seconds,
            "gpu_utilization_mean_percent": sum(row[1] for row in telemetry)
            / len(telemetry)
            if telemetry
            else None,
            "gpu_utilization_samples": len(telemetry),
            "gpu_telemetry_error": self.telemetry_error,
            "device_memory_peak_mib": max(
                (row[2] for row in self.samples), default=None
            ),
            "cuda_allocated_peak_mib": torch.cuda.max_memory_allocated(args.device)
            / 2**20
            if args.device.type == "cuda"
            else None,
            "cuda_reserved_peak_mib": torch.cuda.max_memory_reserved(args.device)
            / 2**20
            if args.device.type == "cuda"
            else None,
            "step_seconds": [
                right - left for left, right in zip(self.times[:-1], self.times[1:])
            ],
            "gpu_samples": self.samples,
        }
        self.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(
            "PRETRAINING_BENCHMARK "
            + json.dumps(
                {key: value for key, value in metrics.items() if key != "gpu_samples"}
            ),
            flush=True,
        )


def skip_evaluation(*args: Any, **kwargs: Any) -> dict[str, float]:
    """Omit the entry point's final full-corpus evaluation in diagnostic runs.

    Args:
        *args (Any): Unused positional evaluation arguments.
        **kwargs (Any): Unused keyword evaluation arguments.

    Returns:
        dict[str, float]: Empty metrics, without reading evaluation samples.
    """
    return {}


def skip_model_save(*args: Any, **kwargs: Any) -> None:
    """Avoid writing unused benchmark weights while retaining diagnostic results.

    Args:
        *args (Any): Unused model-save positional arguments.
        **kwargs (Any): Unused model-save keyword arguments.

    Returns:
        None: Does not create a model checkpoint or change model parameters.
    """


def main() -> None:
    """Run a bounded diagnostic using an independent copy of the training JSON.

    Returns:
        None: Writes diagnostic config, logs, metrics, and model under output-dir.
        The original training JSON, source data, and existing caches are retained.

    Raises:
        ValueError: Sizes are invalid or output-dir is outside the workspace.
        OSError: A diagnostic file cannot be read or written.
        RuntimeError: The actual training run fails, including CUDA OOM.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("training_config", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--window-frames", type=int)
    parser.add_argument("--samples-per-window", type=int)
    parser.add_argument("--offline-samples-per-window", type=int)
    parser.add_argument("--offline-cache-mb", type=int)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Benchmark processed Arrow data without editing the original training JSON.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Benchmark TorchInductor without editing the original config.",
    )
    parser.add_argument(
        "--compile-mode", choices=("default", "reduce-overhead"), default="default"
    )
    parser.add_argument(
        "--runtime-compile",
        action="store_true",
        help="Measure the automatic in-place online compiler used by run_pretraining.sh.",
    )
    parser.add_argument(
        "--save-model",
        action="store_true",
        help="Save diagnostic model weights; omitted by default to conserve disk.",
    )
    parser.add_argument(
        "--save-checkpoint",
        action="store_true",
        help="Write a complete final diagnostic checkpoint, including optimizer/RNG states.",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=0,
        help="Also benchmark this many held-out episodes with the unchanged eval batch size.",
    )
    parser.add_argument(
        "--eval-source", help="Optional exact source-name prefix for bounded evaluation"
    )
    parser.add_argument(
        "--profile-eval",
        action="store_true",
        help="Write a CPU evaluation profile; profiling overhead affects measured throughput.",
    )
    options = parser.parse_args()
    directory = options.output_dir.resolve()
    if (
        not directory.is_relative_to(ROOT)
        or options.steps < 1
        or not 0 <= options.warmup < options.steps
    ):
        raise ValueError(
            "output must be inside the workspace; require 0 <= warmup < steps"
        )
    config = json.loads(options.training_config.read_text(encoding="utf-8"))
    config.update(
        output_dir=str(directory),
        max_steps=options.steps,
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
        logging_steps=1,
        disable_tqdm=True,
        resume_from_checkpoint=None,
    )
    if options.save_checkpoint:
        config.update(save_strategy="steps", save_steps=options.steps)
    if options.window_frames is not None:
        config["online_window_frames"] = options.window_frames
    if options.samples_per_window is not None:
        config["online_samples_per_window"] = options.samples_per_window
    if options.offline:
        config.update(
            online_preprocessing=False,
            online_window_frames=0,
            online_samples_per_window=0,
        )
    if options.offline_samples_per_window is not None:
        config["offline_samples_per_window"] = options.offline_samples_per_window
    if options.offline_cache_mb is not None:
        config["offline_cache_mb"] = options.offline_cache_mb
    if options.compile:
        config.update(
            torch_compile=True,
            torch_compile_backend="inductor",
            torch_compile_mode=options.compile_mode,
        )
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "diagnostic-config.json"
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    monitor = ThroughputMonitor(directory / "benchmark.json", options.warmup)
    original = entry.PhysicsPretrainingTrainer

    def measured_trainer(*args: Any, **kwargs: Any) -> entry.PhysicsPretrainingTrainer:
        """Add measurement callbacks to the real Trainer instance.

        Args:
            *args (Any): Positional arguments from the training entry point.
            **kwargs (Any): Original Trainer options and optional callbacks.

        Returns:
            entry.PhysicsPretrainingTrainer: Original Trainer with telemetry added.
        """
        callbacks = list(kwargs.pop("callbacks", None) or [])
        if options.eval_episodes:
            evaluation = kwargs.get("eval_dataset")
            if evaluation is None or options.eval_episodes < 0:
                raise ValueError(
                    "bounded evaluation requires held-out episodes and a positive count"
                )
            candidates = list(range(len(evaluation.episodes)))
            if options.eval_source:
                candidates = [
                    index
                    for index in candidates
                    if evaluation.records[
                        evaluation.episodes.embodiment(index)
                    ].name.split("/")[0]
                    == options.eval_source
                ]
                if not candidates:
                    raise ValueError("No evaluation episodes match --eval-source")
            store = evaluation.episodes.subset(candidates[: options.eval_episodes])
            kwargs["eval_dataset"] = type(evaluation)(
                evaluation.records,
                store,
                evaluation.history_size,
                evaluation.include_probes,
                evaluation.group_variants,
            )
        trainer = original(*args, callbacks=[*callbacks, monitor], **kwargs)
        if not options.save_model and not options.save_checkpoint:
            trainer.save_model = skip_model_save
        # The entry point evaluates again unconditionally after training. This
        # bounded benchmark measures training, so omit that full-corpus pass.
        if not options.eval_episodes:
            trainer.evaluate = skip_evaluation
        else:
            original_evaluate = trainer.evaluate

            def evaluate_bounded(
                *eval_args: Any, **eval_kwargs: Any
            ) -> dict[str, float]:
                """Measure held-out episodes without altering their batch membership.

                Args:
                    *eval_args (Any): Original Trainer evaluation arguments.
                    **eval_kwargs (Any): Original Trainer evaluation options.

                Returns:
                    dict[str, float]: Trainer evaluation losses and timing metrics;
                    writes separate telemetry and peak-memory results.
                """
                monitor.evaluating = True
                monitor.evaluation_samples = len(trainer.eval_dataset)
                monitor.output = directory / "evaluation-benchmark.json"
                monitor.samples = []
                monitor.on_train_begin(trainer.args, trainer.state, trainer.control)
                try:
                    if options.profile_eval:
                        with cProfile.Profile() as profile:
                            result = original_evaluate(*eval_args, **eval_kwargs)
                        profile.dump_stats(str(directory / "evaluation.prof"))
                        with (directory / "evaluation-cpu.txt").open("w") as report:
                            pstats.Stats(profile, stream=report).sort_stats(
                                "cumulative"
                            ).print_stats(35)
                    else:
                        result = original_evaluate(*eval_args, **eval_kwargs)
                    monitor.on_train_end(trainer.args, trainer.state, trainer.control)
                    return result
                finally:
                    monitor.close()

            trainer.evaluate = evaluate_bounded
        return trainer

    try:
        with (
            mock.patch.object(entry, "PhysicsPretrainingTrainer", measured_trainer),
            mock.patch.object(sys, "argv", ["train_physics_da_get.py", str(path)]),
            mock.patch.dict(
                os.environ,
                {"PRETRAIN_COMPILE": "1" if options.runtime_compile else "0"},
            ),
        ):
            entry.main()
    finally:
        monitor.close()


if __name__ == "__main__":
    main()
