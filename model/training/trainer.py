"""Hugging Face ``Trainer`` that logs every auxiliary loss separately.

References:
    * ``transformers.Trainer``: Wolf et al., "Transformers: State-of-the-Art Natural
      Language Processing", EMNLP 2020 System Demonstrations, pp. 38-45, DOI
      10.18653/v1/2020.emnlp-demos.6. The subclass overrides ``_get_train_sampler``,
      ``compute_loss`` and ``log``; no Trainer code is copied.
    * ``torch.utils.data.WeightedRandomSampler``: PyTorch, Paszke et al., NeurIPS 2019,
      arXiv:1912.01703.
    * Temperature sampling of the weights (``model.training.sampling``): Conneau et al.,
      ACL 2020, DOI 10.18653/v1/2020.acl-main.747 (alpha = 0.3); Arivazhagan et al.,
      arXiv:1907.05019, 2019 (T = 5).
"""

from __future__ import annotations

import os
from collections import OrderedDict
from functools import partial
from typing import Any

import torch
from torch.utils.data import WeightedRandomSampler
from transformers import Trainer

from model.modeling_da_get import PHYSICS_GROUPS, prepare_physics_units
from model.training.compilation import compile_pretraining_model
from model.training.dataset import PhysicsDataCollator
from model.training.eval_graph import PhysicsEvaluationGraph
from model.training.eval_loading import evaluation_window_loader
from model.training.frame_store import ProcessedEpisodes
from model.training.online_store import OnlineEpisodes
from model.training.transport import PhysicsBatchView
from model.training.window_sampling import WindowEvaluationSampler, WindowGroupedSampler


class PhysicsPretrainingTrainer(Trainer):
    """Trainer for ``DaGetForPhysicsPretraining``.

    Besides the weighted total ``loss``, it logs the running mean of each task
    loss as ``loss_fk``, ``loss_fd``, ``loss_id``, ``loss_response``,
    ``loss_inverse_response``, ``loss_motor``, and ``loss_effect`` (and
    ``eval_loss_*`` during evaluation).

    With ``sample_weights`` (``model.training.sampling.temperature_weights``) the
    training samples are drawn with replacement in proportion to them instead of
    being shuffled uniformly (proposal D2).

    Attributes:
        sample_weights (torch.Tensor | None): Optional per-sample probabilities.
        online_samples_per_window (int): Nonnegative online locality group size.
        offline_samples_per_window (int): Nonnegative Arrow locality group size.
        offline_window_frames (int): Positive Arrow cache/sampler core window size.
        _compiled_execution (bool): Explicit or automatic model compilation is active.
        _runtime_compiled (bool): Automatic CUDA physics-model compilation is active.
        _cudagraph_training (bool): Single-device compilation needs stable used
            gradient storage across accumulated microbatches.
        _compiled_warmup_done (bool): The first real eager microbatch has run.
        _component_sums (dict): Per-phase, per-task detached device loss sums.
        _component_counts (dict): Per-phase numbers of accumulated batches.
        _eval_graphs (OrderedDict): At most two fixed-shape evaluation captures.
        _eval_graph_names (tuple[str, ...] | None): Captured component order.
        _eval_graph_totals (torch.Tensor | None): Shared device component totals.
        _eval_graph_batches (int): Number of replays since the last evaluation log.
        _eval_parameter_signature (tuple | None): Parameter storage and config
            fingerprint used to invalidate stale captures.
        _window_eval_loaders (dict[int, Any]): Persistent loaders by dataset identity.
    """

    def __init__(
        self, *args: Any, sample_weights: torch.Tensor | None = None,
        online_samples_per_window: int = 0, offline_samples_per_window: int | None = None,
        offline_window_frames: int = 128, offline_cache_mb: int = 256, **kwargs: Any,
    ) -> None:
        """Create the trainer; arguments are those of ``transformers.Trainer``.

        Args:
            *args (Any): ``transformers.Trainer`` arguments.
            sample_weights (torch.Tensor | None): Per-sample weights of the training set.
            online_samples_per_window (int): Nonnegative locality group size;
                zero retains the default or weighted sampler. Positive values
                require windowed online data and uniform sample weights.
            offline_samples_per_window (int | None): Optional locality group size;
                defaults to approximately 32 active windows for uniform Arrow training. Zero keeps the
                original sampler. All samples remain in each epoch.
            offline_window_frames (int): Positive Arrow core window size, default 128.
            offline_cache_mb (int): Nonnegative worker-local read-cache MiB, default 256.
            **kwargs (Any): ``transformers.Trainer`` keyword arguments.

        Returns:
            None: Initializes Trainer and device-side logging accumulators.
            Single-device reduce-overhead compilation retains used gradient
            buffers and starts with one eager microbatch to allocate them outside
            CUDA Graph capture. Unused parameter gradients remain None.

        Raises:
            ValueError: Window sampling settings are invalid or conflict with
                weighted sampling or the selected dataset.
        """
        super().__init__(*args, **kwargs)
        if isinstance(self.data_collator, PhysicsDataCollator):
            self.data_collator._pack_transport = True
        store = getattr(self.train_dataset, "episodes", None)
        runtime_compiled = compile_pretraining_model(
            self.model, self.args.device,
            enabled=(isinstance(store, (OnlineEpisodes, ProcessedEpisodes))
                     and isinstance(self.data_collator, PhysicsDataCollator)
                     and not self.args.torch_compile and not self.is_fsdp_enabled
                     and not self.is_deepspeed_enabled
                     and (self.args.world_size > 1 or self.args.n_gpu <= 1)),
            world_size=self.args.world_size,
        )
        self._compiled_execution = self.args.torch_compile or runtime_compiled
        self._runtime_compiled = runtime_compiled
        self._cudagraph_training = (runtime_compiled and self.args.world_size == 1) or (
            self.args.torch_compile and self.args.torch_compile_mode == "reduce-overhead"
            and self.args.world_size == 1
        )
        self.offline_window_frames = offline_window_frames
        if offline_samples_per_window is None:
            offline_samples_per_window = min(self._train_batch_size, max(8, (self._train_batch_size + 31) // 32)) if isinstance(store, ProcessedEpisodes) and sample_weights is None else 0
        if (isinstance(offline_samples_per_window, bool) or not isinstance(offline_samples_per_window, int)
                or not 0 <= offline_samples_per_window <= self._train_batch_size):
            raise ValueError("offline_samples_per_window must be an integer between zero and train batch size")
        if offline_samples_per_window and (not isinstance(store, ProcessedEpisodes) or sample_weights is not None):
            raise ValueError("offline locality requires processed Arrow data and uniform sampling")
        self.offline_samples_per_window = offline_samples_per_window
        if isinstance(store, ProcessedEpisodes):
            store.configure_read_windows(offline_window_frames, offline_cache_mb if offline_samples_per_window else 0)
        eval_store = getattr(self.eval_dataset, "episodes", None)
        if isinstance(eval_store, ProcessedEpisodes):
            eval_store.configure_read_windows(offline_window_frames, offline_cache_mb)
        self._compiled_warmup_done = False
        if self._cudagraph_training:
            self.model.zero_grad = partial(self.model.zero_grad, set_to_none=False)
        if self._compiled_execution and isinstance(self.data_collator, PhysicsDataCollator):
            for group in PHYSICS_GROUPS:
                prepare_physics_units(group, self.args.device, torch.float32)
            tokenizers = self.model.encoder.physics_tokenizers
            if tokenizers is not None:
                for tokenizer in tokenizers.values():
                    tokenizer.prepare_scales(self.args.device, torch.float32)
        self.sample_weights = sample_weights
        if isinstance(online_samples_per_window, bool) or not isinstance(online_samples_per_window, int) or online_samples_per_window < 0:
            raise ValueError("online_samples_per_window must be a nonnegative integer")
        self.online_samples_per_window = online_samples_per_window
        if online_samples_per_window:
            store = getattr(self.train_dataset, "episodes", None)
            if not isinstance(store, OnlineEpisodes) or not store.window_frames:
                raise ValueError("online_samples_per_window requires windowed online data")
            if sample_weights is not None:
                raise ValueError("window sampling requires sampling_alpha=null (uniform sampling)")
            if online_samples_per_window > self._train_batch_size:
                raise ValueError("online_samples_per_window must not exceed the train batch size")
        self._component_sums: dict[str, dict[str, torch.Tensor]] = {
            "train": {},
            "eval": {},
        }
        self._component_counts = {"train": 0, "eval": 0}
        self._eval_graphs: OrderedDict[tuple, PhysicsEvaluationGraph] = OrderedDict()
        self._eval_graph_names: tuple[str, ...] | None = None
        self._eval_graph_totals: torch.Tensor | None = None
        self._eval_graph_batches = 0
        self._eval_parameter_signature: tuple | None = None
        self._window_eval_loaders: dict[int, Any] = {}

    def _offline_worker_context(self, loader: Any) -> Any:
        """Start offline CUDA workers without inheriting Arrow or CUDA thread locks.

        Args:
            loader (Any): Prepared Trainer DataLoader, not yet iterated.

        Returns:
            Any: Same loader, using spawn for offline CUDA workers unless an
            explicit context is configured. Worker count and prefetch are unchanged.
        """
        base = getattr(loader, "base_dataloader", loader)
        store = getattr(getattr(base, "dataset", None), "episodes", None)
        if (self.args.device.type == "cuda" and isinstance(store, ProcessedEpisodes)
                and base.num_workers > 0 and getattr(base, "_iterator", None) is None):
            base.multiprocessing_context = (
                getattr(self.args, "dataloader_multiprocessing_context", None) or "spawn"
            )
        return loader

    def get_train_dataloader(self) -> Any:
        """Build the original training loader with safe offline CUDA worker startup.

        Returns:
            Any: Trainer/Accelerate loader with unchanged sampler, batch size,
            sharding, and collator. Offline CUDA workers start via spawn.

        Raises:
            ValueError: The dataset or worker configuration is invalid.
        """
        return self._offline_worker_context(super().get_train_dataloader())

    def get_eval_dataloader(self, eval_dataset: Any = None) -> Any:
        """Transfer evaluation windows while keeping original model microbatches.

        Args:
            eval_dataset (Any): Optional evaluation dataset or named dataset;
                None uses the configured evaluation data.

        Returns:
            Any: Original Trainer loader for unsupported modes, otherwise a
            window transport loader yielding the exact original microbatches.
            Workers, prefetch factor, precision, and logical batch size are unchanged.

        Raises:
            ValueError: Evaluation data or loader settings are invalid.
            RuntimeError: Worker or device preparation fails.
        """
        dataset = self.eval_dataset if eval_dataset is None else eval_dataset
        if isinstance(dataset, str):
            dataset = self.eval_dataset[dataset]
        store = getattr(dataset, "episodes", None)
        use_windows = (
            self._runtime_compiled and self.args.world_size == 1
            and (isinstance(store, ProcessedEpisodes)
                 or isinstance(store, OnlineEpisodes) and store.window_frames)
            and self.args.prediction_loss_only and self.compute_metrics is None
            and not self.args.bf16 and not self.args.fp16
            and not self.data_collator.settings.include_graphs
            and self.args.dataloader_num_workers > 0
            and getattr(self.args, "dataloader_in_order", True)
            and not self.args.dataloader_drop_last
        )
        if not use_windows:
            return self._offline_worker_context(super().get_eval_dataloader(eval_dataset))
        key = id(dataset)
        if not self.args.dataloader_persistent_workers or key not in self._window_eval_loaders:
            self._window_eval_loaders[key] = evaluation_window_loader(self, dataset)
        return self._window_eval_loaders[key]

    def evaluate(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        """Evaluate with graph captures invalidated after storage or config changes.

        Args:
            *args (Any): Positional arguments accepted by Trainer.evaluate.
            **kwargs (Any): Trainer evaluation dataset, metric prefix, and options.

        Returns:
            dict[str, float]: Original Trainer evaluation metrics. Reuses captures
            across ordinary in-place optimizer updates and keeps at most two shapes.

        Raises:
            RuntimeError: Model evaluation or CUDA allocation/capture fails.
        """
        if self._runtime_compiled:
            signature = (
                tuple((id(parameter), parameter.data_ptr(), parameter.dtype, tuple(parameter.shape))
                      for parameter in self.model.parameters()),
                self.model.config.to_json_string(use_diff=False),
            )
            if signature != self._eval_parameter_signature:
                self._eval_graphs.clear()
                self._eval_graph_names = None
                self._eval_graph_totals = None
                self._eval_graph_batches = 0
            self._eval_parameter_signature = signature
        return super().evaluate(*args, **kwargs)

    def prediction_step(
        self, model: torch.nn.Module, inputs: dict[str, Any],
        prediction_loss_only: bool, ignore_keys: list[str] | None = None,
    ) -> tuple[torch.Tensor | None, Any, Any]:
        """Replay unchanged loss-only FP32 evaluation batches with bounded CUDA graphs.

        Args:
            model (torch.nn.Module): Prepared evaluation model.
            inputs (dict[str, Any]): Collator batch transferred by Accelerate.
            prediction_loss_only (bool): Whether only scalar losses are requested.
            ignore_keys (list[str] | None): Optional output keys ignored by Trainer.

        Returns:
            tuple[torch.Tensor | None, Any, Any]: Original prediction-step contract.
            The fast path returns an independent loss and None predictions/labels;
            full predictions and unsupported modes retain Trainer's implementation.

        Raises:
            ValueError: Captured component layout is inconsistent.
            RuntimeError: CUDA capture, replay, or allocation fails.
        """
        use_graph = (
            self._runtime_compiled and self.args.world_size == 1
            and prediction_loss_only and not model.training
            and not self.args.bf16 and not self.args.fp16
            and os.environ.get("PRETRAIN_EVAL_GRAPHS", "1") != "0"
            and isinstance(self.data_collator, PhysicsDataCollator)
            and (isinstance(inputs, PhysicsBatchView) or all(torch.is_tensor(value) for value in inputs.values()))
        )
        if not use_graph:
            return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys)
        if isinstance(inputs, PhysicsBatchView):
            key = inputs.signature
        else:
            inputs = self._prepare_inputs(inputs)
            key = tuple((name, tuple(value.shape), value.dtype, value.device) for name, value in inputs.items())
        with torch.no_grad(), self.compute_loss_context_manager():
            if key not in self._eval_graphs:
                graph = PhysicsEvaluationGraph(
                    self.model, inputs, self._eval_graph_names, self._eval_graph_totals,
                )
                self._eval_graph_names, self._eval_graph_totals = graph.names, graph.totals
                self._eval_graphs[key] = graph
                while len(self._eval_graphs) > 2:
                    self._eval_graphs.popitem(last=False)
            self._eval_graphs.move_to_end(key)
            loss = self._eval_graphs[key].run(inputs)
            self._eval_graph_batches += 1
        return loss, None, None

    def _get_train_sampler(self, *args: Any, **kwargs: Any) -> torch.utils.data.Sampler | None:
        """Select window locality, weighted sampling, or Trainer's default.

        Args:
            *args (Any): Optional dataset passed by the installed Trainer version.
            **kwargs (Any): Optional train_dataset keyword supplied by Trainer.

        Returns:
            torch.utils.data.Sampler | None: Uniform window sampler when enabled,
            otherwise the existing weighted/default sampler. Accelerate shards
            the resulting batches across ranks normally.
        """
        if self.offline_samples_per_window:
            dataset = args[0] if args else kwargs.get("train_dataset", self.train_dataset)
            dataset = self.train_dataset if dataset is None else dataset
            return WindowGroupedSampler(
                dataset.index, self.offline_window_frames, self.offline_samples_per_window,
                self._train_batch_size,
                int(self.args.data_seed if self.args.data_seed is not None else self.args.seed),
                lanes=max(1, self.args.dataloader_num_workers) * self.args.world_size,
            )
        if self.online_samples_per_window:
            dataset = args[0] if args else kwargs.get("train_dataset", self.train_dataset)
            dataset = self.train_dataset if dataset is None else dataset
            return WindowGroupedSampler(
                dataset.index, dataset.episodes.window_frames,
                self.online_samples_per_window, self._train_batch_size,
                int(self.args.data_seed if self.args.data_seed is not None else self.args.seed),
                lanes=max(1, self.args.dataloader_num_workers) * self.args.world_size,
            )
        if self.sample_weights is None:
            return super()._get_train_sampler(*args, **kwargs)
        generator = torch.Generator().manual_seed(int(self.args.seed))
        return WeightedRandomSampler(self.sample_weights, num_samples=len(self.sample_weights), replacement=True, generator=generator)

    def _get_eval_sampler(self, eval_dataset: Any) -> torch.utils.data.Sampler | None:
        """Preserve evaluation batch membership while avoiding duplicate window work.

        Args:
            eval_dataset (Any): Dataset supplied by Trainer for evaluation or prediction.

        Returns:
            torch.utils.data.Sampler | None: Worker-affine batch ordering only
            for windowed online, loss-only evaluation without custom metrics.
            Other evaluation and prediction paths keep Trainer's original order.
        """
        store = getattr(eval_dataset, "episodes", None)
        if (isinstance(store, OnlineEpisodes) and store.window_frames
                and self.args.prediction_loss_only and self.compute_metrics is None):
            sampler = WindowEvaluationSampler(
                eval_dataset.index, store.window_frames, self.args.eval_batch_size,
                max(1, self.args.dataloader_num_workers) * self.args.world_size,
            )
            store.prefetch_plan = sampler.prefetch_plan()
            store.prefetch_rank = self.args.process_index
            store.prefetch_world_size = self.args.world_size
            return sampler
        return super()._get_eval_sampler(eval_dataset)

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        """Compute loss and accumulate detached components on their device.

        Args:
            model (torch.nn.Module): Model returning loss and loss_components.
            inputs (dict[str, Any]): Collated input batch.
            return_outputs (bool): Whether to return the model output too.
            num_items_in_batch (torch.Tensor | int | None): Optional Trainer
                item count; component logging retains its batch-mean reduction.

        Returns:
            torch.Tensor | tuple: Differentiable loss, optionally with output.
            Logging sums retain no autograd graph or per-batch host copies.
            Batches from PhysicsDataCollator have already passed CPU value
            validation, so the encoder retains shape checks without GPU waits.

        Raises:
            ValueError: The model rejects an invalid input or task configuration.
        """
        if isinstance(self.data_collator, PhysicsDataCollator):
            inputs = {**inputs, "validate_inputs": False}
        if self._compiled_execution:
            # Each accumulated microbatch has its own completed forward/backward
            # lifetime, even before the optimizer updates the parameters.
            torch.compiler.cudagraph_mark_step_begin()
        if self._cudagraph_training and model.training and not self._compiled_warmup_done:
            # One real eager microbatch allocates only the gradients actually
            # used by these tasks. It contributes normally to accumulation.
            outputs = self.model.forward(**inputs)
            self._compiled_warmup_done = True
        else:
            outputs = model(**inputs)
        phase = "train" if model.training else "eval"
        for name, value in (outputs.loss_components or {}).items():
            sums = self._component_sums[phase]
            detached = value.detach()
            sums[name] = sums[name] + detached if name in sums else detached.clone()
        self._component_counts[phase] += 1
        return (outputs.loss, outputs) if return_outputs else outputs.loss

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        """Copy accumulated component means to the host only when logging.

        Args:
            logs (dict[str, float]): Metrics updated with batch-mean components.
            start_time (float | None): Optional Trainer timing origin.

        Returns:
            None: Emits metrics through Trainer and clears phase accumulators.
            Components are copied together to avoid one CUDA sync per task.
            FD sufficient statistics additionally produce per-process valid-label
            losses, label counts over the logging interval, and coverage ratios.
        """
        phase, prefix = ("eval", "eval_loss_") if "eval_loss" in logs else ("train", "loss_")
        if phase == "train" and "loss" not in logs:
            return super().log(logs, start_time)
        if phase == "eval" and self._eval_graph_batches:
            sums = self._component_sums[phase]
            for index, name in enumerate(self._eval_graph_names):
                value = self._eval_graph_totals[index].clone()
                sums[name] = sums[name] + value if name in sums else value
            self._component_counts[phase] += self._eval_graph_batches
            self._eval_graph_batches = 0
            self._eval_graph_totals.zero_()
        count = self._component_counts[phase]
        if count:
            components = self._component_sums[phase]
            if components:
                totals = torch.stack(list(components.values())).cpu().tolist()
                means = [value / count for value in totals]
                values = dict(zip(components, means))
                for name, value in values.items():
                    if not name.startswith("fd_stat_"):
                        logs[f"{prefix}{name}"] = round(value, 6)
                from model.training.fd_logging import summarize_fd_statistics

                logs.update(summarize_fd_statistics(values, count, "eval_" if phase == "eval" else ""))
        self._component_sums[phase] = {}
        self._component_counts[phase] = 0
        return super().log(logs, start_time)
