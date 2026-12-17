"""Pretrain the GET encoder with the auxiliary physics tasks using the HF Trainer.

Examples::

    # Synthetic, domain-randomized data for three Unitree robots
    uv run python scripts/download_urdfs.py
    uv run python scripts/train_physics_da_get.py \\
        --data_config configs/data/synthetic_unitree.json \\
        --output_dir runs/synthetic --max_steps 2000 --per_device_train_batch_size 64

    # Recorded Unitree G1 teleoperation data from the Hugging Face Hub, mixed
    # with synthetic data
    uv run python scripts/train_physics_da_get.py \\
        --data_config configs/data/g1_hub_plus_synthetic.json --output_dir runs/g1

Every ``transformers.TrainingArguments`` option works (``--learning_rate``,
``--push_to_hub``, ...). A single JSON file with all arguments can be passed
instead of flags. The trainer and argument parser are Hugging Face Transformers' (Wolf
et al., EMNLP 2020 System Demonstrations, DOI 10.18653/v1/2020.emnlp-demos.6).

The hub example reads ``unitreerobotics/G1_Dex3_ToastedBread_Dataset`` (Unitree Robotics,
Apache-2.0, https://huggingface.co/datasets/unitreerobotics/G1_Dex3_ToastedBread_Dataset).

References of the options: the encoder is GET-Zero's Graph Embodiment Transformer (Patel &
Song, ICRA 2025, arXiv:2407.15002); ``topology_bias modulation`` follows ModuMorph (Xiong,
Beck & Whiteson, "Universal Morphology Control via Contextual Modulation", ICML 2023, PMLR
202:38286-38300, arXiv:2302.11070); the ``physics_mask_ratio`` ends are BERT's 15%
(Devlin et al., NAACL 2019, DOI 10.18653/v1/N19-1423) and MAE's 75% (He et al., CVPR
2022, arXiv:2111.06377); temperature sampling (``sampling_alpha``) is that of Lample &
Conneau ("Cross-lingual Language Model Pretraining", arXiv:1901.07291).

Runs are recorded in TensorBoard under ``<output_dir>/runs/``. Watch them with
``uv run tensorboard --logdir runs``, or turn this off with ``--report_to none``.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers import HfArgumentParser, IntervalStrategy, TrainingArguments, set_seed  # noqa: E402

from model.configuration_da_get import DaGetConfig  # noqa: E402
from model.pretraining import (  # noqa: E402
    DaGetForPhysicsPretraining,
    DaGetPhysicsPretrainingConfig,
)
from model.training import PhysicsPretrainingTrainer, build_physics_datasets  # noqa: E402
from model.training.profiling import PretrainingProfiler  # noqa: E402
from model.training.sampling import sample_groups, temperature_weights  # noqa: E402
from scripts.pretraining_resume import resolve_resume  # noqa: E402


@dataclass
class ModelArguments:
    """Configure the physics encoder and auxiliary pretraining heads.

    Physics Cross Attention always includes the root-body token.

    Attributes:
        preset (str): Encoder size, one of tiny, small, medium, large, or
            da_get_zero.
        hidden_size (int | None): Optional encoder width override.
        num_hidden_layers (int | None): Optional encoder depth override.
        num_attention_heads (int | None): Optional attention head override.
        intermediate_size (int | None): Optional feed-forward width override.
        dropout (float | None): Optional dropout probability in [0, 1).
        physics_cross_attention (bool): Enable physics memory, including root.
        physics_layers (str | None): Optional comma-separated layer indices.
        mass_encoding (bool): Include the normalized mass-matrix attention bias.
        mixing_layers (int): Number of graph layers in action-conditioned heads.
        head_hidden_size (int | None): Optional auxiliary-head MLP width.
        fk_orientation (bool): Include orientation in forward-kinematics loss.
        fk_weight (float): Forward-kinematics task loss weight.
        fd_weight (float): Forward-dynamics task loss weight.
        id_weight (float): Inverse-dynamics task loss weight.
        response_weight (float): Contact-constrained response loss weight.
        inverse_response_weight (float): Inverse-response task loss weight.
        motor_weight (float): Motor-feasibility task loss weight.
        effect_weight (float): Action-effect task loss weight.
        init_from (str | None): Optional pretrained checkpoint path.
        dimensionless_physics (bool): Scale physics features by robot units.
        topology_bias (str): GET, none, or modulation graph bias.
        modulation_rank (int | None): Optional morphology hypernetwork rank.
        head_type (str): Mixer, linear, or linear_residual physics head.
        interface_rank (int): Factor rank of the structured physics operator.
        acceleration_metric (str): Euclidean or mass-weighted error metric.
        effect_mode (str): Direct head or differentiable rollout effect.
        effect_prediction_mode (str): Legacy absolute prediction or residual
            prediction around the current-state constant-twist baseline.
        fd_context_mode (str): none (legacy) or observed FD-only context.
        fd_angular_calibration (bool): Enable causal angular gain/offset correction.
        fd_calibration_hidden_size (int): Positive angular-calibration MLP width.
        fd_base_loss (str): mse or paired robust angular anchor/change objective.
        fd_statistics_file (str | None): Optional JSON path containing source
            anchor_scale, probe_scale and source_weight training statistics.
        contact_head (bool): Train the contact-probability head.
        centroidal_head (bool): Train the centroidal-physics head.
        sysid_head (bool): Train the specification-deviation head.
        physics_mask_ratio (float): Physics-token mask probability in [0, 1).
        operator_weight (float): Structured-operator loss weight.
        consistency_weight (float): Operator-consistency loss weight.
        effect_rollout_weight (float): Effect-rollout loss weight.
        contact_weight (float): Contact-head loss weight.
        centroidal_weight (float): Centroidal-head loss weight.
        mask_weight (float): Masked-physics-modeling loss weight.
        sysid_weight (float): Specification-deviation loss weight.
    """

    preset: str = field(
        default="small",
        metadata={"help": "Encoder size: tiny, small, medium, large, or da_get_zero (paper architecture)."},
    )
    hidden_size: int | None = field(default=None, metadata={"help": "Override the preset width."})
    num_hidden_layers: int | None = field(default=None, metadata={"help": "Override the preset depth."})
    num_attention_heads: int | None = field(default=None, metadata={"help": "Override the preset heads."})
    intermediate_size: int | None = field(default=None, metadata={"help": "Override the feed-forward width."})
    dropout: float | None = field(default=None, metadata={"help": "Override the dropout."})
    physics_cross_attention: bool = field(default=True, metadata={"help": "Enable Physics Cross Attention."})
    physics_layers: str | None = field(
        default=None, metadata={"help": "Comma-separated layer indices with Physics Cross Attention; all by default."}
    )
    mass_encoding: bool = field(default=True, metadata={"help": "Enable the mass-matrix attention bias."})
    mixing_layers: int = field(default=1, metadata={"help": "Graph action-mixing layers in the FD, ID, effect heads."})
    head_hidden_size: int | None = field(default=None, metadata={"help": "Head MLP width."})
    fk_orientation: bool = field(default=True, metadata={"help": "False: position-only FK (first pass)."})
    fk_weight: float = 1.0
    fd_weight: float = 1.0
    id_weight: float = 1.0
    response_weight: float = field(default=1.0, metadata={"help": "Task R: contact-constrained response to a torque change."})
    inverse_response_weight: float = field(default=1.0, metadata={"help": "Task R^-1: torque change from its response."})
    motor_weight: float = 1.0
    effect_weight: float = 1.0
    init_from: str | None = field(default=None, metadata={"help": "Pretrained checkpoint to continue from."})
    # Options of the zero-shot proposal (docs/cross_embodiment.md).
    dimensionless_physics: bool = field(default=False, metadata={"help": "A3: physics features in units of m, L, sqrt(L/g)."})
    topology_bias: str = field(
        default="get", metadata={"help": "D4: 'get' (GET-Zero structural bias), 'none', or 'modulation' (ModuMorph-style)."}
    )
    modulation_rank: int | None = field(default=None, metadata={"help": "D4: hypernetwork rank; heads by default."})
    head_type: str = field(default="mixer", metadata={"help": "B1: 'mixer', 'linear', or 'linear_residual'."})
    interface_rank: int = field(default=64, metadata={"help": "B1: columns of the operator factors."})
    acceleration_metric: str = field(default="euclidean", metadata={"help": "A1: 'euclidean' or 'mass' (Gauss metric)."})
    effect_mode: str = field(default="head", metadata={"help": "B1: 'head' or 'rollout' (adds the rollout loss)."})
    effect_prediction_mode: str = field(default="absolute", metadata={"help": "Effect head: absolute (legacy) or residual (requires rebuilt current-state labels)."})
    fd_context_mode: str = field(default="none", metadata={"help": "FD-only environment inputs: none (legacy) or observed with availability masks."})
    fd_angular_calibration: bool = field(default=False, metadata={"help": "Enable causal angular readout correction."})
    fd_calibration_hidden_size: int = field(default=256, metadata={"help": "Positive angular calibration width."})
    fd_base_loss: str = field(default="mse", metadata={"help": "mse or paired angular objective."})
    fd_statistics_file: str | None = field(default=None, metadata={"help": "Training-only FD source statistics JSON; optional for saved calibrated init."})
    contact_head: bool = field(default=False, metadata={"help": "C2: contact-probability head."})
    centroidal_head: bool = field(default=False, metadata={"help": "C3: centroidal head."})
    sysid_head: bool = field(default=False, metadata={"help": "E1: spec-deviation head (needs spec_noise in the data config)."})
    physics_mask_ratio: float = field(default=0.0, metadata={"help": "E3: masked physics modeling ratio (BERT 0.15, MAE 0.75)."})
    operator_weight: float = 1.0
    consistency_weight: float = 1.0
    effect_rollout_weight: float = 1.0
    contact_weight: float = 1.0
    centroidal_weight: float = 1.0
    mask_weight: float = 1.0
    sysid_weight: float = 1.0


@dataclass
class DataArguments:
    """Configure data preparation and optional throughput diagnostics.

    Attributes:
        data_config (str): Path to the JSON trajectory-source configuration.
        cache_dir (str | None): Optional processed-data cache directory override.
        subset_config (str | None): Optional versioned PoC episode-selection JSON.
            Reuses the full cache and preserves existing train/eval partitions.
        require_cuda (bool): Optional fail-fast check before data preparation;
            rejects CPU fallback when True. Defaults to False for CPU workflows.
        rebuild_cache (bool): Recompute cached physics features and labels.
        preprocess_workers (int | None): Optional preprocessing process count;
            defaults to half the available CPU cores, capped at 16.
        online_preprocessing (bool): Compute physics features in DataLoader
            workers, storing compact trajectory inputs on disk; false by default.
        online_cache_mb (int): Positive per-dataset/per-process processed cache
            budget in MiB; defaults to 256, retaining at least one whole episode.
        online_window_frames (int | None): Optional nonnegative physics window
            length; None selects 128 in online mode and zero offline. Zero
            retains whole-episode processing. Existing raw caches are reused.
        online_samples_per_window (int | None): Optional nonnegative locality
            group size, at most the microbatch size. None selects up to eight
            for uniformly sampled online windows, otherwise zero. Zero retains
            the original sampler; positive values require sampling_alpha=null.
        offline_samples_per_window (int | None): Optional Arrow locality group size;
            None selects approximately 32 active windows for uniform offline training. Zero keeps
            the original sampler. Does not change epoch sample coverage.
        offline_window_frames (int): Positive Arrow core frames per read window.
        offline_cache_mb (int): Nonnegative Arrow read-cache MiB per worker.
        profile_steps (int): Active optimizer steps to profile after two setup
            steps; zero disables profiling. Must be nonnegative.
    """

    data_config: str = field(metadata={"help": "JSON data config (see configs/data)."})
    cache_dir: str | None = field(default=None, metadata={"help": "Processed-data cache directory."})
    subset_config: str | None = field(default=None, metadata={"help": "Optional PoC whole-episode subset JSON."})
    require_cuda: bool = field(default=False, metadata={"help": "Fail before data preparation if CUDA is not selected."})
    rebuild_cache: bool = field(default=False, metadata={"help": "Recompute features and labels."})
    online_preprocessing: bool = field(
        default=False, metadata={"help": "Compute physics on demand from compact trajectory inputs."},
    )
    online_cache_mb: int = field(
        default=256, metadata={"help": "Online processed-episode RAM cache per worker in MiB (positive)."},
    )
    online_window_frames: int | None = field(
        default=None, metadata={"help": "Online physics core frames per window; default 128 online, 0 offline."},
    )
    online_samples_per_window: int | None = field(
        default=None, metadata={"help": "Samples per window visit; default up to 8 for uniform online windows."},
    )
    offline_samples_per_window: int | None = field(default=None, metadata={"help": "Arrow locality samples per visit; auto targets 32 active windows, zero disables."})
    offline_window_frames: int = field(default=128, metadata={"help": "Positive Arrow read/locality core window size."})
    offline_cache_mb: int = field(default=256, metadata={"help": "Nonnegative processed Arrow RAM cache MiB per worker."})
    preprocess_workers: int | None = field(
        default=None,
        metadata={"help": "Processes that build the cache (default: half the cores, at most 16; 1 for none)."},
    )
    profile_steps: int = field(
        default=0,
        metadata={"help": "Record CPU/CUDA traces for N optimizer steps after two setup steps; 0 disables profiling."},
    )


@dataclass
class PretrainingArguments(TrainingArguments):
    """Configure training logs, evaluation, and resumable checkpoint scheduling.

    Attributes:
        report_to (None | str | list[str]): Logging integrations; tensorboard by default.
        logging_steps (float): Log every 50 optimizer updates by default; inherited
            TrainingArguments also supports a positive ratio below one.
        eval_strategy (IntervalStrategy | str): Evaluation schedule; steps by default.
        eval_steps (float | None): Evaluate every 500 optimizer updates by default.
        save_strategy (str): Checkpoint schedule: steps, epoch, no, or supported
            TrainingArguments strategies such as best. Defaults to steps.
        save_steps (float): Checkpoint interval in optimizer updates, default 500;
            positive ratios below one follow TrainingArguments semantics. Ignored
            for epoch scheduling. Gradient accumulation counts as one update.
        save_total_limit (int | None): Optional checkpoint retention count. None
            or a nonpositive value retains all checkpoints; a positive count keeps
            recent checkpoints, with best-checkpoint handling owned by Trainer.
    """

    report_to: None | str | list[str] = field(
        default="tensorboard", metadata={"help": "Where to log; 'none' turns logging integrations off."}
    )
    logging_steps: float = field(default=50, metadata={"help": "Log the training losses every X steps."})
    eval_strategy: IntervalStrategy | str = field(
        default="steps", metadata={"help": "When to evaluate: 'no', 'steps', or 'epoch'."}
    )
    eval_steps: float | None = field(default=500, metadata={"help": "Evaluate every X steps."})
    save_strategy: str = field(
        default="steps", metadata={"help": "Checkpoint schedule: steps, epoch, no, or best."}
    )
    save_steps: float = field(
        default=500, metadata={"help": "Save every N optimizer steps when save_strategy=steps."}
    )
    save_total_limit: int | None = field(
        default=None, metadata={"help": "Optional number of checkpoints to retain; default keeps all."}
    )


def encoder_config(arguments: ModelArguments, input_size: int) -> DaGetConfig:
    """Build an encoder with a mandatory root token in physics memory.

    Args:
        arguments (ModelArguments): Parsed architecture and pretraining options.
        input_size (int): Positive observation token width.

    Returns:
        DaGetConfig: Validated encoder configuration for the selected preset.

    Raises:
        ValueError: The topology bias or preset is unknown.
    """
    values = {}
    for name in ("hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size"):
        if getattr(arguments, name) is not None:
            values[name] = getattr(arguments, name)
    if arguments.dropout is not None:
        values["hidden_dropout_prob"] = arguments.dropout
    layers = None
    if arguments.physics_layers:
        layers = tuple(int(item) for item in arguments.physics_layers.split(","))
    if arguments.topology_bias not in ("get", "none", "modulation"):
        raise ValueError("topology_bias must be 'get', 'none' or 'modulation'")
    values.update(use_mass_encoding=arguments.mass_encoding,
                  use_physics_cross_attention=arguments.physics_cross_attention,
                  physics_cross_attention_layers=layers,
                  dimensionless_physics=arguments.dimensionless_physics,
                  use_spatial_encoding=arguments.topology_bias != "none",
                  use_parent_child_encoding=arguments.topology_bias != "none",
                  use_morphology_modulation=arguments.topology_bias == "modulation",
                  modulation_rank=arguments.modulation_rank,
                  physics_masking=arguments.physics_mask_ratio > 0)
    if arguments.preset == "da_get_zero":
        return DaGetConfig.da_get_zero(input_size, **values)
    return DaGetConfig.from_size(input_size, arguments.preset, **values)


def main() -> None:
    """Parse arguments, report data preparation, and train the physics model.

    Returns:
        None: Writes the selected data cache, model checkpoints, and training logs.

    Raises:
        ValueError: The data or model configuration is invalid.
        RuntimeError: require_cuda is true but Trainer selected a non-CUDA device.
    """
    parser = HfArgumentParser((ModelArguments, DataArguments, PretrainingArguments))
    if len(sys.argv) >= 2 and sys.argv[1].endswith(".json"):
        launcher = argparse.ArgumentParser(description=__doc__)
        launcher.add_argument("config")
        launcher.add_argument("--resume", help="auto, off, or a complete checkpoint directory")
        options = launcher.parse_args()
        model_args, data_args, training_args = parser.parse_json_file(options.config)
        if options.resume is not None:
            training_args.resume_from_checkpoint = resolve_resume(options.resume, training_args.output_dir)
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    if training_args.resume_from_checkpoint is True:
        training_args.resume_from_checkpoint = resolve_resume("auto", training_args.output_dir)
    if training_args.resume_from_checkpoint:
        saved_config = json.loads(
            (Path(training_args.resume_from_checkpoint) / "config.json").read_text()
        )
        saved_mode = saved_config.get("effect_prediction_mode", "absolute")
        for key, default in (("fd_base_loss", "mse"), ("fd_angular_calibration", False)):
            if saved_config.get(key, default) != getattr(model_args, key):
                raise ValueError(f"Checkpoint {key} differs; initialize the repaired profile from prepared model weights")
        if saved_config.get("fd_context_mode", "none") != model_args.fd_context_mode:
            raise ValueError("Checkpoint fd_context_mode differs from this profile; use a matching profile or start the context-enabled run from scratch")
        if saved_mode != model_args.effect_prediction_mode:
            raise ValueError(
                f"Checkpoint effect_prediction_mode={saved_mode} does not match "
                f"the requested {model_args.effect_prediction_mode}. Use a matching "
                "profile or start the repaired profile with --resume off."
            )
    if data_args.require_cuda and training_args.device.type != "cuda":
        raise RuntimeError(
            "require_cuda=true but Trainer selected a non-CUDA device. "
            "Check the Slurm GPU allocation, CUDA-enabled PyTorch, driver, "
            "CUDA_VISIBLE_DEVICES, and use_cpu setting before loading data."
        )
    if data_args.profile_steps < 0:
        raise ValueError("profile_steps must be nonnegative")
    window_frames = data_args.online_window_frames
    if window_frames is None:
        window_frames = 128 if data_args.online_preprocessing else 0
    if data_args.online_samples_per_window is not None and data_args.online_samples_per_window < 0:
        raise ValueError("online_samples_per_window must be nonnegative")
    if data_args.online_samples_per_window and (
        not data_args.online_preprocessing or window_frames < 1
        or data_args.online_samples_per_window > training_args.train_batch_size
    ):
        raise ValueError("online_samples_per_window requires online windows and must not exceed the train batch size")
    # The batch is a dict of padded tensors from our collator; keep every key,
    # and report only losses during evaluation.
    training_args.remove_unused_columns = False
    training_args.prediction_loss_only = True
    training_args.label_names = ["fk_position"]
    set_seed(training_args.seed)

    # Each node's main process prepares the selected cache; other ranks wait and read it.
    rebuild = data_args.rebuild_cache and training_args.local_process_index == 0
    with training_args.main_process_first(desc="physics data"):
        datasets = build_physics_datasets(
            data_args.data_config,
            data_args.cache_dir,
            rebuild,
            data_args.preprocess_workers,
            progress=training_args.local_process_index == 0,
            online_preprocessing=data_args.online_preprocessing,
            online_cache_mb=data_args.online_cache_mb,
            online_window_frames=window_frames,
            subset_config=data_args.subset_config,
        )
    if datasets.subset_report is not None:
        subset_report = datasets.subset_report
        if training_args.should_save:
            output = Path(training_args.output_dir)
            output.mkdir(parents=True, exist_ok=True)
            (output / "subset_manifest.json").write_text(
                json.dumps(subset_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        print("PoC subset: whole episodes selected within original train/eval splits; "
              "see subset_manifest.json for record coverage and episode IDs.", flush=True)
    if datasets.eval is None:
        training_args.eval_strategy = IntervalStrategy.NO
    print(
        f"embodiments: {len(datasets.records)}, train samples: {len(datasets.train)}, "
        f"eval samples: {len(datasets.eval) if datasets.eval else 0}, token size: {datasets.token_size}"
    )
    if model_args.init_from:
        model = DaGetForPhysicsPretraining.from_pretrained(model_args.init_from)
        for key in ("fd_base_loss", "fd_angular_calibration", "fd_calibration_hidden_size"):
            if getattr(model.config, key) != getattr(model_args, key):
                raise ValueError(f"init_from {key} differs from profile; use a matching prepared model")
        if model.config.effect_prediction_mode != model_args.effect_prediction_mode:
            raise ValueError("init_from effect prediction mode differs from the requested profile; use matching weights or retrain from scratch")
        if model.config.fd_context_mode != model_args.fd_context_mode:
            raise ValueError("init_from FD context mode differs from the requested profile")
        if model.config.encoder["input_size"] != datasets.token_size:
            raise ValueError("checkpoint token size does not match the data config")
    else:
        config = DaGetPhysicsPretrainingConfig.from_encoder_config(
            encoder_config(model_args, datasets.token_size),
            head_hidden_size=model_args.head_hidden_size,
            mixing_layers=model_args.mixing_layers,
            fk_orientation=model_args.fk_orientation,
            loss_weights={
                "fk": model_args.fk_weight,
                "fd": model_args.fd_weight,
                "id": model_args.id_weight,
                "response": model_args.response_weight,
                "inverse_response": model_args.inverse_response_weight,
                "motor": model_args.motor_weight,
                "effect": model_args.effect_weight,
                "operator": model_args.operator_weight,
                "consistency": model_args.consistency_weight,
                "effect_rollout": model_args.effect_rollout_weight,
                "contact": model_args.contact_weight,
                "centroidal": model_args.centroidal_weight,
                "mask": model_args.mask_weight,
                "sysid": model_args.sysid_weight,
            },
            token_layout=datasets.token_layout(),
            head_type=model_args.head_type,
            interface_rank=model_args.interface_rank,
            acceleration_metric=model_args.acceleration_metric,
            effect_mode=model_args.effect_mode,
            effect_prediction_mode=model_args.effect_prediction_mode,
            fd_context_mode=model_args.fd_context_mode,
            fd_angular_calibration=model_args.fd_angular_calibration,
            fd_calibration_hidden_size=model_args.fd_calibration_hidden_size,
            fd_base_loss=model_args.fd_base_loss,
            fd_statistics=json.loads(Path(model_args.fd_statistics_file).read_text()) if model_args.fd_statistics_file else None,
            use_contact_head=model_args.contact_head,
            use_centroidal_head=model_args.centroidal_head,
            use_sysid_head=model_args.sysid_head,
            physics_mask_ratio=model_args.physics_mask_ratio,
        )
        model = DaGetForPhysicsPretraining(config)
    print(f"parameters: {sum(parameter.numel() for parameter in model.parameters()) / 1e6:.2f}M")
    print(f"Effect prediction: {model.config.effect_prediction_mode}", flush=True)
    print(f"FD context: {model.config.fd_context_mode}", flush=True)
    print(f"FD angular objective: {model.config.fd_base_loss}", flush=True)
    if model.config.effect_mode == "rollout":
        datasets.settings.include_graphs = True
    weights = None
    if datasets.sampling.get("sampling_alpha") is not None:
        groups = sample_groups(datasets.train, datasets.records, datasets.sampling["sampling_group"])
        weights = temperature_weights(groups, datasets.sampling["sampling_alpha"])
        print(f"temperature sampling: alpha {datasets.sampling['sampling_alpha']} over {len(set(groups))} groups")
    samples_per_window = data_args.online_samples_per_window
    if samples_per_window is None:
        samples_per_window = min(8, training_args.train_batch_size) if window_frames and weights is None else 0
    if data_args.online_preprocessing:
        print(
            f"Online physics: {window_frames} frames/window, "
            f"{samples_per_window} samples/window visit, "
            f"{data_args.online_cache_mb} MiB cache/worker", flush=True,
        )
    trainer = PhysicsPretrainingTrainer(
        model=model,
        args=training_args,
        train_dataset=datasets.train,
        eval_dataset=datasets.eval,
        data_collator=datasets.collator(model.config.fd_statistics or None),
        sample_weights=weights,
        online_samples_per_window=samples_per_window,
        offline_samples_per_window=data_args.offline_samples_per_window,
        offline_window_frames=data_args.offline_window_frames,
        offline_cache_mb=data_args.offline_cache_mb,
        callbacks=[PretrainingProfiler(data_args.profile_steps)] if data_args.profile_steps else None,
    )
    if not data_args.online_preprocessing:
        print(f"Offline Arrow: {trainer.offline_samples_per_window} samples/window visit, "
              f"{data_args.offline_window_frames} frames/window, "
              f"{data_args.offline_cache_mb if trainer.offline_samples_per_window else 0} MiB train cache/worker", flush=True)
    if "tensorboard" in training_args.report_to:
        print(f"TensorBoard: uv run tensorboard --logdir {training_args.output_dir}")
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.save_model()
    output = Path(training_args.output_dir)
    if training_args.should_save:
        (output / "embodiments.json").write_text(
            json.dumps(
                [
                    {"name": record.name, "joints": list(record.graph.joint_names)}
                    for record in datasets.records
                ],
                indent=2,
            )
        )
    if datasets.eval is not None:
        metrics = trainer.evaluate()
        trainer.save_metrics("eval", metrics)
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
