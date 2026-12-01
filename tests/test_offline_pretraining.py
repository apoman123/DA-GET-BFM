"""Verify offline transport, compilation policy, and JSON checkpoint schedules."""

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch
from transformers import TrainingArguments

from model.training import build_physics_datasets
from model.training.compilation import compile_pretraining_model
from model.training.eval_loading import evaluation_window_loader

pytest_plugins = ("tests.test_online_pretraining",)


class SeededCollator:
    """Make random response labels reproducible when comparing worker transport.

    Attributes:
        collator (Any): Original physics collator callable.
    """

    def __init__(self, collator: Any) -> None:
        """Retain a physics collator for deterministic test batches.

        Args:
            collator (Any): Callable accepting unpadded samples.

        Returns:
            None: Stores the callable without altering its settings.
        """
        self.collator = collator

    def __call__(self, samples: list[dict[str, Any]]) -> Any:
        """Collate under a private fixed CPU random stream.

        Args:
            samples (list[dict[str, Any]]): Original model batch samples.

        Returns:
            Any: Original collator output; restores the caller's random state.
        """
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            return self.collator(samples)


def test_offline_coalesced_reads_preserve_samples(
    online_case: tuple[Path, dict],
) -> None:
    """Reduce Arrow calls while preserving every sample's values and ownership.

    Args:
        online_case (tuple[Path, dict]): Mixed simulated and recorded source fixture.

    Returns:
        None: Checks duplicates, negative indices, sampler order, cleanup, and
        substantially fewer reads for consecutive evaluation samples.
    """
    root, config = online_case
    path = root / "offline-batch.json"
    path.write_text(json.dumps(config))
    data = build_physics_datasets(path, root / "offline-batch", workers=1)
    for dataset in (data.train, data.eval):
        items = [0, 3, 4, 1, -1, 2, 0]
        expected = [dataset[item] for item in items]
        actual = dataset.__getitems__(items)
        for left, right in zip(expected, actual):
            assert left.keys() == right.keys()
            for key in left:
                if torch.is_tensor(left[key]):
                    torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
                else:
                    assert left[key] == right[key]
        actual[0]["positions"].zero_()
        torch.testing.assert_close(actual[-1]["positions"], expected[-1]["positions"])
        assert not dataset.episodes._batch_reads
        shards = dataset.episodes._shards
        with mock.patch.object(shards, "read_column", wraps=shards.read_column) as read:
            [dataset[item] for item in range(8)]
            serial_calls = read.call_count
            read.reset_mock()
            dataset.__getitems__(list(range(8)))
            assert read.call_count < serial_calls / 2
        with pytest.raises(IndexError):
            dataset.__getitems__([len(dataset)])
        assert not dataset.episodes._batch_reads


def test_offline_evaluation_blocks_match_original(
    online_case: tuple[Path, dict],
) -> None:
    """Compare real worker window transport to unchanged offline model batches.

    Args:
        online_case (tuple[Path, dict]): Mixed-source fixture paths and config.

    Returns:
        None: Verifies original batch membership, all tensor values, and exact
        sample counts after Accelerate trims the final partial model batch.
    """
    from accelerate import Accelerator

    root, config = online_case
    path = root / "offline-evaluation.json"
    path.write_text(json.dumps(config))
    data = build_physics_datasets(path, root / "offline-evaluation", workers=1)
    args = TrainingArguments(
        output_dir=str(root / "evaluation-run"),
        use_cpu=True,
        per_device_eval_batch_size=8,
        dataloader_num_workers=2,
        dataloader_pin_memory=False,
        dataloader_prefetch_factor=1,
        report_to=[],
    )
    args.dataloader_multiprocessing_context = "spawn"
    accelerator = Accelerator(cpu=True)
    trainer = SimpleNamespace(
        args=args,
        data_collator=SeededCollator(data.collator()),
        accelerator=accelerator,
    )
    loader = evaluation_window_loader(trainer, data.eval)
    count = 0
    for number, batch in enumerate(loader):
        start = number * 8
        expected = trainer.data_collator(
            [data.eval[item] for item in range(start, min(start + 8, len(data.eval)))]
        )
        assert batch.keys() == expected.keys()
        for key in expected:
            torch.testing.assert_close(batch[key], expected[key], rtol=0, atol=0)
        count += accelerator.gather_for_metrics(torch.ones(8)).numel()
    assert count == len(data.eval)


@pytest.mark.parametrize("world_size,mode", [(1, "reduce-overhead"), (4, "default")])
def test_compiler_policy_preserves_distributed_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, world_size: int, mode: str
) -> None:
    """Select CUDA capture only for ordinary single-device model execution.

    Args:
        tmp_path (Path): Workspace-local compiler directory.
        monkeypatch (pytest.MonkeyPatch): Restores process settings and compiler state.
        world_size (int): Single-device or multi-rank execution size.
        mode (str): Expected PyTorch compiler mode.

    Returns:
        None: Checks compiler mode, opt-out, CPU fallback, and invalid rank counts.
    """
    import torch._inductor.config as compiler_config

    for name in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "TMPDIR"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setenv("PRETRAIN_COMPILE", "1")
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    model = torch.nn.Linear(2, 2)
    with (
        compiler_config.patch(compile_threads=1),
        mock.patch.object(model, "compile") as compile_model,
    ):
        assert compile_pretraining_model(model, torch.device("cuda"), True, world_size)
        compile_model.assert_called_once_with(mode=mode)
        assert (
            len(tempfile.gettempdir().encode())
            + len("/pymp-12345678/listener-12345678")
            < 108
        )
        assert not compile_pretraining_model(
            model, torch.device("cpu"), True, world_size
        )
        monkeypatch.setenv("PRETRAIN_COMPILE", "0")
        assert not compile_pretraining_model(
            model, torch.device("cuda"), True, world_size
        )
    with pytest.raises(ValueError, match="world_size"):
        compile_pretraining_model(model, torch.device("cpu"), True, 0)


@pytest.mark.parametrize("strategy", ["steps", "epoch"])
def test_json_checkpoint_schedule(
    online_case: tuple[Path, dict], strategy: str
) -> None:
    """Execute JSON-configured step/epoch checkpoints through the real entry point.

    Args:
        online_case (tuple[Path, dict]): Source fixture directory and data options.
        strategy (str): Step interval or one checkpoint per completed epoch.

    Returns:
        None: Verifies exact checkpoint steps, optimizer/scheduler state, and
        reloadable model weights, including gradient accumulation step semantics.
    """
    from model.pretraining import DaGetForPhysicsPretraining

    root, original = online_case
    data_path = root / f"checkpoint-data-{strategy}.json"
    data_path.write_text(
        json.dumps(
            dict(
                original,
                eval_fraction=0,
                sources=[
                    dict(original["sources"][0], randomized_embodiments=0, steps=4)
                ],
            )
        )
    )
    cache = root / f"checkpoint-cache-{strategy}"
    data = build_physics_datasets(data_path, cache, workers=1)
    updates = math.ceil(math.ceil(len(data.train) / 2) / 2)
    output = root / f"checkpoint-run-{strategy}"
    config = dict(
        data_config=str(data_path),
        cache_dir=str(cache),
        output_dir=str(output),
        preset="tiny",
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        use_cpu=True,
        online_preprocessing=False,
        num_train_epochs=2,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        dataloader_num_workers=0,
        save_strategy=strategy,
        save_steps=3,
        eval_strategy="no",
        report_to="none",
        disable_tqdm=True,
        preprocess_workers=1,
    )
    path = root / f"checkpoint-{strategy}.json"
    path.write_text(json.dumps(config))
    result = subprocess.run(
        [sys.executable, "scripts/train_physics_da_get.py", str(path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    total = updates * 2
    expected = list(range(3, total + 1, 3)) if strategy == "steps" else [updates, total]
    if strategy == "steps" and total not in expected:
        expected.append(total)
    actual = sorted(
        int(path.name.split("-")[-1]) for path in output.glob("checkpoint-*")
    )
    assert actual == sorted(expected)
    for step in actual:
        checkpoint = output / f"checkpoint-{step}"
        assert (checkpoint / "optimizer.pt").is_file()
        assert (checkpoint / "scheduler.pt").is_file()
        assert (
            json.loads((checkpoint / "trainer_state.json").read_text())["global_step"]
            == step
        )
    DaGetForPhysicsPretraining.from_pretrained(output / f"checkpoint-{total}")


def test_offline_compiled_ddp_smoke(online_case: tuple[Path, dict]) -> None:
    """Train and evaluate offline data with real two-rank CPU DDP communication.

    Args:
        online_case (tuple[Path, dict]): Mixed source data paths and options.

    Returns:
        None: Checks accumulated weights synchronize across ranks, evaluation
        retains its distributed path, and packed worker batches survive transport.
        Uses Dynamo's eager backend, not a substitute for cluster CUDA profiling.
    """
    root, original = online_case
    data_path = root / "ddp-data.json"
    data_path.write_text(json.dumps(original))
    cache = root / "ddp-cache"
    build_physics_datasets(data_path, cache, workers=1)
    output = root / "ddp-output"
    subset = root / "ddp-subset.json"
    subset.write_text(
        json.dumps({"version": 1, "train": {"max_episodes_per_embodiment": 1}})
    )
    config = dict(
        data_config=str(data_path),
        subset_config=str(subset),
        cache_dir=str(cache),
        output_dir=str(output),
        preset="tiny",
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        use_cpu=True,
        online_preprocessing=False,
        max_steps=2,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=3,
        gradient_accumulation_steps=2,
        dataloader_num_workers=1,
        dataloader_pin_memory=False,
        dataloader_prefetch_factor=1,
        save_strategy="no",
        eval_strategy="steps",
        eval_steps=1,
        report_to="none",
        disable_tqdm=True,
        preprocess_workers=1,
    )
    path = root / "ddp-training.json"
    path.write_text(json.dumps(config))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            "tests/offline_ddp_worker.py",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    (root / "ddp-transcript.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(list(output.glob("rank-*-passed.json"))) == 2
    assert json.loads((output / "subset_manifest.json").read_text())["train"][
        "coverage_preserved"
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA device")
def test_offline_cuda_training_evaluation_resume(
    online_case: tuple[Path, dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise automatic offline CUDA compilation, evaluation, and training resume.

    Args:
        online_case (tuple[Path, dict]): Mixed-source fixture paths and settings.
        monkeypatch (pytest.MonkeyPatch): Restores compiler environment after the run.

    Returns:
        None: Confirms four optimizer steps, two periodic evaluations, bounded
        graph captures, and a finite subsequent evaluation. Uses a small model
        to coexist with the user's running production job without OOM.
    """
    import torch._inductor.config as compiler_config

    from model.configuration_da_get import DaGetConfig
    from model.pretraining import (
        DaGetForPhysicsPretraining,
        DaGetPhysicsPretrainingConfig,
    )
    from model.training.eval_loading import EvaluationWindowLoader
    from model.training.trainer import PhysicsPretrainingTrainer

    root, config = online_case
    path = root / "offline-cuda.json"
    path.write_text(json.dumps(config))
    data = build_physics_datasets(path, root / "offline-cuda", workers=1)
    for name in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "TMPDIR"):
        monkeypatch.setenv(name, str(root / "cuda-compiler"))
    monkeypatch.setenv("PRETRAIN_COMPILE", "1")
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    model = DaGetForPhysicsPretraining(
        DaGetPhysicsPretrainingConfig.from_encoder_config(
            DaGetConfig(
                input_size=data.token_size,
                hidden_size=32,
                num_hidden_layers=1,
                num_attention_heads=4,
                intermediate_size=64,
                use_physics_cross_attention=True,
            ),
            head_type="linear_residual",
            use_contact_head=True,
            use_centroidal_head=True,
        )
    )
    args = TrainingArguments(
        output_dir=str(root / "cuda-run"),
        max_steps=4,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=5,
        gradient_accumulation_steps=2,
        dataloader_num_workers=2,
        dataloader_persistent_workers=True,
        dataloader_prefetch_factor=1,
        eval_strategy="steps",
        eval_steps=2,
        save_strategy="no",
        report_to=[],
        remove_unused_columns=False,
        prediction_loss_only=True,
        label_names=["fk_position"],
        disable_tqdm=True,
    )
    args.dataloader_multiprocessing_context = "spawn"
    with compiler_config.patch(compile_threads=1):
        trainer = PhysicsPretrainingTrainer(
            model=model,
            args=args,
            train_dataset=data.train,
            eval_dataset=data.eval,
            data_collator=data.collator(),
        )
        assert trainer._runtime_compiled and trainer._cudagraph_training
        assert isinstance(trainer.get_eval_dataloader(), EvaluationWindowLoader)
        trainer.train()
        assert trainer.state.global_step == 4
        assert (
            len([log for log in trainer.state.log_history if "eval_loss" in log]) == 2
        )
        metrics = trainer.evaluate()
        assert math.isfinite(metrics["eval_loss"])
        assert 1 <= len(trainer._eval_graphs) <= 2


def test_slurm_launcher_starts_rank_per_gpu(tmp_path: Path) -> None:
    """Validate multi-node torchrun arguments without a scheduler or GPU allocation.

    Args:
        tmp_path (Path): Workspace-local stub commands and launch transcript.

    Returns:
        None: Confirms one launcher per node, four ranks per launcher, and the
        correct node-specific rank, rendezvous address, port, and config path.
    """
    import os

    commands = tmp_path / "commands"
    commands.mkdir()
    python_stub = commands / "python"
    python_stub.write_text(
        f"#!{sys.executable}\nimport json,os,sys\nopen(os.environ['LAUNCH_TRANSCRIPT'],'w').write(json.dumps(sys.argv[1:]))\n"
    )
    control = commands / "scontrol"
    control.write_text("#!/bin/sh\nprintf 'node01\\nnode02\\n'\n")
    runner = commands / "srun"
    runner.write_text(
        f"#!{sys.executable}\nimport subprocess,sys\nsubprocess.run(sys.argv[4:],check=True)\n"
    )
    for path in (python_stub, control, runner):
        path.chmod(0o755)
    project = Path(__file__).resolve().parents[1]
    transcript = tmp_path / "launch.json"
    environment = dict(
        os.environ,
        PATH=f"{commands}:{os.environ['PATH']}",
        SLURM_SUBMIT_DIR=str(project),
        SLURM_JOB_NODELIST="node[01-02]",
        SLURM_NNODES="2",
        SLURM_NODEID="1",
        SLURM_JOB_ID="12345",
        PYTHON_BIN=str(python_stub),
        PRETRAIN_PROCESSES_PER_NODE="4",
        PRETRAIN_CONFIG=str(project / "configs/pretraining/selected_large.json"),
        HF_HOME=str(tmp_path / "hf"),
        LAUNCH_TRANSCRIPT=str(transcript),
        MASTER_ADDR="node01",
        MASTER_PORT="32345",
    )
    result = subprocess.run(
        ["bash", "scripts/slurm/pretrain.sbatch"],
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    launch = json.loads(transcript.read_text())
    assert launch[:2] == ["-m", "torch.distributed.run"]
    for argument in (
        "--nnodes=2",
        "--nproc-per-node=4",
        "--node-rank=1",
        "--master-addr=node01",
        "--master-port=32345",
    ):
        assert argument in launch
