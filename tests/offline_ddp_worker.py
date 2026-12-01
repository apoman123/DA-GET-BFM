"""Run the real offline Trainer under two CPU/Gloo ranks for regression testing."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest import mock

import torch
from transformers import TrainerCallback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.training import trainer as trainer_module
from scripts import train_physics_da_get as entry


def compile_cpu_model(
    model: torch.nn.Module, device: torch.device, enabled: bool, world_size: int = 1
) -> bool:
    """Exercise Dynamo and real DDP hooks using a CPU-capable test backend.

    Args:
        model (torch.nn.Module): Real physics pretraining model.
        device (torch.device): CPU device selected by the test configuration.
        enabled (bool): Production eligibility decision, required to be True.
        world_size (int): Distributed ranks, required to be two.

    Returns:
        bool: True after installing Dynamo's eager backend. This tests wrapper
        and gradient synchronization behavior without claiming CUDA kernel speed.

    Raises:
        AssertionError: The production offline DDP path was not selected.
    """
    assert enabled and world_size == 2 and device.type == "cpu"
    model.compile(backend="eager")
    return True


class VerifyRanks(TrainerCallback):
    """Check synchronized model weights after accumulated offline DDP updates."""

    def on_train_end(
        self, args: object, state: object, control: object, **kwargs: object
    ) -> None:
        """Gather model parameters and record a successful synchronized run.

        Args:
            args (object): TrainingArguments including the shared output directory.
            state (object): Trainer state with the completed optimizer step count.
            control (object): Unmodified Trainer callback flow control.
            **kwargs (object): Includes the unwrapped physics model.

        Returns:
            None: Writes one rank-specific result after exact cross-rank comparison.

        Raises:
            AssertionError: Weights diverge between ranks or training did not finish.
        """
        values = torch.cat(
            [
                parameter.detach().reshape(-1)
                for parameter in kwargs["model"].parameters()
            ]
        )
        gathered = [
            torch.empty_like(values) for _ in range(torch.distributed.get_world_size())
        ]
        torch.distributed.all_gather(gathered, values)
        torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)
        assert state.global_step == 2
        rank = torch.distributed.get_rank()
        (Path(args.output_dir) / f"rank-{rank}-passed.json").write_text(
            json.dumps({"step": state.global_step})
        )


def measured_trainer(
    *args: object, **kwargs: object
) -> trainer_module.PhysicsPretrainingTrainer:
    """Add rank verification to the original Trainer without altering its math.

    Args:
        *args (object): Original positional Trainer arguments.
        **kwargs (object): Original keyword arguments, including callbacks.

    Returns:
        PhysicsPretrainingTrainer: Offline compiled Trainer with DDP-safe behavior.

    Raises:
        AssertionError: Single-device graph capture was enabled for DDP.
    """
    callbacks = list(kwargs.pop("callbacks", None) or [])
    trainer = trainer_module.PhysicsPretrainingTrainer(
        *args, callbacks=[*callbacks, VerifyRanks()], **kwargs
    )
    assert trainer._runtime_compiled and not trainer._cudagraph_training
    return trainer


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("spawn", force=True)
    with (
        mock.patch.object(
            trainer_module, "compile_pretraining_model", compile_cpu_model
        ),
        mock.patch.object(entry, "PhysicsPretrainingTrainer", measured_trainer),
    ):
        entry.main()
