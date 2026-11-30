"""Regression checks for fixed-shape losses, Arrow reads, and bounded profiling."""

import pickle
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from transformers import TrainerControl, TrainerState, TrainingArguments

from model.pretraining import DaGetForPhysicsPretraining, DaGetPhysicsPretrainingConfig, masked_joint_mean
from model.training.dataset import _pad
from model.training.frame_store import EpisodeWriter, ProcessedEpisodes
from model.training.profiling import PretrainingProfiler
from tests import test_pretraining as pipeline


class PretrainingPerformanceTest(unittest.TestCase):
    """Validate optimizations against reference results and scalar-read guards."""

    def test_weighted_losses_and_gradients(self) -> None:
        """Match reference means and gradients for mixed, empty, and zero weights.

        Returns:
            None: Asserts numerical equality and forbids tensor truth tests.
        """
        masks = [torch.tensor([[True, False], [False, False], [True, True]]), torch.zeros(3, 2, dtype=torch.bool)]
        for mask in masks:
            for weights in (None, torch.tensor([0.25, 3.0, 0.75]), torch.zeros(3)):
                values = torch.tensor([[1.0, 4.0], [2.0, 9.0], [3.0, 5.0]], requires_grad=True)
                valid = mask.any(1)
                if valid.any():
                    means = torch.stack([value[row_mask].mean() for value, row_mask in zip(values, mask) if row_mask.any()])
                    selected = torch.ones_like(means) if weights is None else weights[valid]
                    reference = (means * selected).sum() / selected.sum().clamp_min(1e-12)
                else:
                    reference = values.sum() * 0
                with mock.patch.object(torch.Tensor, "__bool__", side_effect=AssertionError("host scalar read")):
                    actual = masked_joint_mean(values, mask, weights)
                torch.testing.assert_close(actual, reference)
                torch.testing.assert_close(
                    torch.autograd.grad(actual, values)[0], torch.autograd.grad(reference, values)[0]
                )

    def test_padding_matches_reference(self) -> None:
        """Preserve fill values, dtypes, and ownership for joint and matrix padding.

        Returns:
            None: Compares native stacking and padding with manual placement.
        """
        for dtype in (torch.float32, torch.bool):
            for dims in (1, 2):
                for counts in ((2, 2), (2, 3)):
                    values = [torch.ones((count,) * dims + (2,), dtype=dtype) for count in counts]
                    for joints in (max(counts), max(counts) + 1):
                        expected = torch.full((2,) + (joints,) * dims + (2,), 1, dtype=dtype)
                        for row, value in enumerate(values):
                            value.fill_(row)
                            expected[(row,) + (slice(0, counts[row]),) * dims] = value
                        actual = _pad(values, joints, dims, fill=1)
                        torch.testing.assert_close(actual, expected)
                        actual.zero_()
                        self.assertTrue(values[1].all())

    def test_arrow_chunk_boundaries_and_serialization(self) -> None:
        """Read variable-width Arrow lists across chunks without copying shard data.

        Returns:
            None: Verifies dtype, empty ranges, chunk boundaries, independent
            writable outputs, and metadata cache removal during pickling.
        """
        with tempfile.TemporaryDirectory() as folder:
            writer = EpisodeWriter(folder)
            for steps, width in ((3, 2), (2, 4)):
                writer.add(0, {
                    "applied_torque": torch.zeros(steps, 1, width),
                    "value": torch.arange(steps * width).reshape(steps, width).float(),
                    "flag": torch.ones(steps, width, dtype=torch.bool),
                    "empty": torch.zeros(steps, 0),
                })
            writer.close([])
            store = ProcessedEpisodes(folder)
            shards = store._shards
            expected = np.concatenate((np.arange(6, dtype=np.float32)[2:], np.arange(8, dtype=np.float32)))
            np.testing.assert_array_equal(shards.read_column(0, "value", 1, 5), expected)
            values = store.frames(1, 0, 2, ["value", "flag", "empty"])
            self.assertEqual(values["empty"].shape, (2, 0))
            self.assertEqual(values["flag"].dtype, torch.bool)
            self.assertEqual(store.frames(1, 1, 1, ["value"])["value"].shape, (0, 4))
            values["value"].zero_()
            torch.testing.assert_close(store.frames(1, 0, 2, ["value"])["value"], torch.arange(8).reshape(2, 4).float())
            restored = pickle.loads(pickle.dumps(store))
            self.assertEqual(restored._shards._columns, {})
            torch.testing.assert_close(restored.frames(1, 0, 2, ["value"])["value"], torch.arange(8).reshape(2, 4).float())

    def test_loss_heads_avoid_host_scalar_reads(self) -> None:
        """Run enabled auxiliary heads with empty labels without tensor truth tests.

        Returns:
            None: Confirms finite losses and gradients for empty supervision
            masks and fixed-shape physics masking.
        """
        pipeline.PretrainingPipelineTest.setUpClass()
        try:
            case = pipeline.PretrainingPipelineTest()
            base = case.model()
            config = DaGetPhysicsPretrainingConfig.from_encoder_config(
                replace(base.encoder.config, physics_masking=True), head_type="linear_residual", physics_mask_ratio=0.15,
                use_contact_head=True, use_centroidal_head=True, use_sysid_head=True,
            )
            model = DaGetForPhysicsPretraining(config).train()
            batch = case.batch()
            for name in ("fd_mask", "fd_base_mask", "response_mask", "response_base_mask", "contact_mask"):
                batch[name].zero_()
            for metric in ("euclidean", "mass"):
                model.config.acceleration_metric = metric
                # Encoder input validation intentionally retains scalar checks.
                embeddings = model.encode(**batch)
                with mock.patch.object(model, "encode", return_value=embeddings):
                    with mock.patch.object(torch.Tensor, "__bool__", side_effect=AssertionError("host scalar read")):
                        output = model(**batch)
                self.assertTrue(torch.isfinite(output.loss))
                for name in ("fd", "response", "operator", "consistency", "contact"):
                    torch.testing.assert_close(output.loss_components[name], torch.tensor(0.0))
                output.loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
                model.zero_grad(set_to_none=True)
            empty = torch.zeros_like(batch["joint_mask"])
            token_mask = {"rigid_body": empty, "actuator": empty.clone()}
            with mock.patch.object(model, "_physics_token_mask", return_value=token_mask):
                output = model(**batch)
            torch.testing.assert_close(output.loss_components["mask"], torch.tensor(0.0))
            token_mask["actuator"][:, 0] = True
            with mock.patch.object(model, "_physics_token_mask", return_value=token_mask):
                output = model(**batch)
            prediction = model.mask_heads["actuator"](output.joint_embeddings)
            target = model._mask_targets(batch)["actuator"]
            expected = (prediction[:, 0] - target[:, 0]).square().mean()
            torch.testing.assert_close(output.loss_components["mask"], expected)
        finally:
            pipeline.PretrainingPipelineTest.tearDownClass()

    def test_profiler_writes_trace_and_stops(self) -> None:
        """Save a bounded CPU trace and release the profiler while training continues.

        Returns:
            None: Verifies trace files and that later steps retain no profiler.
        """
        with tempfile.TemporaryDirectory() as folder:
            args = TrainingArguments(output_dir=folder, use_cpu=True, report_to=[])
            state, control = TrainerState(), TrainerControl()
            callback = PretrainingProfiler(1)
            callback.on_train_begin(args, state, control)
            for _ in range(4):
                torch.ones(3).sum()
                callback.on_step_end(args, state, control)
            self.assertIsNone(callback._profiler)
            callback.on_train_end(args, state, control)
            output = Path(folder) / "profiler/rank-0"
            self.assertTrue((output / "trace.json").is_file())
            self.assertIn("aten::sum", (output / "operators.txt").read_text())
