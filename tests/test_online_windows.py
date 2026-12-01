"""Check bounded online physics against full episodes and sampler coverage."""

import copy
import json
import pickle
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader
from transformers import TrainingArguments

from model.configuration_da_get import DaGetConfig
from model.pretraining import DaGetForPhysicsPretraining, DaGetPhysicsPretrainingConfig
from model.training import build_physics_datasets, windowing
from model.training.dataset import _episode_options, joint_feature_config, load_source
from model.training.episodes import _proposals, process_episode
from model.training.eval_graph import PhysicsEvaluationGraph
from model.training.eval_loading import (
    EvaluationWindowBatches,
    EvaluationWindowLoader,
    evaluation_window_loader,
)
from model.training.frame_store import SampleIndex
from model.training.trainer import PhysicsPretrainingTrainer
from model.training.transport import PackedEvaluationBlock, PackedPhysicsBatch
from model.training.window_sampling import WindowEvaluationSampler, WindowGroupedSampler
from tests.test_ground import FEET, STAND

pytest_plugins = ("tests.test_online_pretraining",)


@pytest.mark.parametrize("steps", [[13, 0, 35, 1], [32] * 16, []])
def test_evaluation_blocks_preserve_logical_batches(steps: list[int]) -> None:
    """Check transport grouping, lazy slices, and Accelerate final-batch state.

    Args:
        steps (list[int]): Uneven, aligned, or empty episode lengths.

    Returns:
        None: Checks exact sample coverage and original batch boundaries after
        serialization, and end-of-loader state only on the final logical batch.
    """
    index = SampleIndex(steps, [1] * len(steps), True)
    sampler = EvaluationWindowBatches(index, 16, 8)
    blocks = []
    expected = []
    for message in sampler:
        batches = []
        for start in range(0, len(message), 8):
            ids = message[start : start + 8]
            batch = {
                "ids": torch.tensor(ids),
                "mask": torch.ones(len(ids), dtype=torch.bool),
            }
            batches.append(PackedPhysicsBatch(batch))
            expected.append(ids)
        blocks.append(
            pickle.loads(pickle.dumps(PackedEvaluationBlock(batches))).to("cpu")
        )
    prepared = mock.MagicMock()
    prepared.end_of_dataloader = False

    def messages() -> Iterator[PackedEvaluationBlock]:
        """Set prepared loader state while yielding each transport message.

        Returns:
            Iterator[PackedEvaluationBlock]: Blocks with final-message state updated in place.
        """
        for position, block in enumerate(blocks):
            prepared.end_of_dataloader = position == len(blocks) - 1
            yield block

    prepared.__iter__.side_effect = messages
    loader = EvaluationWindowLoader(prepared, index, 8)
    actual = []
    for position, batch in enumerate(loader):
        actual.append(batch["ids"].tolist())
        assert prepared.end_of_dataloader == (position == len(loader) - 1)
        assert prepared.remainder == len(index) % 8
        target = PackedPhysicsBatch(dict(batch))
        target.copy_from(batch)
        torch.testing.assert_close(target["ids"], batch["ids"])
    assert actual == expected
    assert sorted(value for batch in actual for value in batch) == list(
        range(len(index))
    )
    if len(index) % 8:
        assert actual[-1] == list(range(len(index) // 8 * 8, len(index)))


def test_packed_transport_preserves_values_and_storage_lifetimes() -> None:
    """Transport mixed tensor types using one owning buffer per dtype.

    Returns:
        None: Checks scalar, empty, noncontiguous, and mixed-dtype tensors,
        serialization, CPU transfer, and independence from original input mutation.
    """
    batch = {
        "first": torch.arange(12).reshape(3, 4).float().transpose(0, 1),
        "second": torch.tensor([1.5, -2.0]),
        "empty": torch.empty(0, 3),
        "integer": torch.tensor(3),
        "mask": torch.tensor([True, False]),
        "double": torch.tensor([0.1], dtype=torch.float64),
    }
    packed = PackedPhysicsBatch(batch)
    assert len(packed.buffers) == len({value.dtype for value in batch.values()})
    restored = pickle.loads(pickle.dumps(packed))
    decoded = restored.to("cpu")
    for key, expected in batch.items():
        torch.testing.assert_close(decoded[key], expected, rtol=0, atol=0)
    batch["second"].zero_()
    torch.testing.assert_close(
        decoded["second"], torch.tensor([1.5, -2.0]), rtol=0, atol=0
    )
    assert set(packed.keys()) == set(batch)
    assert len(packed) == len(batch)
    replacement = {key: value.clone() for key, value in decoded.items()}
    replacement["second"].add_(3)
    packed.copy_from(replacement)
    for key, value in replacement.items():
        torch.testing.assert_close(packed[key], value, rtol=0, atol=0)
    target = PackedPhysicsBatch(replacement)
    # Views from a transported batch take the one-copy-per-dtype fast path.
    target.copy_from(packed.to("cpu"))
    for key, value in replacement.items():
        torch.testing.assert_close(target[key], value, rtol=0, atol=0)


@pytest.mark.parametrize("steps", [[13, 0, 35, 1], [32] * 16, []])
def test_evaluation_window_order_preserves_batches(steps: list[int]) -> None:
    """Retain exact loss-only evaluation batch groups and final partial membership.

    Args:
        steps (list[int]): Uneven, aligned, or empty episode lengths.

    Returns:
        None: Checks every original batch appears intact exactly once and that
        the same physics window stays assigned to one worker in the aligned case.
    """
    index = SampleIndex(steps, [1] * len(steps), True)
    sampler = WindowEvaluationSampler(index, 16, 8, 4)
    order = list(sampler)
    assert len(sampler) == len(index)
    assert sorted(order) == list(range(len(index)))
    batches = [tuple(order[start : start + 8]) for start in range(0, len(order), 8)]
    expected = [
        tuple(range(start, min(start + 8, len(index))))
        for start in range(0, len(index), 8)
    ]
    assert sorted(batches) == sorted(expected)
    if len(index) % 8:
        assert batches[-1] == expected[-1]
    if steps == [32] * 16:
        owners = {}
        for position, batch in enumerate(batches):
            episode, frame, _ = index[batch[0]]
            owners.setdefault((episode, frame // 16), set()).add(position % 4)
        assert all(len(value) == 1 for value in owners.values())


@pytest.mark.parametrize("grouped", [False, True])
def test_window_samples_match_whole_episodes(
    online_case: tuple[Path, dict], grouped: bool
) -> None:
    """Compare histories, random proposals, targets, and boundaries after eviction.

    Args:
        online_case (tuple[Path, dict]): Mixed-source robot fixtures.
        grouped (bool): Whether samples group action variants by state.

    Returns:
        None: Asserts every sample matches whole-episode processing exactly.
    """
    root, original = online_case
    config = dict(original, group_variants=grouped, history_size=5)
    path = root / f"window-parity-{grouped}.json"
    path.write_text(json.dumps(config))
    whole = build_physics_datasets(path, root / "windows", online_preprocessing=True)
    small = build_physics_datasets(
        path,
        root / "windows",
        online_preprocessing=True,
        online_window_frames=3,
    )
    assert small.train.episodes.path == whole.train.episodes.path
    for expected, actual in [(whole.train, small.train), (whole.eval, small.eval)]:
        actual.episodes.cache_bytes = 1
        for i in torch.randperm(
            len(actual), generator=torch.Generator().manual_seed(1)
        ).tolist():
            left, right = expected[i], actual[i]
            assert left.keys() == right.keys()
            for key in left:
                if torch.is_tensor(left[key]):
                    torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
                else:
                    assert left[key] == right[key]
        assert len(actual.episodes._cache) == 1


@pytest.mark.parametrize("kind", ["recorded", "floating", "mujoco"])
def test_window_physics_long_episodes(
    online_case: tuple[Path, dict], kind: str
) -> None:
    """Verify derivatives, contact margins, next-frame effects, and proposal seeds.

    Args:
        online_case (tuple[Path, dict]): Robot fixtures and source templates.
        kind (str): Recorded arms, floating synthetic, or simulator contacts.

    Returns:
        None: Compares every output tensor across first, interior, and final windows.
    """
    root, original = online_case
    source = dict(original["sources"][0], steps=64, base_modes=["floating"])
    if kind == "mujoco":
        pytest.importorskip("mujoco")
        source.update(
            type="mujoco",
            contact_links=FEET,
            nominal_pose=STAND,
            gain_scale=3.0,
            push_probability=0.0,
        )
    elif kind == "recorded":
        source = original["sources"][1]
    records, trajectories = load_source(source, root, joint_feature_config(None), 0.02)
    trajectory = trajectories[0]
    # Exercise nested derivatives rather than relying on recorded derivatives.
    trajectory = replace(
        trajectory,
        velocities=None,
        accelerations=None,
        base_linear_velocity=None,
        base_angular_velocity=None,
        base_linear_acceleration=None,
        base_angular_acceleration=None,
    )
    record = records[trajectory.embodiment]
    options = _episode_options(original, source)
    full = process_episode(record, trajectory, seed=13, **options)
    for start in range(0, len(trajectory.positions), 7):
        stop = min(start + 7, len(trajectory.positions))
        actual = windowing.process_window(record, trajectory, start, stop, 13, options)
        for key, value in actual.items():
            expected = full[key] if value.ndim == 0 else full[key][start:stop]
            torch.testing.assert_close(value, expected, rtol=1e-5, atol=1e-6, msg=key)


def test_proposal_rng_slice_is_exact(online_case: tuple[Path, dict]) -> None:
    """Preserve proposal RNG ordering across bounded skip-buffer boundaries.

    Args:
        online_case (tuple[Path, dict]): Static robot fixture.

    Returns:
        None: Checks bitwise equality and that the global random stream is unchanged.
    """
    root, config = online_case
    records, _ = load_source(config["sources"][0], root, joint_feature_config(None))
    record = records[0]
    expected = _proposals(record, 10_001, 3, 17)
    state = torch.random.get_rng_state()
    for start, stop in [(0, 9), (5555, 5570), (9997, 10001)]:
        actual = windowing.proposal_slice(record, 10001, 3, 17, start, stop)
        torch.testing.assert_close(actual, expected[start:stop], rtol=0, atol=0)
    assert torch.equal(state, torch.random.get_rng_state())


def test_window_bounds_reads_and_spawn_workers(online_case: tuple[Path, dict]) -> None:
    """Bound physics frames and check range reads, spawn serialization, and ownership.

    Args:
        online_case (tuple[Path, dict]): Mixed-source fixtures.

    Returns:
        None: Confirms window reuse, cold worker caches, and no Arrow files.
    """
    root, original = online_case
    source = dict(original["sources"][0], steps=80)
    path = root / "window-bounds.json"
    path.write_text(json.dumps(dict(original, sources=[source], history_size=5)))
    data = build_physics_datasets(
        path, root / "window-bounds", online_preprocessing=True, online_window_frames=8
    ).train
    with mock.patch.object(
        windowing, "process_episode", wraps=process_episode
    ) as process:
        data.__getitems__([35, 36, 35])
        assert process.call_count == 1
        assert len(process.call_args.args[1].positions) <= 8 + 5 + 8
    store = data.episodes
    # Even direct callers can read across multiple windows.
    actual = store.frames(0, 0, 30, ["positions"])["positions"]
    expected = store[0][1]["positions"][:30]
    torch.testing.assert_close(actual, expected)
    actual.zero_()
    torch.testing.assert_close(
        store.frames(0, 0, 30, ["positions"])["positions"], expected
    )
    assert not pickle.loads(pickle.dumps(store))._cache
    serial = next(iter(DataLoader(data, batch_size=4)))
    parallel = next(
        iter(
            DataLoader(
                data, batch_size=4, num_workers=2, multiprocessing_context="spawn"
            )
        )
    )
    for key in serial:
        torch.testing.assert_close(serial[key], parallel[key])
    assert not list(store.path.glob("*.arrow"))


def test_window_prefetch_and_evaluation_loader(online_case: tuple[Path, dict]) -> None:
    """Check bounded background lookahead and real spawned evaluation transport.

    Args:
        online_case (tuple[Path, dict]): Mixed-source fixture paths and options.

    Returns:
        None: Confirms lookahead is consumed without recomputation, parent pickles
        drop thread state, and Accelerate gathers exactly all original samples.
    """
    from accelerate import Accelerator

    root, original = online_case
    path = root / "prefetch.json"
    path.write_text(
        json.dumps(
            dict(
                original,
                sources=[dict(original["sources"][0], steps=85)],
                history_size=5,
            )
        )
    )
    data = build_physics_datasets(
        path, root / "prefetch", online_preprocessing=True, online_window_frames=16
    )
    dataset = data.train
    store = dataset.episodes
    store.prefetch_plan = [{(0, 0): (0, 1)}]
    with (
        mock.patch(
            "torch.utils.data.get_worker_info", return_value=SimpleNamespace(id=0)
        ),
        mock.patch.object(
            store, "_compute_window", wraps=store._compute_window
        ) as compute,
    ):
        store._window(0, 0)
        assert store._prefetch_task is not None
        store._prefetch_task[1].result()
        store._window(0, 16)
        assert compute.call_count == 2
    restored = pickle.loads(pickle.dumps(store))
    assert restored._executor is None and restored._prefetch_task is None
    store._executor.shutdown()
    store._executor = None
    store._prefetch_task = None
    args = TrainingArguments(
        output_dir=str(root / "loader"),
        use_cpu=True,
        per_device_eval_batch_size=8,
        dataloader_num_workers=2,
        dataloader_prefetch_factor=1,
        dataloader_persistent_workers=False,
        dataloader_pin_memory=False,
    )
    args.dataloader_multiprocessing_context = "spawn"
    accelerator = Accelerator(cpu=True)
    trainer = SimpleNamespace(
        args=args, data_collator=data.collator(), accelerator=accelerator
    )
    loader = evaluation_window_loader(trainer, dataset)
    total = 0
    for batch in loader:
        gathered = accelerator.gather_for_metrics(torch.ones(8))
        total += gathered.numel()
        assert batch["joint_mask"].shape[0] <= 8
    assert total == len(dataset)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("lanes", [1, 8])
def test_window_sampler_coverage_epochs_and_locality(grouped: bool, lanes: int) -> None:
    """Visit uneven episode/window sizes exactly once with deterministic epoch order.

    Args:
        grouped (bool): Whether each state has one grouped or multiple variant samples.
        lanes (int): Worker/rank pools, including more lanes than some tail windows.

    Returns:
        None: Checks exact coverage, locality, empty datasets, and epoch reseeding.
    """
    index = SampleIndex([33, 0, 65, 1], [1, 1, 1 if grouped else 3, 1], grouped)
    sampler = WindowGroupedSampler(index, 8, 2, 8, 13, lanes=lanes)
    order = list(sampler)
    assert sorted(order) == list(range(len(index)))
    assert len(sampler) == len(index)
    assert order == list(sampler)
    windows = [(index[item][0], index[item][1] // 8) for item in order]
    # Short tail windows can contribute just one sample before rotation.
    assert sum(left == right for left, right in pairwise(windows)) > len(order) // 4
    sampler.set_epoch(1)
    assert order != list(sampler)
    assert sorted(sampler) == list(range(len(index)))
    assert list(WindowGroupedSampler(SampleIndex([], [], True), 8, 2, 8, 0)) == []
    assert np.unique(order).size == len(index)


def test_window_sampler_preserves_worker_ownership() -> None:
    """Avoid processing the same window independently in multiple DataLoader workers.

    Returns:
        None: Confirms every window is assigned to one of four simulated workers
        when episode/window sizes divide the microbatch cleanly.
    """
    index = SampleIndex([128] * 24, [1] * 24, True)
    sampler = WindowGroupedSampler(index, 32, 4, 16, 13, lanes=4)
    owners = {}
    for position, item in enumerate(sampler):
        episode, frame, _ = index[item]
        window = (episode, frame // 32)
        worker = (position // 16) % 4
        owners.setdefault(window, set()).add(worker)
    assert all(len(workers) == 1 for workers in owners.values())


@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_invalid_window_settings(online_case: tuple[Path, dict], value: object) -> None:
    """Reject malformed window lengths before any cache writes.

    Args:
        online_case (tuple[Path, dict]): Data configuration fixture.
        value (object): Invalid nonnegative integer value.

    Returns:
        None: Asserts the diagnostic identifies online_window_frames.
    """
    _, config = online_case
    with pytest.raises(ValueError, match="online_window_frames"):
        build_physics_datasets(
            config, online_preprocessing=True, online_window_frames=value
        )


def test_window_sampler_distributed_shards() -> None:
    """Keep complete coverage when Accelerate shards locality batches over ranks.

    Returns:
        None: Confirms disjoint rank samples and identical resume ordering.
    """
    from accelerate.data_loader import BatchSamplerShard
    from torch.utils.data import BatchSampler

    index = SampleIndex([32, 32], [1, 1], True)
    ranks = []
    for rank in range(2):
        sampler = WindowGroupedSampler(index, 8, 2, 8, 13)
        sampler.set_epoch(2)
        batches = BatchSamplerShard(
            BatchSampler(sampler, 8, False), num_processes=2, process_index=rank
        )
        first = list(batches)
        assert first == list(batches)
        ranks.append({item for batch in first for item in batch})
    assert not ranks[0] & ranks[1]
    assert ranks[0] | ranks[1] == set(range(len(index)))


def test_benchmark_uses_windowed_trainer(online_case: tuple[Path, dict]) -> None:
    """Run the bounded benchmark entry point with real windowed worker batches.

    Args:
        online_case (tuple[Path, dict]): Mixed-source fixtures in the workspace.

    Returns:
        None: Verifies sampler/Trainer integration and emitted throughput metrics.
    """
    root, config = online_case
    data_path = root / "benchmark-data.json"
    data_path.write_text(json.dumps(config))
    run_path = root / "benchmark-run.json"
    run_path.write_text(
        json.dumps(
            {
                "data_config": str(data_path),
                "cache_dir": str(root / "benchmark-cache"),
                "output_dir": str(root / "unused-output"),
                "online_preprocessing": True,
                "preset": "small",
                "hidden_size": 32,
                "num_hidden_layers": 1,
                "intermediate_size": 64,
                "per_device_train_batch_size": 2,
                "gradient_accumulation_steps": 2,
                "dataloader_num_workers": 2,
                "dataloader_persistent_workers": True,
                "dataloader_prefetch_factor": 1,
                "use_cpu": True,
                "report_to": "none",
            }
        )
    )
    output = root / "benchmark-result"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/benchmark_pretraining.py",
            str(run_path),
            "--output-dir",
            str(output),
            "--steps",
            "2",
            "--warmup",
            "0",
            "--window-frames",
            "3",
            "--samples-per-window",
            "1",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    metrics = json.loads((output / "benchmark.json").read_text())
    assert metrics["optimizer_steps"] == 2
    assert metrics["steady_samples_per_second"] > 0
    assert json.loads(run_path.read_text())["output_dir"] == str(root / "unused-output")


def test_cpu_validation_preserves_losses_and_gradients(
    online_case: tuple[Path, dict],
) -> None:
    """Validate before transfer and keep full model execution free of scalar waits.

    Args:
        online_case (tuple[Path, dict]): Mixed-source fixtures.

    Returns:
        None: Compares every gradient with the original validation path and
        confirms invalid mass matrices still fail in the CPU collator.
    """
    root, config = online_case
    path = root / "cpu-validation.json"
    path.write_text(json.dumps(config))
    data = build_physics_datasets(
        path, root / "cpu-validation", online_preprocessing=True, online_window_frames=3
    )
    collate = data.collator()
    samples = [data.train[0], data.train[-1]]
    batch = collate(samples)
    encoder = DaGetConfig(
        input_size=data.token_size,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        physics_masking=True,
        use_physics_cross_attention=True,
    )
    model = DaGetForPhysicsPretraining(
        DaGetPhysicsPretrainingConfig.from_encoder_config(
            encoder,
            head_type="linear_residual",
            physics_mask_ratio=0.15,
            use_contact_head=True,
            use_centroidal_head=True,
            use_sysid_head=True,
        )
    ).train()
    torch.manual_seed(11)
    expected = model(**batch)
    expected.loss.backward()
    gradients = {
        name: parameter.grad.clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    model.zero_grad(set_to_none=True)
    torch.manual_seed(11)
    with mock.patch.object(
        torch.Tensor, "__bool__", side_effect=AssertionError("device scalar wait")
    ):
        actual = model(**batch, validate_inputs=False)
    torch.testing.assert_close(actual.loss, expected.loss, rtol=0, atol=0)
    actual.loss.backward()
    for name, parameter in model.named_parameters():
        if name in gradients:
            torch.testing.assert_close(parameter.grad, gradients[name], rtol=0, atol=0)
    invalid = copy.deepcopy(samples[0])
    invalid["mass_matrix"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="mass_matrix"):
        collate([invalid])


def test_stable_gradient_buffers_preserve_optimizer_updates(
    online_case: tuple[Path, dict],
) -> None:
    """Keep accumulated updates and unused-parameter semantics during graph warmup.

    Args:
        online_case (tuple[Path, dict]): Mixed-source fixtures with no sysid labels.

    Returns:
        None: Confirms two AdamW updates match ordinary eager accumulation,
        used gradient addresses remain stable, and unused gradients stay None.
    """
    root, config = online_case
    path = root / "grad-buffers.json"
    path.write_text(json.dumps(config))
    data = build_physics_datasets(
        path, root / "grad-buffers", online_preprocessing=True
    )
    collate = data.collator()
    batch = collate([data.train[0], data.train[-1]])
    encoder = DaGetConfig(
        input_size=data.token_size,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        use_physics_cross_attention=True,
    )
    model = DaGetForPhysicsPretraining(
        DaGetPhysicsPretrainingConfig.from_encoder_config(
            encoder,
            head_type="linear_residual",
            use_sysid_head=True,
        )
    ).train()
    reference = copy.deepcopy(model)
    # Exercise the compiler lifecycle on CPU without compiling any kernels.
    # compute_loss is called before Accelerate wraps the model.
    with mock.patch.dict("os.environ"):
        args = TrainingArguments(
            output_dir=str(root / "grad-run"),
            use_cpu=True,
            report_to=[],
            torch_compile=True,
            torch_compile_backend="eager",
            torch_compile_mode="reduce-overhead",
        )
        trainer = PhysicsPretrainingTrainer(
            model=model, args=args, data_collator=collate
        )
    actual_optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    expected_optimizer = torch.optim.AdamW(reference.parameters(), lr=5e-4)
    pointers = None
    for _ in range(2):
        model.zero_grad()
        reference.zero_grad(set_to_none=True)
        for _ in range(4):
            (trainer.compute_loss(model, batch) / 4).backward()
            (reference(**batch).loss / 4).backward()
        current = {
            name: parameter.grad.data_ptr()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }
        if pointers is not None:
            assert current == pointers
        pointers = current
        assert all(
            parameter.grad is None for parameter in model.sysid_head.parameters()
        )
        actual_optimizer.step()
        expected_optimizer.step()

        for actual, expected in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA compilation requires a GPU"
)
def test_compiled_cuda_gradients_match_eager(
    online_case: tuple[Path, dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare real CUDA Graph accumulation with eager CUDA losses and gradients.

    Args:
        online_case (tuple[Path, dict]): Small physics source fixtures.
        monkeypatch (pytest.MonkeyPatch): Restores compiler cache settings after use.

    Returns:
        None: Checks two four-microbatch updates within FP32 fusion tolerances,
        including used-gradient retention and parameter updates between captures.
    """
    import torch._inductor.config as compiler_config

    root, config = online_case
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(root / "compiler"))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(root / "triton"))
    monkeypatch.setattr(compiler_config, "compile_threads", 1)
    torch.manual_seed(0)
    path = root / "cuda-parity.json"
    path.write_text(json.dumps(config))
    data = build_physics_datasets(path, root / "cuda-parity", online_preprocessing=True)
    batch = PackedPhysicsBatch(data.collator()([data.train[0], data.train[-1]])).to(
        "cuda"
    )
    encoder = DaGetConfig(
        input_size=data.token_size,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        use_physics_cross_attention=True,
    )
    model = (
        DaGetForPhysicsPretraining(
            DaGetPhysicsPretrainingConfig.from_encoder_config(
                encoder,
                head_type="linear_residual",
                use_contact_head=True,
                use_centroidal_head=True,
            )
        )
        .cuda()
        .train()
    )
    reference = copy.deepcopy(model)
    # Real eager warmups allocate scale constants and only used gradient buffers.
    for item in (model, reference):
        item(**batch, validate_inputs=False).loss.backward()
        item.zero_grad(set_to_none=False)
    model.compile(mode="reduce-overhead")
    actual_optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    expected_optimizer = torch.optim.AdamW(reference.parameters(), lr=5e-4)
    for _ in range(2):
        # Compare gradients at identical weights. Tiny fused FP32 differences
        # can otherwise compound through independent nonlinear AdamW updates.
        reference.load_state_dict(model.state_dict())
        model.zero_grad(set_to_none=False)
        reference.zero_grad(set_to_none=False)
        for _ in range(4):
            torch.compiler.cudagraph_mark_step_begin()
            expected = reference(**batch, validate_inputs=False).loss
            actual = model(**batch, validate_inputs=False).loss
            torch.testing.assert_close(actual, expected, rtol=3e-4, atol=1e-5)
            (expected / 4).backward()
            (actual / 4).backward()
        for actual_parameter, expected_parameter in zip(
            model.parameters(), reference.parameters()
        ):
            if expected_parameter.grad is not None:
                torch.testing.assert_close(
                    actual_parameter.grad, expected_parameter.grad, rtol=5e-4, atol=2e-5
                )
        actual_optimizer.step()
        expected_optimizer.step()
    model.eval()
    with torch.no_grad():
        graph = PhysicsEvaluationGraph(model, batch, None, None)
        component_sum = torch.zeros_like(graph.totals)
        for _ in range(2):
            batch["fd_target"].add_(0.125)
            expected = model.forward(**batch, validate_inputs=False)
            actual = graph.run(batch)
            torch.testing.assert_close(actual, expected.loss, rtol=1e-5, atol=1e-5)
            component_sum += torch.stack(
                [expected.loss_components[name] for name in graph.names]
            )
        torch.testing.assert_close(graph.totals, component_sum, rtol=1e-5, atol=1e-5)
    # Periodic evaluation must leave subsequent compiled training usable.
    model.train()
    model.zero_grad(set_to_none=False)
    model.forward(**batch, validate_inputs=False).loss.backward()
    expected_gradients = [
        parameter.grad.clone() if parameter.grad is not None else None
        for parameter in model.parameters()
    ]
    model.zero_grad(set_to_none=False)
    torch.compiler.cudagraph_mark_step_begin()
    model(**batch, validate_inputs=False).loss.backward()
    for parameter, expected_gradient in zip(model.parameters(), expected_gradients):
        if expected_gradient is not None:
            torch.testing.assert_close(
                parameter.grad, expected_gradient, rtol=5e-4, atol=2e-5
            )
