"""Run a bounded GPU effect-head learning check on repaired G1 probe labels.

The encoder is frozen from a specified checkpoint. Only effect parameters are
fitted; validation uses different episodes from the original evaluation split.
This is a wiring/learnability check, not a full-pretraining convergence result.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from model.pretraining import DaGetForPhysicsPretraining, rotation_from_6d  # noqa: E402
from model.training import (
    CollatorSettings,
    PhysicsDataCollator,
    PhysicsTrajectoryDataset,
)  # noqa: E402
from model.training.frame_store import ProcessedEpisodes  # noqa: E402
from scripts.diagnose_effect import TARGETS, TERMS, component_errors  # noqa: E402
from scripts.repair_effect_cache import add_current_velocities, replace_probe_targets  # noqa: E402


def prepare_batch(
    store: ProcessedEpisodes,
    identities: list[int],
    work: Path,
    settings: CollatorSettings,
    seed: int,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Build a reproducible repaired batch from existing selected G1 episodes.

    Args:
        store (ProcessedEpisodes): Original PoC cache with raw episode IDs.
        identities (list[int]): Original raw IDs of two selected split episodes.
        work (Path): Directory of verified replay trajectories.
        settings (CollatorSettings): Unchanged original collation settings.
        seed (int): Frame-selection seed and specification-noise seed.

    Returns:
        tuple[dict[str, Tensor], dict[str, Any]]: CPU collated batch and provenance,
            including old/new probe angular-speed maxima in rad/s.
    """
    records = store.records()
    lookup = {
        item["original_episode_id"]: index
        for index, item in enumerate(store._meta_all["episodes"])
    }
    items = []
    before, after = 0.0, 0.0
    for identity in identities:
        index = lookup[identity]
        rid = store.embodiment(index)
        episode = dict(store[index][1])
        before = max(
            before, float(episode["effect_angular_velocity"][:, 1:].norm(dim=-1).max())
        )
        trajectory = torch.load(
            work / f"trajectory-{identity:08d}.pt",
            weights_only=False,
            map_location="cpu",
        )
        replace_probe_targets(records[rid], episode, trajectory)
        add_current_velocities(records[rid], episode)
        after = max(
            after, float(episode["effect_angular_velocity"][:, 1:].norm(dim=-1).max())
        )
        items.append((rid, episode))
    dataset = PhysicsTrajectoryDataset(records, items, 25, group_variants=True)
    rng = random.Random(seed)
    indices = rng.sample(range(len(dataset)), min(256, len(dataset)))
    torch.manual_seed(seed)
    batch = PhysicsDataCollator(records, 25, settings)([dataset[i] for i in indices])
    return batch, dict(
        raw_episode_ids=identities,
        frames=len(indices),
        old_probe_angular_rad_s_max=before,
        repaired_probe_angular_rad_s_max=after,
    )


def predict_from_embeddings(
    model: DaGetForPhysicsPretraining,
    batch: dict[str, torch.Tensor],
    embeddings: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Run the residual effect head on frozen encoder embeddings.

    Args:
        model (DaGetForPhysicsPretraining): Residual model with a frozen encoder.
        batch (dict[str, Tensor]): GPU batch with causal reference tensors.
        embeddings (Tensor): Frozen [B, J, H] state embeddings.

    Returns:
        dict[str, Tensor]: Four differentiable, reference-adjusted predictions.
    """
    rows = batch["variant_rows"]
    distances = tuple(
        batch[name][rows]
        for name in (
            "spatial_distances",
            "ancestor_distances",
            "descendant_distances",
        )
    )
    mixed = model.effect_mixer(
        embeddings[rows], batch["effect_input"], distances, batch["joint_mask"][rows]
    )
    output = model.effect_head(mixed)
    values = (
        output[..., :3],
        rotation_from_6d(output[..., 3:9]),
        output[..., 9:12],
        output[..., 12:15],
    )
    predictions = {}
    for key, value in zip(TARGETS, values):
        reference = batch[key.replace("effect_", "effect_reference_", 1)]
        predictions[key] = (
            value @ reference if key == "effect_rotation" else value + reference
        )
    return predictions


def main() -> None:
    """Fit effect parameters and write train/held-out component curves on CUDA.

    Returns:
        None: Writes a bounded learning-check JSON and effect-only weights.

    Raises:
        ValueError: CUDA is unavailable or split episodes cannot be selected.
        OSError: Replay, source checkpoint, or output files cannot be accessed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    if not torch.cuda.is_available():
        raise ValueError("This bounded learning check requires CUDA")
    config = json.loads(args.config.read_text())
    data_config = json.loads(Path(config["data_config"]).read_text())
    settings = CollatorSettings.from_config(data_config)
    store = ProcessedEpisodes(args.source_cache)
    manifest = json.loads((args.source_cache / "subset_manifest.json").read_text())
    g1 = set(json.loads((args.rollouts / "g1_ground.done").read_text())["episodes"])
    batches, provenance = {}, {}
    for offset, split in enumerate(("train", "eval")):
        identities = sorted(g1 & set(manifest[split]["global_episode_ids"]))[:2]
        if len(identities) < 2:
            raise ValueError("Two G1 episodes per original split are required")
        batch, details = prepare_batch(
            store, identities, args.rollouts, settings, 42 + offset
        )
        batches[split] = {
            key: value.cuda() if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        provenance[split] = details
    model = DaGetForPhysicsPretraining.from_pretrained(args.checkpoint).cuda().eval()
    model.requires_grad_(False)
    for module in (model.effect_mixer, model.effect_head):
        module.requires_grad_(True)
    model.config.effect_prediction_mode = "residual"
    with torch.no_grad():
        model.effect_head[-1].weight.zero_()
        model.effect_head[-1].bias.zero_()
        model.effect_head[-1].bias[3:9] = torch.tensor(
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device="cuda"
        )
        embeddings = {
            split: model.encode(**batch).detach() for split, batch in batches.items()
        }
    parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    lr = config["learning_rate"]
    optimizer = torch.optim.AdamW(
        parameters, lr=lr, weight_decay=config.get("weight_decay", 0.0)
    )
    history = []
    for step in range(args.steps + 1):
        if step % 25 == 0 or step == args.steps:
            metrics = {"step": step}
            with torch.no_grad():
                for split, batch in batches.items():
                    errors = component_errors(
                        predict_from_embeddings(model, batch, embeddings[split]),
                        batch,
                        [1.0] * 4,
                    )
                    valid = batch["effect_mask"].any(-1)
                    means = errors[valid].mean(0).cpu().tolist()
                    metrics[split] = dict(zip(TERMS, means))
                    metrics[split]["total"] = sum(means)
            history.append(metrics)
            print(json.dumps(metrics), flush=True)
        if step == args.steps:
            break
        optimizer.zero_grad(set_to_none=True)
        warmup = max(1, config.get("warmup_steps", 0))
        for group in optimizer.param_groups:
            group["lr"] = lr * min((step + 1) / warmup, 1.0)
        batch = batches["train"]
        errors = component_errors(
            predict_from_embeddings(model, batch, embeddings["train"]), batch, [1.0] * 4
        )
        errors[batch["effect_mask"].any(-1)].sum(-1).mean().backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(
        protocol="Frozen old encoder; reset residual effect output; train/eval original disjoint episodes; bounded diagnostic, not convergence proof",
        provenance=provenance,
        history=history,
        peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    (args.output / "learning_check.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    torch.save(
        {
            "mixer": model.effect_mixer.state_dict(),
            "head": model.effect_head.state_dict(),
        },
        args.output / "effect_heads.pt",
    )


if __name__ == "__main__":
    main()
