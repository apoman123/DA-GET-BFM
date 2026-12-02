"""Fit a causal FD angular correction using only original training episodes.

Requires feature caches from cache_fd_readout.py. The current local profile has
three variants per state. Selection uses an episode-held-out subset of the
training split; the original validation labels never enter gradient updates.
The unchanged normalized MSE, zero baseline, and fixed worst-1% cohort are audited
before a model is published. Existing source checkpoints remain read-only.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from model.fd_training import FdAngularCalibration, paired_angular_objective  # noqa: E402
from model.pretraining import (  # noqa: E402
    DaGetForPhysicsPretraining,
    DaGetPhysicsPretrainingConfig,
)  # noqa: E402
from scripts.cache_fd_readout import file_digest  # noqa: E402


def load_features(folder: Path, split: str, device: str) -> dict[str, Any]:
    """Load pinned, frozen features and group three variants per state.

    Args:
        folder (Path): Existing cache directory from cache_fd_readout.py.
        split (str): train or eval filename prefix.
        device (str): cpu or cuda for small readout training tensors.

    Returns:
        dict[str, Any]: Causal x [S,3,D+9], original base/target/scale [S,3,6],
        integer source/episode [S], and sorted source names. x contains only
        mixer features, asinh original angular predictions, and command summaries.

    Raises:
        ValueError: Variant identities, shapes, or causal descriptor counts differ.
        OSError: Cache files cannot be read.
    """
    data = torch.load(
        folder / f"{split}.pt", map_location="cpu", weights_only=False
    )
    descriptor = torch.load(
        folder / f"{split}_descriptors.pt",
        map_location="cpu",
        weights_only=True,
    )
    n = len(data["pooled"])
    if n % 3 or not torch.equal(
        data["probe"].reshape(-1, 3), torch.tensor([0, 1, 2]).expand(n // 3, -1)
    ):
        raise ValueError(
            "This repair requires executed + two grouped probe variants"
        )
    if descriptor.shape != (n, 6):
        raise ValueError(
            "Causal descriptor count does not match frozen features"
        )
    for key in ("episode", "frame", "record"):
        grouped = data[key].reshape(-1, 3)
        if not torch.equal(grouped, grouped[:, :1].expand_as(grouped)):
            raise ValueError("Grouped feature identities differ")
    names = sorted(
        {name.split("/")[0] for name in data["record_names"].values()}
    )
    lookup = {
        rid: names.index(name.split("/")[0])
        for rid, name in data["record_names"].items()
    }
    source = torch.tensor(
        [lookup[int(record)] for record in data["record"]]
    ).reshape(-1, 3)[:, 0]
    inputs = torch.cat(
        (data["pooled"], torch.asinh(data["prediction"][:, 3:]), descriptor), -1
    )
    result = dict(
        x=inputs.reshape(n // 3, 3, -1),
        base=data["prediction"].reshape(-1, 3, 6),
        target=data["target"].reshape(-1, 3, 6),
        scale=data["scale"].reshape(-1, 3, 6),
        source=source,
        episode=data["episode"].reshape(-1, 3)[:, 0],
        names=names,
    )
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in result.items()
    }


def evaluate(
    model: FdAngularCalibration,
    data: dict[str, Any],
    selected: torch.Tensor,
) -> tuple[list[dict[str, Any]], torch.Tensor]:
    """Compare unchanged angular MSE with original predictions and zero labels.

    Args:
        model (FdAngularCalibration): Current correction module in eval mode.
        data (dict): Grouped, causal feature tensors from load_features.
        selected (Tensor): Boolean state mask [S], on the data device.

    Returns:
        tuple[list[dict], Tensor]: Source/kind means, ratios, and physical RMSE;
        plus flat float64 angular squared errors divided by six [3*selected S].
        No loss-normalization statistics enter the reported raw metrics.
    """
    ids = selected.nonzero().flatten()
    with torch.inference_mode():
        prediction = torch.cat(
            [
                model.from_features(data["x"][chunk], data["base"][chunk])
                for chunk in ids.split(1024)
            ]
        )
    target = data["target"][ids]
    residual = prediction[..., 3:].double() - target[..., 3:].double()
    error = residual.square().sum(-1) / 6
    zero = target[..., 3:].double().square().sum(-1) / 6
    before = (
        data["base"][ids, ..., 3:].double() - target[..., 3:].double()
    ).square().sum(-1) / 6
    physical = (
        (residual * data["scale"][ids, ..., 3:].double()).square().mean(-1)
    )
    rows = []
    for source, name in enumerate(data["names"] + ["all"]):
        mask = (
            data["source"][ids] == source
            if name != "all"
            else torch.ones_like(ids, dtype=torch.bool)
        )
        if not mask.any():
            continue
        for kind, columns in (
            ("executed", slice(0, 1)),
            ("probe", slice(1, 3)),
            ("all", slice(0, 3)),
        ):
            old = float(before[mask, columns].mean())
            new = float(error[mask, columns].mean())
            baseline = float(zero[mask, columns].mean())
            rows.append(
                dict(
                    source=name,
                    kind=kind,
                    states=int(mask.sum()),
                    before_loss=old,
                    after_loss=new,
                    zero_loss=baseline,
                    after_to_zero=new / max(baseline, 1e-12),
                    after_to_before=new / max(old, 1e-12),
                    rmse_rad_s2=float(physical[mask, columns].mean().sqrt()),
                )
            )
    return rows, error.flatten().cpu()


def training_statistics(
    data: dict[str, Any],
    fit: torch.Tensor,
    populations: dict[str, int],
) -> dict[str, dict[str, float]]:
    """Estimate scales only from fitting episodes and weights from train populations.

    Args:
        data (dict): Original grouped training features and labels.
        fit (Tensor): [S] boolean mask excluding internal development episodes.
        populations (dict[str,int]): Full eligible training-state counts per source.

    Returns:
        dict[str, dict[str,float]]: Positive anchor_scale (executed target RMS,
        floor sqrt(.02)), probe_scale (original probe residual RMS, floor 1),
        and source_weight (inverse source frequency with eligible mean one).

    Raises:
        ValueError: A supervised source lacks fitting states or training population.
    """
    result = {}
    total = sum(populations.values())
    count = len(data["names"])
    for source, name in enumerate(data["names"]):
        mask = fit & (data["source"] == source)
        if not mask.any() or populations.get(name, 0) < 1:
            raise ValueError(f"No original training coverage for {name}")
        anchor = (
            data["target"][mask, 0, 3:].square().mean().clamp_min(0.02).sqrt()
        )
        probe = (
            (data["target"][mask, 1:, 3:] - data["base"][mask, 1:, 3:])
            .square()
            .mean()
            .clamp_min(1.0)
            .sqrt()
        )
        result[name] = dict(
            anchor_scale=float(anchor),
            probe_scale=float(probe),
            source_weight=total / (count * populations[name]),
        )
    return result


def fit_readout(
    data: dict[str, Any],
    statistics: dict[str, dict[str, float]],
    steps: int,
    hidden: int,
) -> tuple[FdAngularCalibration, list[dict[str, Any]], int]:
    """Fit a small calibrator and select it on disjoint training development episodes.

    Args:
        data (dict): Original train tensors; validation split is never passed here.
        statistics (dict): Positive source training scales and population weights.
        steps (int): Positive optimizer update budget.
        hidden (int): Positive calibration MLP width.

    Returns:
        tuple[FdAngularCalibration,list[dict],int]: Best module, held-out training
        curves, and selected update. Uniform-source state sampling uses 64 states
        per source; source weights are one in these already-balanced minibatches.
    """
    device = data["x"].device
    development = data["episode"] % 5 == 0
    fit = ~development
    model = FdAngularCalibration(data["x"].shape[-1] - 9, hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0)
    names = data["names"]
    groups = [
        (fit & (data["source"] == source)).nonzero().flatten()
        for source in range(len(names))
    ]
    anchor_scale = torch.tensor(
        [statistics[name]["anchor_scale"] for name in names], device=device
    )
    probe_scale = torch.tensor(
        [statistics[name]["probe_scale"] for name in names], device=device
    )
    best = None
    history = []
    for step in range(steps + 1):
        if step % 100 == 0 or step == steps:
            rows, _ = evaluate(model, data, development)
            anchors = [
                row["after_to_zero"]
                for row in rows
                if row["source"] != "all" and row["kind"] == "executed"
            ]
            probes = [
                row["after_to_before"]
                for row in rows
                if row["source"] != "all" and row["kind"] == "probe"
            ]
            score = (
                sum(math.log(max(value, 1e-8)) for value in anchors)
                / len(anchors)
                + sum(math.log(max(value, 1e-8)) for value in probes)
                / len(probes)
                + 10 * max(0, max(probes) - 1)
            )
            history.append(dict(step=step, score=score, metrics=rows))
            if best is None or score < best[0]:
                best = (score, copy.deepcopy(model.state_dict()), step)
            print(
                json.dumps(
                    dict(
                        step=step,
                        score=score,
                        worst_executed=max(anchors),
                        worst_probe_relative=max(probes),
                    )
                ),
                flush=True,
            )
        if step == steps:
            break
        ids = torch.cat(
            [
                group[torch.randint(len(group), (64,), device=device)]
                for group in groups
            ]
        )
        prediction = model.from_features(
            data["x"][ids], data["base"][ids]
        ).reshape(-1, 6)
        source = data["source"][ids].repeat_interleave(3)
        variants = len(ids) * 3
        batch = dict(
            fd_base_target=data["target"][ids].reshape(-1, 6),
            fd_base_mask=torch.ones(variants, dtype=torch.bool, device=device),
            fd_reference_rows=torch.arange(
                0, variants, 3, device=device
            ).repeat_interleave(3),
            fd_is_probe=torch.tensor([False, True, True], device=device).repeat(
                len(ids)
            ),
            fd_source_index=source,
            fd_source_weight=torch.ones(variants, device=device),
            fd_anchor_scale=anchor_scale[source],
            fd_probe_scale=probe_scale[source],
        )
        loss, _ = paired_angular_objective(
            prediction, data["base"][ids].reshape(-1, 6), batch, len(names)
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.load_state_dict(best[1])
    return model, history, best[2]


def main() -> None:
    """Publish a calibrated warm start only after unchanged validation metrics improve.

    Returns:
        None: Writes a training curve, statistics, validation/tail report, and,
        when accepted, a full local model suitable for init_from (not optimizer resume).

    Raises:
        ValueError: Provenance mismatches, splits overlap, or validation acceptance fails.
        OSError: Existing features/checkpoints or output artifacts cannot be accessed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint", type=Path, help="Exact uncalibrated base checkpoint"
    )
    parser.add_argument(
        "features",
        type=Path,
        help="Pinned feature cache from cache_fd_readout.py",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Derived repair-report/model directory",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=2000,
        help="Positive fitting update budget; default 2000",
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=256,
        help="Positive calibrator width; default 256",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
        help="Small readout training device",
    )
    parser.add_argument(
        "--gpu-fraction",
        type=float,
        default=0.08,
        help="CUDA allocator fraction in (0,1]; default .08",
    )
    args = parser.parse_args()
    if min(args.steps, args.hidden_size) < 1 or not 0 < args.gpu_fraction <= 1:
        raise ValueError(
            "Positive step/width budgets and GPU fraction in (0,1] are required"
        )
    torch.set_num_threads(2)
    torch.manual_seed(123)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    manifest = json.loads((args.features / "manifest.json").read_text())
    if manifest["weights_sha256"] != file_digest(
        args.checkpoint / "model.safetensors"
    ):
        raise ValueError("Feature-cache checkpoint weights differ")
    if set(manifest["splits"]["train"]["raw_episode_ids"]) & set(
        manifest["splits"]["eval"]["raw_episode_ids"]
    ):
        raise ValueError("Original training and validation episodes overlap")
    train = load_features(args.features, "train", args.device)
    validation = load_features(args.features, "eval", args.device)
    if train["names"] != validation["names"]:
        raise ValueError(
            "Source coverage differs; inspect the validation protocol"
        )
    statistics = training_statistics(
        train,
        train["episode"] % 5 != 0,
        manifest["splits"]["train"]["source_populations"],
    )
    calibrator, history, selected = fit_readout(
        train, statistics, args.steps, args.hidden_size
    )
    metrics, after = evaluate(
        calibrator,
        validation,
        torch.ones(len(validation["x"]), dtype=torch.bool, device=args.device),
    )
    before = (
        validation["base"][..., 3:].double()
        - validation["target"][..., 3:].double()
    ).square().sum(-1).flatten().cpu() / 6
    count = math.ceil(len(before) * 0.01)
    worst = before.argsort(descending=True)[:count]
    tail = dict(
        variants=count,
        before_top1_mse=float(before.topk(count).values.mean()),
        after_top1_mse=float(after.topk(count).values.mean()),
        before_fixed_cohort_mse=float(before[worst].mean()),
        after_fixed_cohort_mse=float(after[worst].mean()),
        before_p99=float(torch.quantile(before, 0.99)),
        after_p99=float(torch.quantile(after, 0.99)),
        before_top1_share=float(before.topk(count).values.sum() / before.sum()),
        after_top1_share=float(after.topk(count).values.sum() / after.sum()),
    )
    accepted = all(
        row["after_to_zero"] < 1
        for row in metrics
        if row["source"] != "all" and row["kind"] == "executed"
    )
    accepted &= all(
        row["after_to_before"] < 1
        for row in metrics
        if row["source"] != "all" and row["kind"] == "probe"
    )
    accepted &= tail["after_fixed_cohort_mse"] < tail["before_fixed_cohort_mse"]
    accepted &= tail["after_top1_mse"] < tail["before_top1_mse"]
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(
        protocol="Frozen base; fit only original train episodes; select on train-episode holdout; untouched original validation MSE",
        base_checkpoint=str(args.checkpoint),
        weights_sha256=manifest["weights_sha256"],
        accepted=bool(accepted),
        selected_step=selected,
        statistics=statistics,
        history=history,
        validation=metrics,
        tail=tail,
        source_manifest=manifest,
        loss="paired anchors, robust action changes, and source-local probe preservation",
    )
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    (args.output / "statistics.json").write_text(
        json.dumps(statistics, indent=2) + "\n"
    )
    if not accepted:
        raise ValueError(
            "Repair did not meet unchanged validation acceptance; no warm-start model published"
        )
    base = DaGetForPhysicsPretraining.from_pretrained(
        args.checkpoint, local_files_only=True
    ).cpu()
    config = DaGetPhysicsPretrainingConfig(
        **{
            **base.config.to_dict(),
            "fd_angular_calibration": True,
            "fd_calibration_hidden_size": args.hidden_size,
            "fd_base_loss": "paired",
            "fd_statistics": statistics,
        }
    )
    repaired = DaGetForPhysicsPretraining(config)
    missing, unexpected = repaired.load_state_dict(
        base.state_dict(), strict=False
    )
    if unexpected or set(missing) != {
        f"fd_angular_calibrator.{key}"
        for key in repaired.fd_angular_calibrator.state_dict()
    }:
        raise ValueError("Unexpected base-checkpoint migration differences")
    repaired.fd_angular_calibrator.load_state_dict(
        {key: value.cpu() for key, value in calibrator.state_dict().items()}
    )
    repaired.save_pretrained(args.output / "model")
    state = json.loads((args.checkpoint / "trainer_state.json").read_text())
    (args.output / "model/trainer_state.json").write_text(
        json.dumps(
            dict(
                global_step=state["global_step"],
                fd_calibration_step=selected,
                model_only=True,
            )
        )
    )
    print(
        json.dumps(
            dict(
                accepted=True,
                selected_step=selected,
                validation=metrics,
                tail=tail,
            ),
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
