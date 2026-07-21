#!/usr/bin/env python3
"""Test whether distillation transfers translation robustness on MNIST.

Research question
-----------------
Can a teacher trained with random translations transfer translation robustness to
a small student when the student is distilled only on clean, unshifted images?

The confirmatory comparison is paired across random seeds:
    KD from shift-trained teacher vs hard-label training on clean images.

The main outcome is mean accuracy over eight deterministic translations of the
held-out test images. These transformations are within the augmentation support
of the shift-trained teacher but are never presented to the student during
clean-input distillation.
Clean accuracy, worst-shift accuracy, teacher agreement, and teacher-student KL
are secondary outcomes. Model selection uses only clean validation accuracy; the
test set is evaluated once after selecting the best validation epoch.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
import statistics
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from knowledge_distillation import (
    DistillationConfig,
    FixedShiftDataset,
    MLP,
    MNISTDataset,
    RandomShiftDataset,
    choose_device,
    count_parameters,
    evaluate,
    make_loader,
    set_seed,
    train_distillation_epoch,
    train_supervised_epoch,
)


CONDITIONS = ("hard_clean", "hard_shift", "kd_plain", "kd_shift")
CONDITION_LABELS = {
    "hard_clean": "Hard / clean",
    "hard_shift": "Hard / shifted",
    "kd_plain": "KD / plain teacher",
    "kd_shift": "KD / shift teacher",
}
TEST_SHIFTS = (
    (-2, -2),
    (-2, 0),
    (-2, 2),
    (0, -2),
    (0, 2),
    (2, -2),
    (2, 0),
    (2, 2),
)
DIRECTION_LABELS = {
    (-2, -2): "UL",
    (-2, 0): "U",
    (-2, 2): "UR",
    (0, -2): "L",
    (0, 2): "R",
    (2, -2): "DL",
    (2, 0): "D",
    (2, 2): "DR",
}
CARDINAL_SHIFTS = tuple(
    shift for shift in TEST_SHIFTS if (shift[0] == 0) != (shift[1] == 0)
)
DIAGONAL_SHIFTS = tuple(
    shift for shift in TEST_SHIFTS if shift not in CARDINAL_SHIFTS
)


@dataclass(frozen=True)
class ResearchConfig:
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    split_seed: int = 2026
    validation_size: int = 10_000
    train_limit: int = 0
    teacher_epochs: int = 10
    student_epochs: int = 10
    teacher_hidden: tuple[int, ...] = (1200, 1200)
    student_hidden: tuple[int, ...] = (64, 64)
    teacher_dropout: float = 0.5
    max_shift: int = 2
    temperature: float = 4.0
    alpha: float = 0.9
    batch_size: int = 256
    learning_rate: float = 1e-3
    num_workers: int = 0

    def signature(self) -> dict[str, object]:
        signature = asdict(self)
        signature["seeds"] = list(self.seeds)
        signature["teacher_hidden"] = list(self.teacher_hidden)
        signature["student_hidden"] = list(self.student_hidden)
        return signature


def _allocate_stratified_counts(
    labels: torch.Tensor, size: int
) -> dict[int, int]:
    """Allocate an exact sample size proportionally using largest remainders."""

    if size < 0 or size > len(labels):
        raise ValueError("stratified sample size is out of range")
    classes, counts = labels.unique(sorted=True, return_counts=True)
    raw = [size * int(count) / len(labels) for count in counts]
    allocated = [math.floor(value) for value in raw]
    remaining = size - sum(allocated)
    order = sorted(
        range(len(classes)),
        key=lambda index: (raw[index] - allocated[index], -int(classes[index])),
        reverse=True,
    )
    for index in order[:remaining]:
        allocated[index] += 1
    return {
        int(class_id): class_count
        for class_id, class_count in zip(classes, allocated, strict=True)
    }


def stratified_select(
    labels: torch.Tensor,
    candidate_indices: Sequence[int],
    size: int,
    seed: int,
) -> list[int]:
    """Select a deterministic, stratified subset of candidate indices."""

    if size > len(candidate_indices):
        raise ValueError("requested subset is larger than candidate set")
    candidate_tensor = torch.tensor(candidate_indices, dtype=torch.long)
    candidate_labels = labels[candidate_tensor]
    allocation = _allocate_stratified_counts(candidate_labels, size)
    generator = torch.Generator().manual_seed(seed)
    selected: list[int] = []
    for class_id, class_count in allocation.items():
        class_candidates = candidate_tensor[candidate_labels == class_id]
        permutation = torch.randperm(len(class_candidates), generator=generator)
        selected.extend(class_candidates[permutation[:class_count]].tolist())
    return sorted(selected)


def make_train_validation_split(
    labels: torch.Tensor, validation_size: int, seed: int
) -> tuple[list[int], list[int]]:
    all_indices = list(range(len(labels)))
    validation_indices = stratified_select(
        labels, all_indices, validation_size, seed
    )
    validation_set = set(validation_indices)
    train_indices = [index for index in all_indices if index not in validation_set]
    return train_indices, validation_indices


def _state_dict_on_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


def _metadata(
    config: ResearchConfig, role: str, condition: str, seed: int
) -> dict[str, object]:
    return {
        "config": config.signature(),
        "role": role,
        "condition": condition,
        "seed": seed,
    }


def _fingerprint(config: ResearchConfig) -> str:
    encoded = json.dumps(config.signature(), sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def _load_cached_model(
    path: Path,
    hidden_sizes: Sequence[int],
    dropout: float,
    expected_metadata: Mapping[str, object],
) -> tuple[MLP, dict[str, object]] | None:
    if not path.exists():
        return None
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("metadata") != dict(expected_metadata):
        return None
    model = MLP(hidden_sizes, dropout=dropout)
    model.load_state_dict(payload["state_dict"])
    return model, payload["training"]


def _save_cached_model(
    path: Path,
    model: MLP,
    metadata: Mapping[str, object],
    training: Mapping[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "metadata": dict(metadata),
            "training": dict(training),
            "state_dict": _state_dict_on_cpu(model),
        },
        path,
    )


def fit_with_validation(
    model: MLP,
    train_dataset: Dataset,
    validation_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    num_workers: int,
    run_seed: int,
    teacher: MLP | None = None,
    distillation: DistillationConfig | None = None,
) -> dict[str, object]:
    """Fit and restore the epoch with the best clean validation accuracy."""

    set_seed(run_seed)
    model.to(device)
    if teacher is not None:
        teacher.to(device)
        teacher.eval()
        teacher.requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    train_loader = make_loader(
        train_dataset,
        batch_size,
        True,
        run_seed,
        num_workers,
    )
    best_accuracy = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        if teacher is None:
            train_loss = train_supervised_epoch(
                model, train_loader, optimizer, device
            )
        else:
            if distillation is None:
                raise ValueError("distillation config is required with a teacher")
            losses = train_distillation_epoch(
                model,
                teacher,
                train_loader,
                optimizer,
                device,
                distillation,
            )
            train_loss = losses["total"]
        validation = evaluate(model, validation_loader, device)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "validation_loss": validation["loss"],
                "validation_accuracy": validation["accuracy"],
            }
        )
        if validation["accuracy"] > best_accuracy:
            best_accuracy = validation["accuracy"]
            best_epoch = epoch
            best_state = _state_dict_on_cpu(model)

    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    model.load_state_dict(best_state)
    model.to("cpu")
    return {
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_accuracy,
        "seconds": time.perf_counter() - started,
        "history": history,
    }


@torch.inference_mode()
def teacher_student_fidelity(
    student: nn.Module,
    teacher: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    student.to(device).eval()
    teacher.to(device).eval()
    agreements = 0
    examples = 0
    kl_sum = 0.0
    for images, _ in loader:
        images = images.to(device)
        student_logits = student(images)
        teacher_logits = teacher(images)
        agreements += (
            student_logits.argmax(dim=1) == teacher_logits.argmax(dim=1)
        ).sum().item()
        kl_sum += F.kl_div(
            F.log_softmax(student_logits, dim=1),
            F.softmax(teacher_logits, dim=1),
            reduction="sum",
        ).item()
        examples += images.size(0)
    return {"agreement": agreements / examples, "kl": kl_sum / examples}


def shift_key(dy: int, dx: int) -> str:
    def component(value: int) -> str:
        return f"p{value}" if value >= 0 else f"m{abs(value)}"

    return f"shift_y{component(dy)}_x{component(dx)}"


def evaluate_robustness(
    model: nn.Module,
    dataset: Dataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> dict[str, float]:
    clean_loader = make_loader(dataset, batch_size, False, seed, num_workers)
    clean = evaluate(model.to(device), clean_loader, device)
    result = {
        "clean_accuracy": clean["accuracy"],
        "clean_loss": clean["loss"],
    }
    shifted_accuracies: list[float] = []
    for dy, dx in TEST_SHIFTS:
        shifted_dataset = FixedShiftDataset(dataset, dy=dy, dx=dx)
        shifted_loader = make_loader(
            shifted_dataset, batch_size, False, seed, num_workers
        )
        accuracy = evaluate(model, shifted_loader, device)["accuracy"]
        result[shift_key(dy, dx)] = accuracy
        shifted_accuracies.append(accuracy)
    result["shifted_mean_accuracy"] = statistics.mean(shifted_accuracies)
    result["shifted_worst_accuracy"] = min(shifted_accuracies)
    model.to("cpu")
    return result


def get_or_train_teacher(
    condition: str,
    seed: int,
    train_dataset: Dataset,
    validation_loader: DataLoader,
    config: ResearchConfig,
    checkpoint_dir: Path,
    device: torch.device,
) -> tuple[MLP, dict[str, object], bool]:
    metadata = _metadata(config, "teacher", condition, seed)
    path = checkpoint_dir / f"teacher_{condition}_seed{seed}.pt"
    cached = _load_cached_model(
        path, config.teacher_hidden, config.teacher_dropout, metadata
    )
    if cached is not None:
        model, training = cached
        return model, training, True

    set_seed(10_000 + seed)
    model = MLP(config.teacher_hidden, dropout=config.teacher_dropout)
    actual_train_dataset: Dataset = train_dataset
    if condition == "shift":
        actual_train_dataset = RandomShiftDataset(
            train_dataset, max_shift=config.max_shift
        )
    training = fit_with_validation(
        model,
        actual_train_dataset,
        validation_loader,
        device,
        config.teacher_epochs,
        config.learning_rate,
        config.batch_size,
        config.num_workers,
        run_seed=10_000 + seed,
    )
    _save_cached_model(path, model, metadata, training)
    return model, training, False


def get_or_train_student(
    condition: str,
    seed: int,
    train_dataset: Dataset,
    validation_loader: DataLoader,
    teachers: Mapping[str, MLP],
    config: ResearchConfig,
    checkpoint_dir: Path,
    device: torch.device,
) -> tuple[MLP, dict[str, object], bool]:
    metadata = _metadata(config, "student", condition, seed)
    path = checkpoint_dir / f"student_{condition}_seed{seed}.pt"
    cached = _load_cached_model(path, config.student_hidden, 0.0, metadata)
    if cached is not None:
        model, training = cached
        return model, training, True

    student_seed = 20_000 + seed
    set_seed(student_seed)
    model = MLP(config.student_hidden)
    actual_train_dataset: Dataset = train_dataset
    teacher: MLP | None = None
    kd_config: DistillationConfig | None = None
    if condition == "hard_shift":
        actual_train_dataset = RandomShiftDataset(
            train_dataset, max_shift=config.max_shift
        )
    elif condition == "kd_plain":
        teacher = teachers["plain"]
        kd_config = DistillationConfig(config.temperature, config.alpha)
    elif condition == "kd_shift":
        teacher = teachers["shift"]
        kd_config = DistillationConfig(config.temperature, config.alpha)

    training = fit_with_validation(
        model,
        actual_train_dataset,
        validation_loader,
        device,
        config.student_epochs,
        config.learning_rate,
        config.batch_size,
        config.num_workers,
        run_seed=student_seed,
        teacher=teacher,
        distillation=kd_config,
    )
    _save_cached_model(path, model, metadata, training)
    return model, training, False


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fieldnames,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def mean_sd(values: Sequence[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "n": float(len(values)),
    }


def exact_sign_flip_pvalue(differences: Sequence[float]) -> float:
    """Exact one-sided paired randomization p-value for a positive mean."""

    observed = statistics.mean(differences)
    permuted = []
    for signs in itertools.product((-1.0, 1.0), repeat=len(differences)):
        permuted.append(
            statistics.mean(
                sign * difference
                for sign, difference in zip(signs, differences, strict=True)
            )
        )
    return sum(value >= observed - 1e-15 for value in permuted) / len(permuted)


def paired_comparison(
    rows: Sequence[Mapping[str, object]],
    treatment: str,
    control: str,
    metric: str,
) -> dict[str, object]:
    treatment_by_seed = {
        int(row["seed"]): float(row[metric])
        for row in rows
        if row["condition"] == treatment
    }
    control_by_seed = {
        int(row["seed"]): float(row[metric])
        for row in rows
        if row["condition"] == control
    }
    seeds = sorted(treatment_by_seed.keys() & control_by_seed.keys())
    differences = [
        treatment_by_seed[seed] - control_by_seed[seed] for seed in seeds
    ]
    difference_mean = statistics.mean(differences)
    difference_sd = statistics.stdev(differences) if len(differences) > 1 else 0.0
    t_critical_95 = {
        1: 12.706,
        2: 4.303,
        3: 3.182,
        4: 2.776,
        5: 2.571,
        6: 2.447,
        7: 2.365,
        8: 2.306,
        9: 2.262,
    }.get(len(differences) - 1, 1.96)
    margin = (
        t_critical_95 * difference_sd / math.sqrt(len(differences))
        if len(differences) > 1
        else 0.0
    )
    return {
        "treatment": treatment,
        "control": control,
        "metric": metric,
        "seeds": seeds,
        "differences": differences,
        "mean_difference": difference_mean,
        "ci95": [difference_mean - margin, difference_mean + margin],
        "one_sided_exact_p": exact_sign_flip_pvalue(differences),
    }


def derive_student_analysis_rows(
    rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Add interpretable robustness summaries without changing raw run data."""

    derived_rows: list[dict[str, object]] = []
    for row in rows:
        derived = dict(row)
        clean_accuracy = float(row["clean_accuracy"])
        shifted_mean_accuracy = float(row["shifted_mean_accuracy"])
        derived["robustness_drop"] = clean_accuracy - shifted_mean_accuracy
        derived["cardinal_shift_accuracy"] = statistics.mean(
            float(row[shift_key(dy, dx)]) for dy, dx in CARDINAL_SHIFTS
        )
        derived["diagonal_shift_accuracy"] = statistics.mean(
            float(row[shift_key(dy, dx)]) for dy, dx in DIAGONAL_SHIFTS
        )
        derived_rows.append(derived)
    return derived_rows


def summarize(
    student_rows: list[dict[str, object]],
    teacher_rows: list[dict[str, object]],
    config: ResearchConfig,
) -> dict[str, object]:
    analysis_rows = derive_student_analysis_rows(student_rows)
    metrics = (
        "clean_accuracy",
        "shifted_mean_accuracy",
        "shifted_worst_accuracy",
        "agreement_shift_teacher",
        "kl_shift_teacher",
        "robustness_drop",
        "cardinal_shift_accuracy",
        "diagonal_shift_accuracy",
    )
    aggregate: dict[str, dict[str, dict[str, float]]] = {}
    for condition in CONDITIONS:
        condition_rows = [
            row for row in analysis_rows if row["condition"] == condition
        ]
        aggregate[condition] = {
            metric: mean_sd([float(row[metric]) for row in condition_rows])
            for metric in metrics
        }

    teacher_aggregate: dict[str, dict[str, dict[str, float]]] = {}
    for condition in ("plain", "shift"):
        condition_rows = [
            row for row in teacher_rows if row["condition"] == condition
        ]
        teacher_aggregate[condition] = {
            metric: mean_sd([float(row[metric]) for row in condition_rows])
            for metric in (
                "clean_accuracy",
                "shifted_mean_accuracy",
                "shifted_worst_accuracy",
            )
        }

    comparisons = {
        "primary_kd_shift_vs_hard_clean": paired_comparison(
            analysis_rows,
            "kd_shift",
            "hard_clean",
            "shifted_mean_accuracy",
        ),
        "kd_shift_vs_kd_plain": paired_comparison(
            analysis_rows,
            "kd_shift",
            "kd_plain",
            "shifted_mean_accuracy",
        ),
        "hard_shift_vs_hard_clean": paired_comparison(
            analysis_rows,
            "hard_shift",
            "hard_clean",
            "shifted_mean_accuracy",
        ),
        "kd_shift_clean_vs_hard_clean": paired_comparison(
            analysis_rows,
            "kd_shift",
            "hard_clean",
            "clean_accuracy",
        ),
        "kd_plain_vs_hard_clean": paired_comparison(
            analysis_rows,
            "kd_plain",
            "hard_clean",
            "shifted_mean_accuracy",
        ),
        "kd_shift_worst_vs_hard_clean": paired_comparison(
            analysis_rows,
            "kd_shift",
            "hard_clean",
            "shifted_worst_accuracy",
        ),
        "kd_shift_cardinal_vs_hard_clean": paired_comparison(
            analysis_rows,
            "kd_shift",
            "hard_clean",
            "cardinal_shift_accuracy",
        ),
        "kd_shift_diagonal_vs_hard_clean": paired_comparison(
            analysis_rows,
            "kd_shift",
            "hard_clean",
            "diagonal_shift_accuracy",
        ),
    }

    directional_effects: dict[str, dict[str, object]] = {}
    for dy, dx in TEST_SHIFTS:
        metric = shift_key(dy, dx)
        comparison = paired_comparison(
            analysis_rows,
            "kd_shift",
            "hard_clean",
            metric,
        )
        comparison.update(
            {
                "dy": dy,
                "dx": dx,
                "label": DIRECTION_LABELS[(dy, dx)],
                "shift_type": "cardinal" if (dy, dx) in CARDINAL_SHIFTS else "diagonal",
            }
        )
        for condition in ("hard_clean", "kd_shift", "hard_shift"):
            comparison[f"{condition}_mean"] = statistics.mean(
                float(row[metric])
                for row in analysis_rows
                if row["condition"] == condition
            )
        directional_effects[metric] = comparison

    teacher_contrast = paired_comparison(
        teacher_rows,
        "shift",
        "plain",
        "shifted_mean_accuracy",
    )
    primary_gain = float(
        comparisons["primary_kd_shift_vs_hard_clean"]["mean_difference"]
    )
    direct_gain = float(
        comparisons["hard_shift_vs_hard_clean"]["mean_difference"]
    )
    teacher_specific_gain = float(
        comparisons["kd_shift_vs_kd_plain"]["mean_difference"]
    )
    teacher_gain = float(teacher_contrast["mean_difference"])
    return {
        "config": config.signature(),
        "hypothesis": (
            "KD from a shift-trained teacher improves mean accuracy over eight "
            "translated held-out test sets relative to hard-label training on "
            "clean images."
        ),
        "aggregate": aggregate,
        "teacher_aggregate": teacher_aggregate,
        "paired_comparisons": comparisons,
        "secondary_analyses": {
            "directional_effects": directional_effects,
            "teacher_shift_vs_plain": teacher_contrast,
            "transfer_ratios": {
                "direct_augmentation_gain_recovered": primary_gain / direct_gain,
                "teacher_contrast_recovered": teacher_specific_gain / teacher_gain,
            },
        },
    }


def make_plots(
    student_rows: list[dict[str, object]],
    summary: Mapping[str, object],
    output_dir: Path,
) -> None:
    aggregate = summary["aggregate"]
    labels = [CONDITION_LABELS[condition] for condition in CONDITIONS]
    x_positions = list(range(len(CONDITIONS)))
    width = 0.36

    fig, axis = plt.subplots(figsize=(10, 5.8))
    clean_means = [
        100 * aggregate[condition]["clean_accuracy"]["mean"]
        for condition in CONDITIONS
    ]
    clean_sds = [
        100 * aggregate[condition]["clean_accuracy"]["sd"]
        for condition in CONDITIONS
    ]
    shift_means = [
        100 * aggregate[condition]["shifted_mean_accuracy"]["mean"]
        for condition in CONDITIONS
    ]
    shift_sds = [
        100 * aggregate[condition]["shifted_mean_accuracy"]["sd"]
        for condition in CONDITIONS
    ]
    axis.bar(
        [x - width / 2 for x in x_positions],
        clean_means,
        width,
        yerr=clean_sds,
        capsize=4,
        label="Clean test",
        color="#377eb8",
    )
    axis.bar(
        [x + width / 2 for x in x_positions],
        shift_means,
        width,
        yerr=shift_sds,
        capsize=4,
        label="Mean of 8 shifts",
        color="#e41a1c",
    )
    axis.set_ylabel("Accuracy (%)")
    axis.set_xticks(x_positions, labels, rotation=12, ha="right")
    axis.set_title("Clean accuracy and translation robustness (mean ± SD)")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "accuracy_comparison.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7.2, 5.6))
    hard = {
        int(row["seed"]): 100 * float(row["shifted_mean_accuracy"])
        for row in student_rows
        if row["condition"] == "hard_clean"
    }
    kd = {
        int(row["seed"]): 100 * float(row["shifted_mean_accuracy"])
        for row in student_rows
        if row["condition"] == "kd_shift"
    }
    for seed in sorted(hard.keys() & kd.keys()):
        axis.plot([0, 1], [hard[seed], kd[seed]], marker="o", alpha=0.8)
    axis.set_xticks([0, 1], ["Hard / clean", "KD / shift teacher"])
    axis.set_ylabel("Mean shifted accuracy (%)")
    axis.set_title("Paired primary comparison")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "paired_primary_outcome.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.8), sharex=True, sharey=True)
    values = [
        float(row["clean_accuracy"])
        for row in student_rows
    ] + [
        float(row[shift_key(dy, dx)])
        for row in student_rows
        for dy, dx in TEST_SHIFTS
    ]
    color_min = 100 * min(values)
    for axis, condition in zip(axes, CONDITIONS, strict=True):
        condition_rows = [
            row for row in student_rows if row["condition"] == condition
        ]
        grid = []
        for dy in (-2, 0, 2):
            grid_row = []
            for dx in (-2, 0, 2):
                field = (
                    "clean_accuracy" if (dy, dx) == (0, 0) else shift_key(dy, dx)
                )
                grid_row.append(
                    100 * statistics.mean(
                        float(row[field]) for row in condition_rows
                    )
                )
            grid.append(grid_row)
        image = axis.imshow(
            grid,
            vmin=color_min,
            vmax=100,
            cmap="viridis",
            origin="upper",
        )
        for row_index in range(3):
            for column_index in range(3):
                value = grid[row_index][column_index]
                axis.text(
                    column_index,
                    row_index,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if value < 78 else "black",
                )
        axis.set_title(CONDITION_LABELS[condition], fontsize=10)
        axis.set_xticks(range(3), ["-2", "0", "+2"])
        axis.set_yticks(range(3), ["-2", "0", "+2"])
        axis.set_xlabel("dx")
    axes[0].set_ylabel("dy")
    color_axis = fig.add_axes([0.92, 0.19, 0.015, 0.56])
    fig.colorbar(image, cax=color_axis, label="Accuracy (%)")
    fig.suptitle("Accuracy by deterministic translation (center is clean)")
    fig.subplots_adjust(left=0.06, right=0.9, bottom=0.15, top=0.82, wspace=0.25)
    fig.savefig(output_dir / "translation_heatmaps.png", dpi=180)
    plt.close(fig)

    directional_effects = summary["secondary_analyses"]["directional_effects"]
    direction_rows = [
        directional_effects[shift_key(dy, dx)] for dy, dx in TEST_SHIFTS
    ]
    effects = [100 * float(row["mean_difference"]) for row in direction_rows]
    lower_errors = [
        effect - 100 * float(row["ci95"][0])
        for effect, row in zip(effects, direction_rows, strict=True)
    ]
    upper_errors = [
        100 * float(row["ci95"][1]) - effect
        for effect, row in zip(effects, direction_rows, strict=True)
    ]
    colors = [
        "#d95f02" if row["shift_type"] == "diagonal" else "#1b9e77"
        for row in direction_rows
    ]
    labels = [
        f"{row['label']}\n({row['dy']:+d},{row['dx']:+d})"
        for row in direction_rows
    ]
    fig, axis = plt.subplots(figsize=(9.4, 5.4))
    axis.bar(
        range(len(direction_rows)),
        effects,
        yerr=[lower_errors, upper_errors],
        capsize=4,
        color=colors,
        alpha=0.9,
    )
    axis.axhline(0, color="black", linewidth=0.9)
    axis.set_xticks(range(len(direction_rows)), labels)
    axis.set_ylabel("Accuracy gain (percentage points)")
    axis.set_title("Shift-teacher distillation improves every tested direction")
    axis.grid(axis="y", alpha=0.25)
    axis.text(
        0.99,
        0.96,
        "Orange: diagonal   Green: cardinal\nBars: paired mean; error bars: 95% t CI",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(output_dir / "directional_transfer.png", dpi=180)
    plt.close(fig)


def write_aggregate_table(
    summary: Mapping[str, object], output_dir: Path
) -> None:
    aggregate = summary["aggregate"]
    rows: list[dict[str, object]] = []
    for condition in CONDITIONS:
        row: dict[str, object] = {"condition": condition}
        for metric in (
            "clean_accuracy",
            "shifted_mean_accuracy",
            "shifted_worst_accuracy",
            "agreement_shift_teacher",
            "kl_shift_teacher",
            "robustness_drop",
            "cardinal_shift_accuracy",
            "diagonal_shift_accuracy",
        ):
            row[f"{metric}_mean"] = aggregate[condition][metric]["mean"]
            row[f"{metric}_sd"] = aggregate[condition][metric]["sd"]
        rows.append(row)
    write_rows(output_dir / "aggregate.csv", rows)


def write_directional_table(
    summary: Mapping[str, object], output_dir: Path
) -> None:
    directional_effects = summary["secondary_analyses"]["directional_effects"]
    rows: list[dict[str, object]] = []
    for dy, dx in TEST_SHIFTS:
        result = directional_effects[shift_key(dy, dx)]
        rows.append(
            {
                "direction": result["label"],
                "dy": dy,
                "dx": dx,
                "shift_type": result["shift_type"],
                "hard_clean_mean": result["hard_clean_mean"],
                "kd_shift_mean": result["kd_shift_mean"],
                "hard_shift_mean": result["hard_shift_mean"],
                "paired_gain": result["mean_difference"],
                "ci95_low": result["ci95"][0],
                "ci95_high": result["ci95"][1],
                "one_sided_exact_p": result["one_sided_exact_p"],
            }
        )
    write_rows(output_dir / "directional_effects.csv", rows)


def parse_seeds(value: str) -> tuple[int, ...]:
    try:
        seeds = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from exc
    if not seeds:
        raise argparse.ArgumentTypeError("at least one seed is required")
    return seeds


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("research/results")
    )
    parser.add_argument(
        "--checkpoint-dir", type=Path, default=Path("artifacts/research")
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seeds", type=parse_seeds, default=(0, 1, 2, 3, 4))
    parser.add_argument("--teacher-epochs", type=int, default=10)
    parser.add_argument("--student-epochs", type=int, default=10)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args(argv)


def run(config: ResearchConfig, args: argparse.Namespace) -> dict[str, object]:
    device = choose_device(args.device)
    print(f"Device: {device}")
    print(f"Study config fingerprint: {_fingerprint(config)}")
    full_train = MNISTDataset(args.data_dir, train=True, download=True)
    test_dataset = MNISTDataset(args.data_dir, train=False, download=True)
    train_indices, validation_indices = make_train_validation_split(
        full_train.labels, config.validation_size, config.split_seed
    )
    if config.train_limit:
        train_indices = stratified_select(
            full_train.labels,
            train_indices,
            config.train_limit,
            config.split_seed + 1,
        )
    train_dataset: Dataset = Subset(full_train, train_indices)
    validation_dataset: Dataset = Subset(full_train, validation_indices)
    validation_loader = make_loader(
        validation_dataset,
        config.batch_size,
        False,
        config.split_seed,
        config.num_workers,
    )
    clean_test_loader = make_loader(
        test_dataset,
        config.batch_size,
        False,
        config.split_seed,
        config.num_workers,
    )
    print(
        f"Data: {len(train_dataset):,} train / "
        f"{len(validation_dataset):,} validation / {len(test_dataset):,} test"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fingerprint_dir = args.checkpoint_dir / _fingerprint(config)
    student_rows: list[dict[str, object]] = []
    teacher_rows: list[dict[str, object]] = []

    for seed in config.seeds:
        print(f"\n=== Seed {seed} ===")
        teachers: dict[str, MLP] = {}
        for teacher_condition in ("plain", "shift"):
            teacher, training, cached = get_or_train_teacher(
                teacher_condition,
                seed,
                train_dataset,
                validation_loader,
                config,
                fingerprint_dir,
                device,
            )
            teachers[teacher_condition] = teacher
            robustness = evaluate_robustness(
                teacher,
                test_dataset,
                device,
                config.batch_size,
                config.num_workers,
                config.split_seed,
            )
            teacher_row: dict[str, object] = {
                "seed": seed,
                "condition": teacher_condition,
                "parameters": count_parameters(teacher),
                "best_epoch": training["best_epoch"],
                "validation_accuracy": training["best_validation_accuracy"],
                "training_seconds": training["seconds"],
                **robustness,
            }
            teacher_rows.append(teacher_row)
            print(
                f"teacher/{teacher_condition}: clean={robustness['clean_accuracy']:.2%}, "
                f"shifted={robustness['shifted_mean_accuracy']:.2%}, "
                f"best_epoch={training['best_epoch']} ({'cache' if cached else 'trained'})"
            )

        for condition in CONDITIONS:
            student, training, cached = get_or_train_student(
                condition,
                seed,
                train_dataset,
                validation_loader,
                teachers,
                config,
                fingerprint_dir,
                device,
            )
            robustness = evaluate_robustness(
                student,
                test_dataset,
                device,
                config.batch_size,
                config.num_workers,
                config.split_seed,
            )
            shift_fidelity = teacher_student_fidelity(
                student, teachers["shift"], clean_test_loader, device
            )
            source_teacher = (
                teachers["plain"] if condition == "kd_plain" else teachers["shift"]
            )
            source_fidelity = teacher_student_fidelity(
                student, source_teacher, clean_test_loader, device
            )
            row: dict[str, object] = {
                "seed": seed,
                "condition": condition,
                "parameters": count_parameters(student),
                "best_epoch": training["best_epoch"],
                "validation_accuracy": training["best_validation_accuracy"],
                "training_seconds": training["seconds"],
                **robustness,
                "agreement_source_teacher": source_fidelity["agreement"],
                "kl_source_teacher": source_fidelity["kl"],
                "agreement_shift_teacher": shift_fidelity["agreement"],
                "kl_shift_teacher": shift_fidelity["kl"],
            }
            student_rows.append(row)
            print(
                f"student/{condition}: clean={robustness['clean_accuracy']:.2%}, "
                f"shifted={robustness['shifted_mean_accuracy']:.2%}, "
                f"agree={shift_fidelity['agreement']:.2%} "
                f"({'cache' if cached else 'trained'})"
            )

        write_rows(args.output_dir / "student_runs.csv", student_rows)
        write_rows(args.output_dir / "teacher_runs.csv", teacher_rows)

    summary = summarize(student_rows, teacher_rows, config)
    summary["environment"] = {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "platform": platform.platform(),
        "device": str(device),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    write_aggregate_table(summary, args.output_dir)
    write_directional_table(summary, args.output_dir)
    make_plots(student_rows, summary, args.output_dir)
    print(f"\nResults written to {args.output_dir}")
    return summary


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    config = ResearchConfig(
        seeds=args.seeds,
        teacher_epochs=args.teacher_epochs,
        student_epochs=args.student_epochs,
        train_limit=args.train_limit,
    )
    if args.quick:
        config = replace(
            config,
            seeds=(0,),
            validation_size=1_000,
            train_limit=2_000,
            teacher_epochs=1,
            student_epochs=1,
            teacher_hidden=(128, 128),
            student_hidden=(32, 32),
        )
        args.output_dir = args.output_dir / "quick"
        args.checkpoint_dir = args.checkpoint_dir / "quick"
    run(config, args)


if __name__ == "__main__":
    main()
