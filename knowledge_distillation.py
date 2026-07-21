#!/usr/bin/env python3
"""Knowledge distillation on MNIST, inspired by Hinton et al. (2015).

The script trains and compares:
  1. a large teacher network,
  2. a small student trained only with hard labels, and
  3. the same small student trained with hard labels and the teacher's soft labels.

MNIST is downloaded and parsed with the Python standard library, so torchvision is
not required.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import shutil
import struct
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset


MNIST_URLS = {
    "train-images-idx3-ubyte.gz": (
        "https://storage.googleapis.com/cvdf-datasets/mnist/"
        "train-images-idx3-ubyte.gz"
    ),
    "train-labels-idx1-ubyte.gz": (
        "https://storage.googleapis.com/cvdf-datasets/mnist/"
        "train-labels-idx1-ubyte.gz"
    ),
    "t10k-images-idx3-ubyte.gz": (
        "https://storage.googleapis.com/cvdf-datasets/mnist/"
        "t10k-images-idx3-ubyte.gz"
    ),
    "t10k-labels-idx1-ubyte.gz": (
        "https://storage.googleapis.com/cvdf-datasets/mnist/"
        "t10k-labels-idx1-ubyte.gz"
    ),
}

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081
MNIST_BACKGROUND = -MNIST_MEAN / MNIST_STD


@dataclass(frozen=True)
class DistillationConfig:
    """Hyperparameters for the combined distillation objective."""

    temperature: float = 4.0
    alpha: float = 0.9

    def validate(self) -> None:
        if self.temperature <= 0:
            raise ValueError("temperature must be greater than zero")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")


class MNISTDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Minimal IDX-format MNIST dataset loader."""

    def __init__(self, root: Path, train: bool, download: bool = True) -> None:
        self.root = Path(root)
        self.raw_dir = self.root / "raw"
        if download:
            download_mnist(self.raw_dir)

        prefix = "train" if train else "t10k"
        image_path = self.raw_dir / f"{prefix}-images-idx3-ubyte.gz"
        label_path = self.raw_dir / f"{prefix}-labels-idx1-ubyte.gz"
        if not image_path.exists() or not label_path.exists():
            raise FileNotFoundError(
                f"MNIST files not found in {self.raw_dir}. Run without --no-download."
            )

        self.images = _read_idx_images(image_path)
        self.labels = _read_idx_labels(label_path)
        if len(self.images) != len(self.labels):
            raise ValueError("MNIST image and label counts do not match")

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Standard MNIST normalization. Keep the cached dataset as uint8 and only
        # convert the requested sample, which avoids a large in-memory float copy.
        image = self.images[index].to(torch.float32).div_(255.0)
        image = image.sub_(MNIST_MEAN).div_(MNIST_STD).unsqueeze(0)
        return image, self.labels[index]


def shift_image(
    image: torch.Tensor,
    dy: int,
    dx: int,
    fill_value: float = MNIST_BACKGROUND,
) -> torch.Tensor:
    """Translate an image without wrap-around, filling exposed pixels as black."""

    shifted = torch.full_like(image, fill_value)
    height, width = image.shape[-2:]
    if abs(dy) >= height or abs(dx) >= width:
        return shifted

    source_y = slice(max(0, -dy), min(height, height - dy))
    source_x = slice(max(0, -dx), min(width, width - dx))
    target_y = slice(max(0, dy), min(height, height + dy))
    target_x = slice(max(0, dx), min(width, width + dx))
    shifted[..., target_y, target_x] = image[..., source_y, source_x]
    return shifted


class RandomShiftDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Apply the paper's random pixel translation to a training dataset."""

    def __init__(self, dataset: Dataset, max_shift: int = 2) -> None:
        if max_shift < 0:
            raise ValueError("max_shift must be non-negative")
        self.dataset = dataset
        self.max_shift = max_shift

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, label = self.dataset[index]
        if self.max_shift == 0:
            return image, label
        dy, dx = torch.randint(
            -self.max_shift, self.max_shift + 1, size=(2,)
        ).tolist()
        return shift_image(image, dy, dx), label


class FixedShiftDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Apply one deterministic translation, useful for robustness evaluation."""

    def __init__(self, dataset: Dataset, dy: int, dx: int) -> None:
        self.dataset = dataset
        self.dy = dy
        self.dx = dx

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, label = self.dataset[index]
        return shift_image(image, self.dy, self.dx), label


class MLP(nn.Module):
    """A configurable fully connected classifier for 28x28 MNIST images."""

    def __init__(
        self,
        hidden_sizes: Sequence[int],
        dropout: float = 0.0,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        if not hidden_sizes:
            raise ValueError("hidden_sizes must contain at least one layer")

        layers: list[nn.Module] = [nn.Flatten()]
        input_size = 28 * 28
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            input_size = hidden_size
        layers.append(nn.Linear(input_size, num_classes))
        self.network = nn.Sequential(*layers)
        self.hidden_sizes = tuple(hidden_sizes)
        self.dropout = dropout

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images)


def download_mnist(raw_dir: Path) -> None:
    """Download any missing compressed MNIST files atomically."""

    raw_dir.mkdir(parents=True, exist_ok=True)
    for filename, url in MNIST_URLS.items():
        destination = raw_dir / filename
        if destination.exists():
            continue

        temporary = destination.with_suffix(destination.suffix + ".part")
        print(f"Downloading {filename} ...")
        request = urllib.request.Request(url, headers={"User-Agent": "kd-mnist/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                with temporary.open("wb") as output:
                    shutil.copyfileobj(response, output)
            temporary.replace(destination)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise


def _read_idx_images(path: Path) -> torch.Tensor:
    with gzip.open(path, "rb") as stream:
        data = stream.read()
    if len(data) < 16:
        raise ValueError(f"Invalid IDX image file: {path}")

    magic, count, rows, columns = struct.unpack(">IIII", data[:16])
    expected_size = 16 + count * rows * columns
    if magic != 2051 or len(data) != expected_size:
        raise ValueError(f"Invalid IDX image header or size: {path}")
    return torch.frombuffer(bytearray(data[16:]), dtype=torch.uint8).reshape(
        count, rows, columns
    )


def _read_idx_labels(path: Path) -> torch.Tensor:
    with gzip.open(path, "rb") as stream:
        data = stream.read()
    if len(data) < 8:
        raise ValueError(f"Invalid IDX label file: {path}")

    magic, count = struct.unpack(">II", data[:8])
    if magic != 2049 or len(data) != 8 + count:
        raise ValueError(f"Invalid IDX label header or size: {path}")
    return torch.frombuffer(bytearray(data[8:]), dtype=torch.uint8).to(torch.long)


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    config: DistillationConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return total, soft-target, and hard-target losses.

    KLDivLoss expects student log-probabilities as its first input. Multiplying the
    soft loss by T^2 keeps its gradient scale comparable as temperature changes,
    as described by Hinton et al.
    """

    config.validate()
    temperature = config.temperature
    student_log_probabilities = F.log_softmax(
        student_logits / temperature, dim=1
    )
    teacher_probabilities = F.softmax(teacher_logits / temperature, dim=1)
    soft_loss = F.kl_div(
        student_log_probabilities,
        teacher_probabilities,
        reduction="batchmean",
    ) * (temperature**2)
    hard_loss = F.cross_entropy(student_logits, labels)
    total_loss = config.alpha * soft_loss + (1.0 - config.alpha) * hard_loss
    return total_loss, soft_loss.detach(), hard_loss.detach()


def train_supervised_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(images), labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size
    return total_loss / total_examples


def train_distillation_epoch(
    student: nn.Module,
    teacher: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    config: DistillationConfig,
) -> dict[str, float]:
    student.train()
    teacher.eval()
    totals = {"total": 0.0, "soft": 0.0, "hard": 0.0}
    total_examples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        # The teacher only supplies targets. No gradient or dropout is wanted here.
        with torch.inference_mode():
            teacher_logits = teacher(images)

        optimizer.zero_grad(set_to_none=True)
        student_logits = student(images)
        loss, soft_loss, hard_loss = distillation_loss(
            student_logits, teacher_logits, labels, config
        )
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        totals["total"] += loss.item() * batch_size
        totals["soft"] += soft_loss.item() * batch_size
        totals["hard"] += hard_loss.item() * batch_size
        total_examples += batch_size

    return {name: value / total_examples for name, value in totals.items()}


@torch.inference_mode()
def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        total_loss += F.cross_entropy(logits, labels, reduction="sum").item()
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_examples += labels.size(0)

    return {
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
    }


def fit_supervised(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
) -> dict[str, float]:
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    model.to(device)
    metrics: dict[str, float] = {}
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        train_loss = train_supervised_epoch(model, train_loader, optimizer, device)
        metrics = evaluate(model, test_loader, device)
        elapsed = time.perf_counter() - started
        print(
            f"[{name}] epoch {epoch:02d}/{epochs:02d} "
            f"train_loss={train_loss:.4f} test_loss={metrics['loss']:.4f} "
            f"accuracy={metrics['accuracy']:.2%} time={elapsed:.1f}s"
        )
    return metrics


def fit_distilled(
    student: nn.Module,
    teacher: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    config: DistillationConfig,
) -> dict[str, float]:
    optimizer = torch.optim.Adam(student.parameters(), lr=learning_rate)
    teacher.to(device)
    student.to(device)
    teacher.requires_grad_(False)
    metrics: dict[str, float] = {}

    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        losses = train_distillation_epoch(
            student, teacher, train_loader, optimizer, device, config
        )
        metrics = evaluate(student, test_loader, device)
        elapsed = time.perf_counter() - started
        print(
            f"[distilled student] epoch {epoch:02d}/{epochs:02d} "
            f"loss={losses['total']:.4f} "
            f"(soft={losses['soft']:.4f}, hard={losses['hard']:.4f}) "
            f"test_loss={metrics['loss']:.4f} "
            f"accuracy={metrics['accuracy']:.2%} time={elapsed:.1f}s"
        )
    return metrics


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def save_checkpoint(
    path: Path,
    model: MLP,
    metrics: dict[str, float],
    role: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "role": role,
            "hidden_sizes": model.hidden_sizes,
            "dropout": model.dropout,
            "state_dict": model.state_dict(),
            "metrics": metrics,
        },
        path,
    )


def limit_dataset(dataset: Dataset, limit: int) -> Dataset:
    if limit <= 0 or limit >= len(dataset):
        return dataset
    return Subset(dataset, range(limit))


def parse_hidden_sizes(value: str) -> tuple[int, ...]:
    try:
        sizes = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use comma-separated integers") from exc
    if not sizes or any(size <= 0 for size in sizes):
        raise argparse.ArgumentTypeError("all hidden sizes must be positive")
    return sizes


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a teacher and compare ordinary vs distilled MNIST students."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--teacher-epochs", type=int, default=10)
    parser.add_argument("--student-epochs", type=int, default=10)
    parser.add_argument(
        "--teacher-hidden",
        type=parse_hidden_sizes,
        default=(1200, 1200),
        help="comma-separated hidden sizes (default: 1200,1200)",
    )
    parser.add_argument(
        "--student-hidden",
        type=parse_hidden_sizes,
        default=(300, 300),
        help="comma-separated hidden sizes (default: 300,300)",
    )
    parser.add_argument("--teacher-dropout", type=float, default=0.5)
    parser.add_argument(
        "--teacher-shift",
        type=int,
        default=2,
        help="maximum random MNIST translation in pixels for teacher training",
    )
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.9,
        help="weight of the teacher's soft-target loss",
    )
    parser.add_argument(
        "--limit-train",
        type=int,
        default=0,
        help="use only the first N training examples (0 means all)",
    )
    parser.add_argument(
        "--limit-test",
        type=int,
        default=0,
        help="use only the first N test examples (0 means all)",
    )
    args = parser.parse_args(argv)

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.teacher_epochs <= 0 or args.student_epochs <= 0:
        parser.error("epoch counts must be positive")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if not 0.0 <= args.teacher_dropout < 1.0:
        parser.error("--teacher-dropout must be in [0, 1)")
    if args.teacher_shift < 0:
        parser.error("--teacher-shift must be non-negative")
    try:
        DistillationConfig(args.temperature, args.alpha).validate()
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    device = choose_device(args.device)
    config = DistillationConfig(args.temperature, args.alpha)
    print(f"Using device: {device}")

    full_train_dataset = MNISTDataset(
        args.data_dir, train=True, download=not args.no_download
    )
    full_test_dataset = MNISTDataset(
        args.data_dir, train=False, download=not args.no_download
    )
    train_dataset = limit_dataset(full_train_dataset, args.limit_train)
    test_dataset = limit_dataset(full_test_dataset, args.limit_test)
    teacher_train_dataset = RandomShiftDataset(train_dataset, args.teacher_shift)
    print(f"Dataset: {len(train_dataset):,} train / {len(test_dataset):,} test")

    test_loader = make_loader(
        test_dataset, args.batch_size, False, args.seed, args.num_workers
    )

    set_seed(args.seed)
    teacher = MLP(args.teacher_hidden, dropout=args.teacher_dropout)
    teacher_parameters = count_parameters(teacher)
    print(f"Teacher parameters: {teacher_parameters:,}")
    teacher_metrics = fit_supervised(
        "teacher",
        teacher,
        make_loader(
            teacher_train_dataset,
            args.batch_size,
            True,
            args.seed,
            args.num_workers,
        ),
        test_loader,
        device,
        args.teacher_epochs,
        args.learning_rate,
    )
    save_checkpoint(args.output_dir / "teacher.pt", teacher, teacher_metrics, "teacher")

    # Resetting to the same seed makes the two students start from identical weights.
    student_seed = args.seed + 1
    set_seed(student_seed)
    baseline_student = MLP(args.student_hidden)
    student_parameters = count_parameters(baseline_student)
    print(
        f"Student parameters: {student_parameters:,} "
        f"({student_parameters / teacher_parameters:.1%} of teacher)"
    )
    baseline_metrics = fit_supervised(
        "baseline student",
        baseline_student,
        make_loader(
            train_dataset,
            args.batch_size,
            True,
            student_seed,
            args.num_workers,
        ),
        test_loader,
        device,
        args.student_epochs,
        args.learning_rate,
    )
    save_checkpoint(
        args.output_dir / "baseline_student.pt",
        baseline_student,
        baseline_metrics,
        "baseline_student",
    )

    set_seed(student_seed)
    distilled_student = MLP(args.student_hidden)
    distilled_metrics = fit_distilled(
        distilled_student,
        teacher,
        make_loader(
            train_dataset,
            args.batch_size,
            True,
            student_seed,
            args.num_workers,
        ),
        test_loader,
        device,
        args.student_epochs,
        args.learning_rate,
        config,
    )
    save_checkpoint(
        args.output_dir / "distilled_student.pt",
        distilled_student,
        distilled_metrics,
        "distilled_student",
    )

    results = {
        "device": str(device),
        "train_examples": len(train_dataset),
        "test_examples": len(test_dataset),
        "teacher_parameters": teacher_parameters,
        "student_parameters": student_parameters,
        "distillation": asdict(config),
        "teacher": teacher_metrics,
        "baseline_student": baseline_metrics,
        "distilled_student": distilled_metrics,
        "distilled_accuracy_gain": (
            distilled_metrics["accuracy"] - baseline_metrics["accuracy"]
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print("\nFinal comparison")
    print(f"  Teacher:           {teacher_metrics['accuracy']:.2%}")
    print(f"  Baseline student:  {baseline_metrics['accuracy']:.2%}")
    print(f"  Distilled student: {distilled_metrics['accuracy']:.2%}")
    print(
        "  Distillation gain: "
        f"{100 * results['distilled_accuracy_gain']:+.2f} percentage points"
    )
    print(f"Saved results to {results_path}")


if __name__ == "__main__":
    main()
