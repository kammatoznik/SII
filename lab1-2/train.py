

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import CIFAR10CNN


CLASSES = ("самолёт", "автомобиль", "птица", "кот", "олень", "собака", "лягушка", "лошадь", "корабль", "грузовик")
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
REPO_ROOT = Path(__file__).resolve().parent.parent


def make_loaders(data_dir: Path, batch_size: int, workers: int, augmentation: str):
    train_steps = []
    if augmentation in ("basic", "advanced"):
        # The original lab's augmentations: small translations and mirroring.
        train_steps.extend([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
        ])
    if augmentation == "advanced":
        # Mild appearance and geometry changes, plus occasional partial occlusion.
        train_steps.extend([
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.RandomRotation(degrees=10),
        ])
    train_steps.extend([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    if augmentation == "advanced":
        train_steps.append(
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.10), ratio=(0.5, 2.0), value=0)
        )
    train_transform = transforms.Compose(train_steps)
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    train_set = datasets.CIFAR10(root=str(data_dir), train=True, download=False, transform=train_transform)
    test_set = datasets.CIFAR10(root=str(data_dir), train=False, download=False, transform=test_transform)
    kwargs = {"batch_size": batch_size, "num_workers": workers, "pin_memory": torch.cuda.is_available()}
    return DataLoader(train_set, shuffle=True, **kwargs), DataLoader(test_set, shuffle=False, **kwargs), test_set


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = count = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            count += labels.size(0)
    return total_loss / count, correct / count


def save_history(history, path: Path):
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [row["train_loss"] for row in history], marker="o", label="Обучающая выборка")
    axes[0].plot(epochs, [row["test_loss"] for row in history], marker="o", label="Тестовая выборка")
    axes[0].set(title="Функция потерь", xlabel="Эпоха", ylabel="Cross Entropy")
    axes[1].plot(epochs, [row["train_accuracy"] for row in history], marker="o", label="Обучающая выборка")
    axes[1].plot(epochs, [row["test_accuracy"] for row in history], marker="o", label="Тестовая выборка")
    axes[1].set(title="Точность классификации", xlabel="Эпоха", ylabel="Accuracy")
    axes[1].set_ylim(0, 1)
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend()
    figure.suptitle("Динамика обучения модели")
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def save_predictions(model, dataset, device, path: Path, limit: int = 16):
    model.eval()
    rng = random.Random(42)
    indices = rng.sample(range(len(dataset)), limit)
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    columns = 4
    rows = (limit + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(12, 3.4 * rows))
    axes = axes.flatten()
    with torch.no_grad():
        for position, index in enumerate(indices):
            image, target = dataset[index]
            logits = model(image.unsqueeze(0).to(device))
            probability = logits.softmax(1)[0]
            prediction = probability.argmax().item()
            confidence = probability[prediction].item() * 100
            rgb = (image * std + mean).clamp(0, 1).mul(255).byte().permute(1, 2, 0).cpu().numpy()
            correct = prediction == target
            axis = axes[position]
            axis.imshow(rgb)
            axis.set_title(
                f"Истина: {CLASSES[target]}\nПрогноз: {CLASSES[prediction]} ({confidence:.1f}%)",
                color="#15803d" if correct else "#b91c1c",
                fontsize=9,
            )
            axis.axis("off")
    for axis in axes[limit:]:
        axis.axis("off")
    figure.suptitle("Примеры классификации CIFAR-10", fontsize=15)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT,
                        help="Папка, внутри которой находится cifar-10-batches-py")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0, help="Windows-friendly default is 0")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--augmentation", choices=("none", "basic", "advanced"), default="advanced",
                        help="none: без аугментации; basic: RandomCrop + Flip; advanced: дополнительные преобразования")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader, test_set = make_loaders(
        args.data_dir, args.batch_size, args.workers, args.augmentation
    )
    model = CIFAR10CNN().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history, best_accuracy = [], 0.0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(model, train_loader, loss_fn, device, optimizer)
        test_loss, test_accuracy = run_epoch(model, test_loader, loss_fn, device)
        scheduler.step()
        row = {"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_accuracy,
               "test_loss": test_loss, "test_accuracy": test_accuracy}
        history.append(row)
        if test_accuracy >= best_accuracy:
            best_accuracy = test_accuracy
            torch.save({"model_state_dict": model.state_dict(), "classes": CLASSES,
                        "mean": MEAN, "std": STD, "epoch": epoch, "test_accuracy": test_accuracy},
                       args.output_dir / "best_model.pth")
        print(f"Эпоха {epoch:02d}/{args.epochs}: loss={train_loss:.4f}, точность train={train_accuracy:.1%}; "
              f"test loss={test_loss:.4f}, точность test={test_accuracy:.1%}")
    checkpoint = torch.load(args.output_dir / "best_model.pth", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    save_history(history, args.output_dir / "training_history.png")
    save_predictions(model, test_set, device, args.output_dir / "predictions.png")
    summary = {"dataset": "CIFAR-10", "classes": list(CLASSES), "device": str(device),
               "augmentation": args.augmentation,
               "epochs": args.epochs, "best_epoch": checkpoint["epoch"],
               "test_accuracy": checkpoint["test_accuracy"], "elapsed_seconds": round(time.time() - start, 1),
               "history": history}
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nЛучшая точность на тестовой выборке: {checkpoint['test_accuracy']:.1%} (эпоха {checkpoint['epoch']})")
    print(f"Результаты сохранены в: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
