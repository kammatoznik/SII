"""Train and evaluate a U-Net on local Oxford Pets segmentation images."""

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from data import PetSegmentationDataset, segmentation_metrics
from model import UNet


ROOT = Path(__file__).resolve().parent
IGNORE_INDEX = 255


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    batches = 0
    totals = [0, 0, 0, 0, 0, 0]

    with torch.set_grad_enabled(training):
        for images, masks in loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = loss_fn(logits, masks)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item()
            batches += 1
            metrics = segmentation_metrics(logits.detach(), masks, IGNORE_INDEX)
            for index in range(6):
                totals[index] += metrics[index]

    intersection, union, true_count, pred_count, correct, valid_count = totals
    dice = 2 * intersection / (true_count + pred_count) if true_count + pred_count else 1.0
    iou = intersection / union if union else 1.0
    pixel_accuracy = correct / valid_count if valid_count else 0.0
    return {
        "loss": total_loss / max(batches, 1),
        "dice": dice,
        "iou": iou,
        "pixel_accuracy": pixel_accuracy,
    }


@torch.no_grad()
def save_predictions(model, dataset, device, path: Path, limit: int = 6):
    model.eval()
    count = min(limit, len(dataset))
    indices = random.Random(42).sample(range(len(dataset)), count)
    figure, axes = plt.subplots(count, 3, figsize=(10, 3.4 * count), squeeze=False)

    for row, index in enumerate(indices):
        image, mask = dataset[index]
        logits = model(image.unsqueeze(0).to(device))
        prediction = logits.argmax(dim=1)[0].cpu().numpy()
        image_array = (image.permute(1, 2, 0).numpy() + 1.0) / 2.0
        mask_array = mask.numpy()

        axes[row, 0].imshow(np.clip(image_array, 0, 1))
        axes[row, 0].set_title("Исходное изображение")
        ground_truth = np.where(mask_array == IGNORE_INDEX, 0.5, mask_array)
        axes[row, 1].imshow(ground_truth, vmin=0, vmax=1, cmap="gray")
        axes[row, 1].set_title("Эталонная маска")
        axes[row, 2].imshow(prediction, vmin=0, vmax=1, cmap="gray")
        axes[row, 2].set_title("Предсказанная маска")
        for axis in axes[row]:
            axis.axis("off")

    figure.suptitle("Сегментация питомцев: примеры предсказаний", fontsize=15)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_loss_plot(history, path: Path):
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(epochs, [row["train_loss"] for row in history], marker="o", label="Train")
    axes[0].plot(epochs, [row["validation_loss"] for row in history], marker="o", label="Validation")
    axes[0].set(title="Cross-entropy loss", xlabel="Эпоха", ylabel="Loss")
    axes[1].plot(epochs, [row["validation_dice"] for row in history], marker="o", label="Dice")
    axes[1].plot(epochs, [row["validation_iou"] for row in history], marker="o", label="IoU")
    axes[1].set(title="Качество сегментации на validation", xlabel="Эпоха", ylabel="Метрика")
    axes[1].set_ylim(0, 1)
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("epochs и batch-size должны быть положительными, workers — неотрицательным")
    if args.image_size < 16 or args.image_size % 16:
        parser.error("image-size должен быть кратен 16 и не меньше 16")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_set = PetSegmentationDataset(args.data_dir, "train", args.image_size, augment=True)
    validation_set = PetSegmentationDataset(args.data_dir, "validation", args.image_size, augment=False)
    test_set = PetSegmentationDataset(args.data_dir, "test", args.image_size, augment=False)
    common = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_set, shuffle=True, **common)
    validation_loader = DataLoader(validation_set, shuffle=False, **common)
    test_loader = DataLoader(test_set, shuffle=False, **common)

    model = UNet().to(device)
    loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history = []
    best_iou = -1.0
    start_time = time.time()

    print(f"Устройство: {device}; train={len(train_set)}, validation={len(validation_set)}, test={len(test_set)}")
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, loss_fn, device, optimizer)
        validation_metrics = run_epoch(model, validation_loader, loss_fn, device)
        scheduler.step()
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "validation_loss": validation_metrics["loss"],
            "validation_dice": validation_metrics["dice"],
            "validation_iou": validation_metrics["iou"],
            "validation_pixel_accuracy": validation_metrics["pixel_accuracy"],
        }
        history.append(row)
        print(
            f"Эпоха {epoch:02d}/{args.epochs}: train loss={row['train_loss']:.4f}; "
            f"val loss={row['validation_loss']:.4f}; Dice={row['validation_dice']:.4f}; "
            f"IoU={row['validation_iou']:.4f}"
        )

        if validation_metrics["iou"] > best_iou:
            best_iou = validation_metrics["iou"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": {"num_classes": 2, "base_channels": 16},
                    "image_size": args.image_size,
                    "best_epoch": epoch,
                    "validation_iou": best_iou,
                },
                args.output_dir / "best_model.pth",
            )

    checkpoint = torch.load(args.output_dir / "best_model.pth", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = run_epoch(model, test_loader, loss_fn, device)
    save_loss_plot(history, args.output_dir / "training_history.png")
    save_predictions(model, test_set, device, args.output_dir / "predictions.png")
    results = {
        "dataset": "cvdl/oxford-pets",
        "dataset_source": "https://huggingface.co/datasets/cvdl/oxford-pets",
        "task": "binary pet/background segmentation; ambiguous boundary pixels ignored",
        "device": str(device),
        "image_size": args.image_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "best_epoch": checkpoint["best_epoch"],
        "best_validation_iou": checkpoint["validation_iou"],
        "test_loss": test_metrics["loss"],
        "test_dice": test_metrics["dice"],
        "test_iou": test_metrics["iou"],
        "test_pixel_accuracy": test_metrics["pixel_accuracy"],
        "elapsed_seconds": round(time.time() - start_time, 1),
        "history": history,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Итог на test: Dice={test_metrics['dice']:.4f}, IoU={test_metrics['iou']:.4f}, "
        f"pixel accuracy={test_metrics['pixel_accuracy']:.4f}"
    )
    print(f"Результаты сохранены в: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
