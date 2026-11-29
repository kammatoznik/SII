"""Train a character-level LSTM on the local Tiny Shakespeare corpus."""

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

from model import CharLSTM


ROOT = Path(__file__).resolve().parent


def sample_batch(encoded_text: torch.Tensor, batch_size: int, sequence_length: int, device):
    """Sample random contiguous character windows and their one-character-shifted targets."""
    max_start = encoded_text.numel() - sequence_length - 1
    if max_start < 0:
        raise ValueError("Текстовая выборка короче sequence length.")
    starts = torch.randint(0, max_start + 1, (batch_size,)).tolist()
    windows = torch.stack([
        encoded_text[start : start + sequence_length + 1] for start in starts
    ])
    inputs = windows[:, :-1].to(device)
    targets = windows[:, 1:].to(device)
    return inputs, targets


@torch.no_grad()
def estimate_loss(model, data, loss_fn, batch_size, sequence_length, device, batches=20):
    """Estimate mean next-character loss on randomly sampled windows."""
    was_training = model.training
    model.eval()
    losses = []
    for _ in range(batches):
        inputs, targets = sample_batch(data, batch_size, sequence_length, device)
        logits, _ = model(inputs)
        loss = loss_fn(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        losses.append(loss.item())
    model.train(was_training)
    return sum(losses) / len(losses)


def save_loss_plot(history, path: Path):
    epochs = [row["epoch"] for row in history]
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(epochs, [row["train_loss"] for row in history], marker="o", label="Train loss")
    axis.plot(epochs, [row["validation_loss"] for row in history], marker="o", label="Validation loss")
    axis.set(title="Tiny Shakespeare: training progress", xlabel="Epoch", ylabel="Cross-entropy loss")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "tiny_shakespeare.txt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--steps-per-epoch", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--embedding-size", type=int, default=64)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1 or args.steps_per_epoch < 1 or args.batch_size < 1:
        parser.error("epochs, steps-per-epoch и batch-size должны быть положительными")
    if args.sequence_length < 2 or args.layers < 1:
        parser.error("sequence-length должен быть >= 2, layers должен быть >= 1")
    if not args.data.is_file():
        parser.error(f"Локальный файл датасета не найден: {args.data}. Проверьте путь через параметр --data")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text = args.data.read_text(encoding="utf-8")
    if len(text) < args.sequence_length * 3:
        parser.error("Текст слишком короткий для выбранной длины последовательности")

    # The HF dataset builder defines contiguous 90% / 5% / 5% train/validation/test splits.
    train_end = int(len(text) * 0.90)
    validation_end = int(len(text) * 0.95)
    train_text = text[:train_end]
    validation_text = text[train_end:validation_end]
    test_text = text[validation_end:]

    # Build the character vocabulary from training text only to avoid test leakage.
    vocabulary = sorted(set(train_text))
    char_to_id = {char: index for index, char in enumerate(vocabulary)}
    unseen_chars = (set(validation_text) | set(test_text)) - set(vocabulary)
    if unseen_chars:
        parser.error(f"В validation/test встретились символы, отсутствующие в train: {sorted(unseen_chars)!r}")
    encode = lambda part: torch.tensor([char_to_id[char] for char in part], dtype=torch.long)
    train_ids = encode(train_text)
    validation_ids = encode(validation_text)
    test_ids = encode(test_text)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_config = {
        "vocab_size": len(vocabulary),
        "embedding_size": args.embedding_size,
        "hidden_size": args.hidden_size,
        "num_layers": args.layers,
        "dropout": 0.2,
    }
    model = CharLSTM(**model_config).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history = []
    best_validation_loss = float("inf")
    start_time = time.time()

    print(f"Устройство: {device}; символов в словаре: {len(vocabulary)}; всего символов: {len(text):,}")
    print(f"Разбиение: train={len(train_text):,}, validation={len(validation_text):,}, test={len(test_text):,}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for _ in range(args.steps_per_epoch):
            inputs, targets = sample_batch(train_ids, args.batch_size, args.sequence_length, device)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(inputs)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        train_loss = sum(train_losses) / len(train_losses)
        validation_loss = estimate_loss(
            model, validation_ids, loss_fn, args.batch_size, args.sequence_length, device
        )
        scheduler.step()
        row = {"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss}
        history.append(row)
        print(f"Эпоха {epoch:02d}/{args.epochs}: train loss={train_loss:.4f}; "
              f"validation loss={validation_loss:.4f}")

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "vocabulary": vocabulary,
                "model_config": model_config,
                "best_epoch": epoch,
                "validation_loss": validation_loss,
            }, args.output_dir / "best_model.pt")

    checkpoint = torch.load(args.output_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss = estimate_loss(
        model, test_ids, loss_fn, args.batch_size, args.sequence_length, device, batches=50
    )
    save_loss_plot(history, args.output_dir / "loss_curve.png")
    metrics = {
        "dataset": "karpathy/tiny_shakespeare",
        "dataset_source": "https://huggingface.co/datasets/karpathy/tiny_shakespeare",
        "device": str(device),
        "text_characters": len(text),
        "vocabulary_size": len(vocabulary),
        "train_characters": len(train_text),
        "validation_characters": len(validation_text),
        "test_characters": len(test_text),
        "epochs": args.epochs,
        "steps_per_epoch": args.steps_per_epoch,
        "batch_size": args.batch_size,
        "sequence_length": args.sequence_length,
        "best_epoch": checkpoint["best_epoch"],
        "best_validation_loss": checkpoint["validation_loss"],
        "test_loss": test_loss,
        "elapsed_seconds": round(time.time() - start_time, 1),
        "history": history,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Test loss: {test_loss:.4f}")
    print(f"Лучшая модель и результаты сохранены в: {args.output_dir.resolve()}")
    print("Сгенерировать продолжение: python generate.py --checkpoint .\\results\\best_model.pt")


if __name__ == "__main__":
    main()
