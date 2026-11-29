"""Convert locally downloaded HF Oxford Pets Parquet files into paired PNGs."""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image


ROOT = Path(__file__).resolve().parent
PARQUET_DIR = ROOT / "data" / "parquet"
OUTPUT_DIR = ROOT / "data" / "processed"


def split_from_name(path: Path) -> str:
    name = path.name.lower()
    if name.startswith("train"):
        return "train"
    if name.startswith(("valid", "validation")):
        return "validation"
    if name.startswith("test"):
        return "test"
    raise ValueError(
        f"Не удалось определить split по имени {path.name}. Ожидаются train/valid/test-*.parquet"
    )


def decode_image(value, parquet_path: Path) -> Image.Image:
    """Decode a Hugging Face Image feature stored in a Parquet struct."""
    if isinstance(value, dict):
        raw = value.get("bytes")
        if raw is not None:
            return Image.open(BytesIO(raw)).copy()
        relative_path = value.get("path")
        if relative_path:
            image_path = Path(relative_path)
            if not image_path.is_absolute():
                image_path = parquet_path.parent / image_path
            if image_path.is_file():
                return Image.open(image_path).copy()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return Image.open(BytesIO(bytes(value))).copy()
    raise ValueError(f"Не удалось прочитать image feature из {parquet_path}")


def normalize_mask(mask: Image.Image) -> Image.Image:
    """Map Oxford trimap labels to pet=1, background=0, ambiguous=255."""
    values = np.asarray(mask.convert("L"), dtype=np.uint8)
    unique = set(np.unique(values).tolist())
    result = np.full(values.shape, 255, dtype=np.uint8)

    if unique.issubset({0, 1, 2}):
        # cvdl/oxford-pets card: 0 foreground, 1 background, 2 ambiguous.
        result[values == 0] = 1
        result[values == 1] = 0
        result[values == 2] = 255
    elif unique.issubset({1, 2, 3}):
        # Original Oxford-IIIT Pet trimaps: 1 foreground, 2 background, 3 border.
        result[values == 1] = 1
        result[values == 2] = 0
        result[values == 3] = 255
    else:
        raise ValueError(f"Неизвестные значения пикселей маски: {sorted(unique)}")
    return Image.fromarray(result, mode="L")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet-dir", type=Path, default=PARQUET_DIR,
                        help="Папка с train-*.parquet, valid-*.parquet и test-*.parquet")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    parquet_files = sorted(args.parquet_dir.rglob("*.parquet"))
    if not parquet_files:
        parser.error(
            f"В {args.parquet_dir} не найдены Parquet-файлы. Скачайте файлы cvdl/oxford-pets "
            "и положите их в data/parquet."
        )

    counters = {"train": 0, "validation": 0, "test": 0}
    for parquet_path in parquet_files:
        split = split_from_name(parquet_path)
        print(f"Обработка {parquet_path.name} → {split}")
        parquet = pq.ParquetFile(parquet_path)
        columns = set(parquet.schema_arrow.names)
        if not {"img", "msk"}.issubset(columns):
            raise ValueError(f"В {parquet_path.name} ожидаются столбцы img и msk; найдены: {sorted(columns)}")

        for batch in parquet.iter_batches(batch_size=args.batch_size, columns=["img", "msk"]):
            for row in batch.to_pylist():
                index = counters[split]
                filename = f"{index:05d}.png"
                image = decode_image(row["img"], parquet_path).convert("RGB")
                mask = normalize_mask(decode_image(row["msk"], parquet_path))
                image_dir = args.output_dir / split / "images"
                mask_dir = args.output_dir / split / "masks"
                image_dir.mkdir(parents=True, exist_ok=True)
                mask_dir.mkdir(parents=True, exist_ok=True)
                image.save(image_dir / filename, format="PNG")
                mask.save(mask_dir / filename, format="PNG")
                counters[split] += 1

    if not counters["train"] or not counters["validation"]:
        raise RuntimeError(
            f"Для обучения нужны train и validation splits; обработано: {counters}. "
            "Проверьте, что скачаны все parquet-файлы."
        )
    print("Готово. Изображения и маски:", counters)
    print(f"Результат сохранён в: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
