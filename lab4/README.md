# Лабораторная работа 4: сегментация изображений

U-Net сегментирует кошек и собак из [cvdl/oxford-pets на Hugging Face](https://huggingface.co/datasets/cvdl/oxford-pets). Цель — бинарная маска «питомец/фон»; неоднозначные пиксели границы игнорируются.

## Данные

Скачайте все четыре Parquet-файла из [папки датасета](https://huggingface.co/datasets/cvdl/oxford-pets/tree/main/data) в `lab4/data/parquet/`, сохранив имена:

- `train-00000-of-00002.parquet`
- `train-00001-of-00002.parquet`
- `valid-00000-of-00001.parquet`
- `test-00000-of-00001.parquet`

Запустите `prepare_data.py`: он преобразует локальные Parquet-файлы в пары PNG внутри `data/processed/`. Скачивания из интернета в скрипте нет.

## Запуск

```powershell
python -m pip install -r requirements.txt
python .\prepare_data.py
python .\train.py --epochs 20 --image-size 128 --batch-size 8
```

Метрики и графики сохраняются в `results/`.
