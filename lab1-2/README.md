# Лабораторные работы 1–2: классификация и аугментация CIFAR-10

`train.py` обучает сверточную сеть на CIFAR-10. Параметр `--augmentation` выбирает режимы `none`, `basic` или `advanced`.

## Данные

Скачайте Python-архив CIFAR-10 с [официальной страницы](https://www.cs.toronto.edu/~kriz/cifar.html) и распакуйте в корень репозитория так, чтобы появился каталог `cifar-10-batches-py`. Код использует данные с диска; скачивание при обучении отключено.

## Запуск

```powershell
python -m pip install -r requirements.txt
python .\train.py --epochs 10 --augmentation basic
```

Результаты сохраняются в `results/`. Для сравнения режимов указывайте отдельные папки через `--output-dir`.
