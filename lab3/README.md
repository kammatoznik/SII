# Лабораторная работа 3: генерация текста

Символьная LSTM-модель обучается на [Tiny Shakespeare с Hugging Face](https://huggingface.co/datasets/karpathy/tiny_shakespeare) и генерирует продолжение по начальному фрагменту.

## Данные

Датасет не хранится в Git. Скачайте [input.txt](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) и сохраните как `lab3/data/tiny_shakespeare.txt`.

## Запуск

```powershell
python -m pip install -r requirements.txt
python .\train.py --epochs 10
python .\generate.py --prompt "ROMEO:" --max-new-tokens 600
```

Модель, метрики и график сохраняются в `results/`; сгенерированный текст — в `results/generated.txt`.
