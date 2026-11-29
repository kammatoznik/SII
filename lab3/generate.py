"""Generate a Shakespeare-style character sequence from a trained checkpoint."""

import argparse
from pathlib import Path

import torch

from model import CharLSTM


ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def generate(model, prompt, char_to_id, id_to_char, max_new_tokens, temperature, top_k, device):
    if temperature <= 0:
        raise ValueError("temperature должна быть больше нуля")
    unknown = sorted(set(prompt) - set(char_to_id))
    if unknown:
        raise ValueError(f"Символы отсутствуют в словаре модели: {unknown!r}")

    model.eval()
    input_ids = torch.tensor([[char_to_id[char] for char in prompt]], dtype=torch.long, device=device)
    logits, hidden = model(input_ids)
    generated = list(prompt)

    for _ in range(max_new_tokens):
        next_logits = logits[:, -1, :] / temperature
        if top_k > 0:
            k = min(top_k, next_logits.size(-1))
            threshold = torch.topk(next_logits, k).values[:, -1].unsqueeze(-1)
            next_logits = next_logits.masked_fill(next_logits < threshold, float("-inf"))
        probabilities = torch.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probabilities, num_samples=1)
        generated.append(id_to_char[next_id.item()])
        logits, hidden = model(next_id, hidden)

    return "".join(generated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "results" / "best_model.pt")
    parser.add_argument("--prompt", type=str, default="ROMEO:")
    parser.add_argument("--max-new-tokens", type=int, default=600)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "generated.txt")
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.top_k < 0:
        parser.error("max-new-tokens должен быть положительным, top-k не должен быть отрицательным")
    if not args.checkpoint.is_file():
        parser.error(f"Файл модели не найден: {args.checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    vocabulary = checkpoint["vocabulary"]
    char_to_id = {char: index for index, char in enumerate(vocabulary)}
    id_to_char = {index: char for char, index in char_to_id.items()}
    model = CharLSTM(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    result = generate(
        model, args.prompt, char_to_id, id_to_char,
        args.max_new_tokens, args.temperature, args.top_k, device,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(result, encoding="utf-8")
    print(result)
    print(f"\nТекст сохранён в: {args.output.resolve()}")


if __name__ == "__main__":
    main()
