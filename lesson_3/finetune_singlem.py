"""Fine-tune SingLEM's final projection and a classifier on local Neiry trials."""

from collections import Counter

import numpy as np
import torch

from singlem_turns import (
    CLASS_NAMES, LOCAL_HEAD_PATH, MODEL_RATE, RECORDINGS, ROOT,
    WINDOW_SECONDS, SingLEMEncoder, prepare_windows,
)

OUTPUT = ROOT / ".mi-model" / "neiry-finetuned.pt"


def main():
    windows, labels = [], []
    for path in sorted(RECORDINGS.glob("*/*.npz")):
        with np.load(path, allow_pickle=False) as trial:
            label = trial["label"].item()
            prepared, valid = prepare_windows(trial["window"][None, ...], int(trial["rate"].item()))
        if valid[0] and label in CLASS_NAMES:
            windows.append(prepared[0])
            labels.append(CLASS_NAMES.index(label))
    counts = Counter(labels)
    if any(counts[index] < 3 for index in range(3)):
        raise SystemExit("Нужно минимум по три годные пробы каждого класса")

    torch.manual_seed(42)
    encoder = SingLEMEncoder().model
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    for parameter in encoder.DimRedLayer.parameters():
        parameter.requires_grad = True
    encoder.eval()

    head = torch.nn.Linear(4 * WINDOW_SECONDS * 16, 3)
    if LOCAL_HEAD_PATH.is_file():
        with np.load(LOCAL_HEAD_PATH, allow_pickle=False) as previous:
            weight = previous["weights"] / previous["scale"]
            bias = previous["bias"] - weight @ previous["mean"]
            with torch.no_grad():
                head.weight.copy_(torch.tensor(weight, dtype=torch.float32))
                head.bias.copy_(torch.tensor(bias, dtype=torch.float32))

    data = torch.from_numpy(np.stack(windows))
    target = torch.tensor(labels)
    class_weights = torch.tensor([len(labels) / (3 * counts[i]) for i in range(3)], dtype=torch.float32)
    optimizer = torch.optim.AdamW([
        {"params": encoder.DimRedLayer.parameters(), "lr": 1e-5},
        {"params": head.parameters(), "lr": 1e-4},
    ])
    for epoch in range(30):
        optimizer.zero_grad()
        features, _, _ = encoder(data.reshape(-1, WINDOW_SECONDS, MODEL_RATE))
        logits = head(features.reshape(len(data), -1))
        loss = torch.nn.functional.cross_entropy(logits, target, weight=class_weights)
        loss.backward()
        optimizer.step()
    torch.save({
        "projection": encoder.DimRedLayer.state_dict(),
        "head": head.state_dict(),
        "class_names": list(CLASS_NAMES),
        "trial_count": len(labels),
    }, OUTPUT)
    print(f"Дообучены проекция SingLEM и классификатор на {len(labels)} пробах.")
    print(f"Сохранено в {OUTPUT}")
    print("Независимая проверка ожидает новые пробы.")


if __name__ == "__main__":
    main()
