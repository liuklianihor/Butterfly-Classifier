import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score

from dataset import get_loaders
from model import build_model, freeze_backbone


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    labels, preds = [], []
    for x, y in loader:
        preds += model(x.to(device)).argmax(1).cpu().tolist()
        labels += y.tolist()
    return labels, preds


def train_phase(model, train_dl, val_dl, device, epochs, lr, state, save_path, classes):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    for _ in range(epochs):
        model.train()
        total, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            n += len(y)
        val_acc = accuracy_score(*evaluate(model, val_dl, device))
        state["history"].append({"train_loss": total / n, "val_acc": val_acc})
        print(f"epoch {len(state['history']):02d} | loss {total / n:.4f} | val_acc {val_acc:.4f}")
        if val_acc > state["best"]:
            state["best"] = val_acc
            torch.save({"state_dict": model.state_dict(), "classes": classes}, save_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--epochs_head", type=int, default=3)
    ap.add_argument("--epochs_ft", type=int, default=7)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--out_dir", default="models")
    a = ap.parse_args()

    device = get_device()
    train_dl, val_dl, test_dl, classes = get_loaders(a.data_dir, a.batch_size)
    print(f"device={device}, classes: {len(classes)}")
    model = build_model(len(classes)).to(device)
    out = Path(a.out_dir)
    out.mkdir(exist_ok=True)
    ckpt = out / "resnet18.pt"
    state = {"best": 0.0, "history": []}

    freeze_backbone(model, True)
    train_phase(model, train_dl, val_dl, device, a.epochs_head, 1e-3, state, ckpt, classes)
    freeze_backbone(model, False)
    train_phase(model, train_dl, val_dl, device, a.epochs_ft, 1e-4, state, ckpt, classes)

    # Final evaluation on the test set, once, using the best weights
    model.load_state_dict(torch.load(ckpt, map_location=device)["state_dict"])
    test_acc = accuracy_score(*evaluate(model, test_dl, device))
    print(f"TEST accuracy: {test_acc:.4f}")
    (out / "metrics.json").write_text(json.dumps(
        {"best_val_acc": state["best"], "test_acc": test_acc, "history": state["history"]}, indent=2))


if __name__ == "__main__":
    main()
