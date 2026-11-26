"""Phase 2: Train the baseline SignGRU model with participant-level splitting."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from model import build_model


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_participant_split(
    participants: np.ndarray,
    seed: int = 42,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> dict[str, list[int]]:
    """Split unique participant IDs into disjoint train/val/test sets."""
    unique_p = np.sort(np.unique(participants))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(unique_p)

    n = len(perm)
    n_train = round(n * train_frac)
    n_val = max(1, round(n * val_frac))
    # Ensure at least 1 test participant
    if n_train + n_val >= n:
        n_train = n - 2
        n_val = 1

    split = {
        "train": [int(x) for x in sorted(perm[:n_train])],
        "val": [int(x) for x in sorted(perm[n_train : n_train + n_val])],
        "test": [int(x) for x in sorted(perm[n_train + n_val :])],
    }
    assert set(split["train"]).isdisjoint(split["val"])
    assert set(split["train"]).isdisjoint(split["test"])
    assert set(split["val"]).isdisjoint(split["test"])
    return split


class SignDataset(Dataset):
    """Dataset with optional geometric & temporal augmentations (train only)."""

    def __init__(self, X: np.ndarray, y: np.ndarray, augment: bool = False) -> None:
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.X)

    def _augment_seq(self, seq: np.ndarray) -> np.ndarray:
        # seq: (32, 150) -> (32, 75, 2)
        pts = seq.reshape(seq.shape[0], -1, 2).copy()
        valid = np.any(pts != 0.0, axis=-1, keepdims=True)

        # Small rotation around mid-shoulder origin (0, 0)
        angle = np.random.uniform(-12.0, 12.0) * (np.pi / 180.0)
        c, s = np.cos(angle), np.sin(angle)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        pts = pts @ rot.T

        # Small scaling and shift
        scale = np.random.uniform(0.9, 1.1)
        shift = np.random.uniform(-0.08, 0.08, size=(1, 1, 2)).astype(np.float32)
        pts = pts * scale + shift

        # Keep missing/padded landmarks strictly at 0
        pts = np.where(valid, pts, 0.0)

        # Random frame dropout (drop up to ~10% of frames)
        if np.random.rand() < 0.5:
            n_drop = np.random.randint(1, 4)
            drop_idx = np.random.choice(pts.shape[0], size=n_drop, replace=False)
            pts[drop_idx] = 0.0

        return pts.reshape(seq.shape[0], -1)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.X[idx]
        if self.augment:
            x = self._augment_seq(x)
        return torch.from_numpy(x), torch.tensor(self.y[idx], dtype=torch.long)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        total_loss += loss.item() * len(yb)
        correct += (logits.argmax(dim=1) == yb).sum().item()
        total += len(yb)
    return total_loss / total, correct / total


def save_training_curves(history: dict, out_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(epochs, history["train_loss"], label="Train")
    ax1.plot(epochs, history["val_loss"], label="Val")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["train_acc"], label="Train")
    ax2.plot(epochs, history["val_acc"], label="Val")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ASL sign classifier.")
    parser.add_argument("--model", choices=["gru", "cnn"], default="gru")
    args = parser.parse_args()

    model_key = args.model
    canonical_name = "SignGRU" if model_key == "gru" else "SignCNN1D"
    ckpt_path = Path("models") / ("best_model.pt" if model_key == "gru" else "best_cnn_model.pt")
    curves_path = Path("results") / f"{model_key}_training_curves.png"
    metrics_path = Path("results") / f"{model_key}_metrics.json"

    set_seed(42)
    t0 = time.time()

    proc_dir = Path("data/processed")
    models_dir = Path("models")
    res_dir = Path("results")
    models_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    X = np.load(proc_dir / "X.npy")
    y = np.load(proc_dir / "y.npy")
    participants = np.load(proc_dir / "participants.npy")
    with open(proc_dir / "labels.json") as f:
        labels = json.load(f)

    split_file = res_dir / "split.json"
    if split_file.exists():
        with open(split_file) as f:
            split = json.load(f)
    else:
        split = make_participant_split(participants, seed=42)
        with open(split_file, "w") as f:
            json.dump(split, f, indent=2)

    train_mask = np.isin(participants, split["train"])
    val_mask = np.isin(participants, split["val"])
    test_mask = np.isin(participants, split["test"])

    print(f"Train participants ({len(split['train'])}): {split['train']} -> {train_mask.sum()} clips")
    print(f"Val   participants ({len(split['val'])}):   {split['val']} -> {val_mask.sum()} clips")
    print(f"Test  participants ({len(split['test'])}):  {split['test']} -> {test_mask.sum()} clips")

    train_ds = SignDataset(X[train_mask], y[train_mask], augment=True)
    val_ds = SignDataset(X[val_mask], y[val_mask], augment=False)
    test_ds = SignDataset(X[test_mask], y[test_mask], augment=False)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {canonical_name} on device: {device}")

    model = build_model(canonical_name, input_dim=X.shape[2], num_classes=len(labels)).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    max_epochs = 80
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    patience = 15

    best_val_acc = -1.0
    best_epoch = 0
    no_improve = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_correct = 0
        tr_total = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tr_loss += loss.item() * len(yb)
            tr_correct += (logits.argmax(dim=1) == yb).sum().item()
            tr_total += len(yb)

        scheduler.step()

        train_loss = tr_loss / tr_total
        train_acc = tr_correct / tr_total
        val_loss, val_acc = evaluate_loader(model, val_loader, criterion, device)

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_acc"].append(round(val_acc, 4))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            no_improve = 0
            torch.save(
                {
                    "model_name": canonical_name,
                    "model_state_dict": model.state_dict(),
                    "labels": labels,
                    "input_dim": int(X.shape[2]),
                    "best_epoch": best_epoch,
                    "val_acc": float(best_val_acc),
                },
                ckpt_path,
            )
        else:
            no_improve += 1

        if epoch == 1 or epoch % 5 == 0 or no_improve == 0:
            print(
                f"Epoch {epoch:02d}/{max_epochs} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
            )

        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch} (best epoch: {best_epoch}).")
            break

    # Load best model for final evaluation
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    eval_train_loader = DataLoader(
        SignDataset(X[train_mask], y[train_mask], augment=False),
        batch_size=64,
        shuffle=False,
    )
    final_train_loss, final_train_acc = evaluate_loader(model, eval_train_loader, criterion, device)
    final_val_loss, final_val_acc = evaluate_loader(model, val_loader, criterion, device)
    final_test_loss, final_test_acc = evaluate_loader(model, test_loader, criterion, device)

    save_training_curves(history, curves_path)

    metrics = {
        "model": canonical_name,
        "best_epoch": best_epoch,
        "epochs_run": len(history["train_loss"]),
        "train_acc": round(final_train_acc, 4),
        "val_acc": round(final_val_acc, 4),
        "test_acc": round(final_test_acc, 4),
        "train_loss": round(final_train_loss, 4),
        "val_loss": round(final_val_loss, 4),
        "test_loss": round(final_test_loss, 4),
        "train_clips": int(train_mask.sum()),
        "val_clips": int(val_mask.sum()),
        "test_clips": int(test_mask.sum()),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"\nBest {canonical_name} (epoch {best_epoch}) -> "
        f"Train Acc: {final_train_acc:.4f} | "
        f"Val Acc: {final_val_acc:.4f} | "
        f"Test Acc (unseen signers): {final_test_acc:.4f}"
    )
    print(f"Done in {metrics['elapsed_sec']}s.")


if __name__ == "__main__":
    main()
