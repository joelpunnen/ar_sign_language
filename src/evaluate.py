"""Phase 3: Evaluate trained models, plot confusion matrices, and compare them."""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, top_k_accuracy_score

from model import build_model


@torch.no_grad()
def predict_probs(model: torch.nn.Module, X: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    probs_list = []
    batch_size = 128
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i : i + batch_size]).to(device)
        logits = model(xb)
        probs_list.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(probs_list, axis=0)


@torch.no_grad()
def measure_latency_ms(
    model: torch.nn.Module, input_shape: tuple[int, int, int], device: torch.device, runs: int = 300
) -> float:
    model_d = model.to(device).eval()
    sample = torch.randn(input_shape, device=device)
    for _ in range(30):
        _ = model_d(sample)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model_d(sample)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms / runs


def plot_confusion_matrix(cm: np.ndarray, labels: list[str], title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            if val > 0:
                ax.text(
                    j, i, str(val),
                    ha="center", va="center",
                    color="white" if val > thresh else "black",
                    fontsize=7,
                )

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def top_confused_pairs(cm: np.ndarray, labels: list[str], top_k: int = 3) -> list[dict]:
    """Return the top_k most confused undirected sign pairs (sum of i->j and j->i)."""
    pairs = []
    n = len(labels)
    for i in range(n):
        for j in range(i + 1, n):
            total_err = int(cm[i, j] + cm[j, i])
            if total_err > 0:
                pairs.append(
                    {
                        "pair": f"{labels[i]} <-> {labels[j]}",
                        "total_errors": total_err,
                        f"{labels[i]}_as_{labels[j]}": int(cm[i, j]),
                        f"{labels[j]}_as_{labels[i]}": int(cm[j, i]),
                    }
                )
    pairs.sort(key=lambda d: d["total_errors"], reverse=True)
    return pairs[:top_k]


def main() -> None:
    proc_dir = Path("data/processed")
    res_dir = Path("results")
    res_dir.mkdir(parents=True, exist_ok=True)

    X = np.load(proc_dir / "X.npy").astype(np.float32)
    y = np.load(proc_dir / "y.npy")
    participants = np.load(proc_dir / "participants.npy")
    with open(proc_dir / "labels.json") as f:
        labels = json.load(f)
    with open(res_dir / "split.json") as f:
        split = json.load(f)

    val_mask = np.isin(participants, split["val"])
    test_mask = np.isin(participants, split["test"])
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    candidates = [
        ("gru", "SignGRU", Path("models/best_model.pt")),
        ("cnn", "SignCNN1D", Path("models/best_cnn_model.pt")),
    ]

    comparison_rows = []
    confused_summary = {}

    for key, name, ckpt_path in candidates:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model = build_model(name, input_dim=X.shape[2], num_classes=len(labels)).to(device)
        model.load_state_dict(ckpt["model_state_dict"])

        val_probs = predict_probs(model, X_val, device)
        test_probs = predict_probs(model, X_test, device)
        test_preds = test_probs.argmax(axis=1)

        val_acc = float((val_probs.argmax(axis=1) == y_val).mean())
        test_top1 = float((test_preds == y_test).mean())
        test_top3 = float(top_k_accuracy_score(y_test, test_probs, k=3))

        n_params = sum(p.numel() for p in model.parameters())
        cpu_ms = measure_latency_ms(model, (1, X.shape[1], X.shape[2]), torch.device("cpu"))
        gpu_ms = (
            measure_latency_ms(model, (1, X.shape[1], X.shape[2]), torch.device("cuda"))
            if torch.cuda.is_available()
            else None
        )

        # Classification report
        report_dict = classification_report(
            y_test, test_preds, target_names=labels, output_dict=True, zero_division=0
        )
        pd.DataFrame(report_dict).T.round(4).to_csv(res_dir / f"{key}_classification_report.csv")

        # Confusion matrix
        cm = confusion_matrix(y_test, test_preds)
        plot_confusion_matrix(
            cm,
            labels,
            f"{name} Test Confusion Matrix (Top-1: {test_top1:.2%})",
            res_dir / f"{key}_confusion_matrix.png",
        )

        confused_summary[name] = top_confused_pairs(cm, labels, top_k=3)

        comparison_rows.append(
            {
                "Model": name,
                "Params": n_params,
                "Val Top-1": round(val_acc, 4),
                "Test Top-1": round(test_top1, 4),
                "Test Top-3": round(test_top3, 4),
                "Macro F1": round(report_dict["macro avg"]["f1-score"], 4),
                "CPU ms/sample": round(cpu_ms, 3),
                "CUDA ms/sample": round(gpu_ms, 3) if gpu_ms is not None else "N/A",
            }
        )

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(res_dir / "model_comparison.csv", index=False)

    md_lines = [
        "| " + " | ".join(comp_df.columns) + " |",
        "| " + " | ".join(["---"] * len(comp_df.columns)) + " |",
    ]
    for _, row in comp_df.iterrows():
        md_lines.append("| " + " | ".join(str(v) for v in row.values) + " |")
    md_table = "\n".join(md_lines)
    (res_dir / "model_comparison.md").write_text(md_table + "\n", encoding="utf-8")

    with open(res_dir / "confused_pairs.json", "w") as f:
        json.dump(confused_summary, f, indent=2)

    print("=== Model Comparison (Unseen Signers Test Set) ===")
    print(md_table)
    print("\n=== Top 3 Confused Pairs ===")
    print(json.dumps(confused_summary, indent=2))


if __name__ == "__main__":
    main()
