"""Phase 5: Live test protocol, latency summary, and threshold tuning."""
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch

from model import build_model
from preprocess import normalize_and_pad_sequence
from realtime import extract_frame_landmarks


def compute_latency_summary(latency_csv: Path, out_dir: Path) -> dict:
    """Compute mean and p95 latency and FPS from results/latency.csv."""
    rows = []
    with open(latency_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "conf": float(r["confidence"]),
                    "accepted": int(r["accepted"]),
                    "pre_ms": float(r["preprocess_ms"]),
                    "inf_ms": float(r["inference_ms"]),
                    "tot_ms": float(r["total_pred_ms"]),
                    "fps": float(r["fps"]),
                }
            )

    if not rows:
        raise RuntimeError(f"No rows found in {latency_csv}")

    pre = np.array([r["pre_ms"] for r in rows])
    inf = np.array([r["inf_ms"] for r in rows])
    tot = np.array([r["tot_ms"] for r in rows])
    fps = np.array([r["fps"] for r in rows])
    acc_rate = float(np.mean([r["accepted"] for r in rows]))

    summary = {
        "num_predictions": len(rows),
        "accepted_rate": round(acc_rate, 4),
        "preprocess_ms_mean": round(float(pre.mean()), 3),
        "preprocess_ms_p95": round(float(np.percentile(pre, 95)), 3),
        "inference_ms_mean": round(float(inf.mean()), 3),
        "inference_ms_p95": round(float(np.percentile(inf, 95)), 3),
        "total_pred_ms_mean": round(float(tot.mean()), 3),
        "total_pred_ms_p95": round(float(np.percentile(tot, 95)), 3),
        "fps_mean": round(float(fps.mean()), 2),
        "fps_p95": round(float(np.percentile(fps, 95)), 2),
    }

    with open(out_dir / "latency_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    md = (
        "# Latency & FPS Summary\n\n"
        f"- **Predictions logged**: {summary['num_predictions']}\n"
        f"- **Accepted rate (at logged threshold)**: {summary['accepted_rate']:.1%}\n"
        f"- **Preprocess latency**: mean `{summary['preprocess_ms_mean']} ms`, p95 `{summary['preprocess_ms_p95']} ms`\n"
        f"- **Inference latency**: mean `{summary['inference_ms_mean']} ms`, p95 `{summary['inference_ms_p95']} ms`\n"
        f"- **Total prediction latency**: mean `{summary['total_pred_ms_mean']} ms`, p95 `{summary['total_pred_ms_p95']} ms`\n"
        f"- **Webcam + MediaPipe FPS**: mean `{summary['fps_mean']}`, p95 `{summary['fps_p95']}`\n"
    )
    (out_dir / "latency_summary.md").write_text(md, encoding="utf-8")
    return summary


@torch.no_grad()
def threshold_sweep(checkpoint: Path, out_dir: Path) -> list[dict]:
    """Sweep confidence thresholds on the validation set to tune acceptance."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
    labels = ckpt["labels"]
    model = build_model(ckpt.get("model_name", "SignGRU"), ckpt.get("input_dim", 150), len(labels)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    X = np.load("data/processed/X.npy").astype(np.float32)
    y = np.load("data/processed/y.npy")
    participants = np.load("data/processed/participants.npy")
    with open("results/split.json") as f:
        split = json.load(f)

    val_mask = np.isin(participants, split["val"])
    Xv, yv = X[val_mask], y[val_mask]
    probs = torch.softmax(model(torch.from_numpy(Xv).to(device)), dim=-1).cpu().numpy()
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)

    sweep = []
    for th in [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        kept = confs >= th
        cov = float(kept.mean())
        acc_kept = float((preds[kept] == yv[kept]).mean()) if kept.any() else 0.0
        sweep.append(
            {
                "threshold": th,
                "coverage": round(cov, 4),
                "accuracy_on_accepted": round(acc_kept, 4),
            }
        )

    with open(out_dir / "threshold_sweep.json", "w", encoding="utf-8") as f:
        json.dump(sweep, f, indent=2)
    return sweep


def run_live_protocol(
    checkpoint: Path,
    signs: list[str],
    attempts: int,
    condition: str,
    threshold: float,
    timeout: float,
    min_frames: int,
    camera: int,
) -> None:
    """Interactive live-testing protocol that prompts signs and logs results/live_test.csv."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
    labels: list[str] = ckpt["labels"]
    model = build_model(ckpt.get("model_name", "SignGRU"), ckpt.get("input_dim", 150), len(labels)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Warmup
    with torch.no_grad():
        _ = model(torch.zeros((1, 32, 150), device=device))

    out_csv = Path("results/live_test.csv")
    write_header = not out_csv.exists()
    f_csv = open(out_csv, "a", newline="", encoding="utf-8")
    writer = csv.writer(f_csv)
    if write_header:
        writer.writerow(["timestamp", "condition", "target_sign", "attempt", "predicted_sign", "confidence", "accepted", "correct"])

    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam {camera}")

    mp_holistic = mp.solutions.holistic
    correct_total = 0
    trials_total = 0

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        for sign in signs:
            for attempt in range(1, attempts + 1):
                state = "WAIT_START"
                buf = []
                drop_count = 0
                t_start = 0.0
                pred_label = "NONE"
                conf_val = 0.0

                while True:
                    ok, frame = cap.read()
                    if not ok:
                        continue
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    rgb.flags.writeable = False
                    res = holistic.process(rgb)
                    pts, hand_active, _ = extract_frame_landmarks(res)

                    if state == "WAIT_START" and hand_active:
                        state = "CAPTURING"
                        buf = [pts]
                        t_start = time.time()
                        drop_count = 0
                    elif state == "CAPTURING":
                        buf.append(pts)
                        drop_count = 0 if hand_active else drop_count + 1
                        done_seg = drop_count >= 5 or (time.time() - t_start) >= timeout or len(buf) >= 64
                        if done_seg and len(buf) >= min_frames:
                            seq = normalize_and_pad_sequence(np.stack(buf, axis=0))
                            xb = torch.from_numpy(seq).unsqueeze(0).to(device)
                            with torch.no_grad():
                                probs = torch.softmax(model(xb), dim=-1)[0]
                                conf, pidx = torch.max(probs, dim=0)
                            pred_label = labels[int(pidx.item())]
                            conf_val = float(conf.item())
                            break
                        elif done_seg:
                            state = "WAIT_START"
                            buf = []

                    disp = cv2.flip(frame, 1)
                    cv2.putText(disp, f"[{condition}] Sign: {sign.upper()} ({attempt}/{attempts}) | {state}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 180), 2)
                    cv2.putText(disp, "Raise hand to sign | s: skip | q: quit", (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
                    cv2.imshow("Phase 5 Live Test", disp)
                    k = cv2.waitKey(1) & 0xFF
                    if k == ord("q"):
                        cap.release()
                        cv2.destroyAllWindows()
                        f_csv.close()
                        print(f"Stopped early. Live accuracy so far: {correct_total}/{trials_total}")
                        return
                    elif k == ord("s"):
                        pred_label = "SKIPPED"
                        break

                if pred_label != "SKIPPED":
                    accepted = int(conf_val >= threshold)
                    correct = int(pred_label == sign)
                    trials_total += 1
                    correct_total += correct
                    writer.writerow([datetime.now().isoformat(timespec="seconds"), condition, sign, attempt, pred_label, f"{conf_val:.4f}", accepted, correct])
                    f_csv.flush()
                    print(f"[{condition}] {sign} #{attempt}: pred={pred_label} ({conf_val:.2%}) -> {'OK' if correct else 'MISS'}")

    cap.release()
    cv2.destroyAllWindows()
    f_csv.close()
    if trials_total > 0:
        print(f"Protocol complete: {correct_total}/{trials_total} ({correct_total / trials_total:.1%})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 live test & latency analyzer")
    parser.add_argument("--analyze-only", action="store_true", help="Compute latency summary and threshold sweep only")
    parser.add_argument("--checkpoint", default="models/best_model.pt")
    parser.add_argument("--signs", nargs="+", default=["hello", "yes", "no", "water", "thankyou", "dad", "mom", "thirsty", "finish", "bye"])
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument("--condition", default="indoor_normal")
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--timeout", type=float, default=2.0)
    parser.add_argument("--min-frames", type=int, default=10)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    res_dir = Path("results")
    res_dir.mkdir(parents=True, exist_ok=True)

    if args.analyze_only:
        summary = compute_latency_summary(res_dir / "latency.csv", res_dir)
        sweep = threshold_sweep(Path(args.checkpoint), res_dir)
        print("=== Latency Summary ===")
        print(json.dumps(summary, indent=2))
        print("\n=== Validation Threshold Sweep ===")
        for row in sweep:
            print(row)
        return

    run_live_protocol(
        Path(args.checkpoint),
        args.signs,
        args.attempts,
        args.condition,
        args.threshold,
        args.timeout,
        args.min_frames,
        args.camera,
    )


if __name__ == "__main__":
    main()
