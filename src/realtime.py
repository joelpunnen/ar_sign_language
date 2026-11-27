"""Phase 4: Real-time AR-style ASL sign recognition on laptop webcam."""
from __future__ import annotations

import argparse
import csv
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch

from model import build_model
from preprocess import (
    IDX_LH,
    IDX_POSE,
    IDX_RH,
    N_LANDMARKS,
    SEQ_LEN,
    normalize_and_pad_sequence,
)


def extract_frame_landmarks(results) -> tuple[np.ndarray, bool, tuple[float, float] | None]:
    """Extract (75, 2) landmarks (NaN for missing), active-hand flag, and AR anchor."""
    pts = np.full((N_LANDMARKS, 2), np.nan, dtype=np.float32)

    if results.left_hand_landmarks:
        for i, lm in enumerate(results.left_hand_landmarks.landmark):
            pts[IDX_LH + i] = (lm.x, lm.y)
    if results.right_hand_landmarks:
        for i, lm in enumerate(results.right_hand_landmarks.landmark):
            pts[IDX_RH + i] = (lm.x, lm.y)
    if results.pose_landmarks:
        for i, lm in enumerate(results.pose_landmarks.landmark):
            pts[IDX_POSE + i] = (lm.x, lm.y)

    # Determine hip height (pose 23, 24); fallback to 0.75 if hips are out of frame
    hips_y = []
    for idx in (23, 24):
        y_val = pts[IDX_POSE + idx, 1]
        if not np.isnan(y_val):
            hips_y.append(float(y_val))
    hip_y = min(hips_y) if hips_y else 0.75

    # Active hand: at least one hand visible and raised above hip (smaller y = higher)
    hand_active = False
    for offset in (IDX_LH, IDX_RH):
        wrist_y = pts[offset, 1]
        if not np.isnan(wrist_y) and wrist_y < hip_y:
            hand_active = True
            break

    # AR anchor near head/shoulder (nose=0, shoulders=11,12) in unmirrored coords
    anchor = None
    nose = pts[IDX_POSE + 0]
    l_sh = pts[IDX_POSE + 11]
    r_sh = pts[IDX_POSE + 12]
    if not np.isnan(nose).any():
        anchor = (float(nose[0]), float(max(0.08, nose[1] - 0.14)))
    elif not np.isnan(l_sh).any() and not np.isnan(r_sh).any():
        anchor = (float((l_sh[0] + r_sh[0]) * 0.5), float(max(0.08, min(l_sh[1], r_sh[1]) - 0.18)))

    return pts, hand_active, anchor


def draw_rounded_box(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    alpha: float = 0.65,
    radius: int = 14,
) -> None:
    """Draw a semi-transparent rounded rectangle overlay."""
    x1, y1 = pt1
    x2, y2 = pt2
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1] - 1, x2), min(img.shape[0] - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return

    overlay = img.copy()
    r = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)
    cv2.rectangle(overlay, (x1 + r, y1), (x2 - r, y2), color, -1)
    cv2.rectangle(overlay, (x1, y1 + r), (x2, y2 - r), color, -1)
    cv2.circle(overlay, (x1 + r, y1 + r), r, color, -1)
    cv2.circle(overlay, (x2 - r, y1 + r), r, color, -1)
    cv2.circle(overlay, (x1 + r, y2 - r), r, color, -1)
    cv2.circle(overlay, (x2 - r, y2 - r), r, color, -1)
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, img)


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time AR ASL Sign Language Translator")
    parser.add_argument("--checkpoint", default="models/best_model.pt", help="Path to model checkpoint")
    parser.add_argument("--threshold", type=float, default=0.55, help="Confidence threshold")
    parser.add_argument("--smooth-window", type=int, default=3, help="Majority vote window size")
    parser.add_argument("--timeout", type=float, default=2.0, help="Max capture duration per sign (sec)")
    parser.add_argument("--min-frames", type=int, default=10, help="Minimum frames per sign segment")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    parser.add_argument("--tts", action="store_true", help="Enable optional pyttsx3 text-to-speech")
    parser.add_argument("--test-seconds", type=float, default=0.0, help="Auto-exit after N seconds (0=interactive)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    labels: list[str] = ckpt["labels"]
    model_name: str = ckpt.get("model_name", "SignGRU")
    input_dim: int = ckpt.get("input_dim", 150)

    model = build_model(model_name, input_dim=input_dim, num_classes=len(labels)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    # Warmup pass to avoid cold-start CUDA latency spike on the first sign
    with torch.no_grad():
        _ = model(torch.zeros((1, SEQ_LEN, input_dim), device=device))
    print(f"Loaded {model_name} from {args.checkpoint} on {device} ({len(labels)} classes)")

    tts_engine = None
    if args.tts:
        try:
            import pyttsx3
            tts_engine = pyttsx3.init()
        except ImportError:
            print("Warning: pyttsx3 not installed; running without TTS.")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.camera}.")

    latency_path = Path("results/latency.csv")
    latency_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not latency_path.exists()
    lat_file = open(latency_path, "a", newline="", encoding="utf-8")
    lat_writer = csv.writer(lat_file)
    if write_header:
        lat_writer.writerow(
            ["timestamp", "predicted_sign", "confidence", "accepted", "preprocess_ms", "inference_ms", "total_pred_ms", "fps"]
        )

    mp_holistic = mp.solutions.holistic
    mp_drawing = mp.solutions.drawing_utils

    rolling_buffer: deque[np.ndarray] = deque(maxlen=SEQ_LEN)
    capture_buffer: list[np.ndarray] = []
    pred_history: deque[str] = deque(maxlen=args.smooth_window)
    sentence: deque[str] = deque(maxlen=6)

    state = "IDLE"
    capture_start = 0.0
    drop_count = 0
    current_caption = ""
    current_conf = 0.0
    threshold = args.threshold
    fps = 0.0
    prev_time = time.perf_counter()
    app_start = time.time()

    with mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:
        while True:
            if args.test_seconds > 0 and (time.time() - app_start) >= args.test_seconds:
                break

            ok, frame = cap.read()
            if not ok:
                continue

            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            fps = 0.9 * fps + 0.1 * (1.0 / max(dt, 1e-6)) if fps > 0 else (1.0 / max(dt, 1e-6))

            # IMPORTANT: Do NOT mirror before MediaPipe
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = holistic.process(rgb)

            pts, hand_active, anchor = extract_frame_landmarks(results)
            rolling_buffer.append(pts)

            # Segmentation state machine
            run_inference = False
            seg_frames: np.ndarray | None = None

            if state == "IDLE":
                if hand_active:
                    state = "CAPTURING"
                    capture_buffer = [pts]
                    capture_start = time.time()
                    drop_count = 0
            elif state == "CAPTURING":
                capture_buffer.append(pts)
                if not hand_active:
                    drop_count += 1
                else:
                    drop_count = 0

                timed_out = (time.time() - capture_start) >= args.timeout
                dropped = drop_count >= 5
                max_len = len(capture_buffer) >= 64

                if (dropped or timed_out or max_len) and len(capture_buffer) >= args.min_frames:
                    seg_frames = np.stack(capture_buffer, axis=0)
                    run_inference = True
                    state = "IDLE"
                    capture_buffer = []
                    drop_count = 0
                elif dropped and len(capture_buffer) < args.min_frames:
                    state = "IDLE"
                    capture_buffer = []
                    drop_count = 0

            if run_inference and seg_frames is not None:
                t_pre0 = time.perf_counter()
                seq = normalize_and_pad_sequence(seg_frames)
                xb = torch.from_numpy(seq).unsqueeze(0).to(device)
                t_pre1 = time.perf_counter()

                with torch.no_grad():
                    logits = model(xb)
                    probs = torch.softmax(logits, dim=-1)[0]
                    conf, pred_idx = torch.max(probs, dim=0)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_inf1 = time.perf_counter()

                pre_ms = (t_pre1 - t_pre0) * 1000.0
                inf_ms = (t_inf1 - t_pre1) * 1000.0
                tot_ms = pre_ms + inf_ms

                pred_label = labels[int(pred_idx.item())]
                conf_val = float(conf.item())
                accepted = conf_val >= threshold

                lat_writer.writerow([
                    f"{time.time():.3f}",
                    pred_label,
                    f"{conf_val:.4f}",
                    int(accepted),
                    f"{pre_ms:.3f}",
                    f"{inf_ms:.3f}",
                    f"{tot_ms:.3f}",
                    f"{fps:.1f}",
                ])
                lat_file.flush()

                if accepted:
                    pred_history.append(pred_label)
                    smoothed = Counter(pred_history).most_common(1)[0][0]
                    current_caption = smoothed
                    current_conf = conf_val
                    if not sentence or sentence[-1] != smoothed:
                        sentence.append(smoothed)
                        if tts_engine is not None:
                            tts_engine.say(smoothed)
                            tts_engine.runAndWait()

            # Draw landmarks on unmirrored frame, then mirror ONLY the display image
            annotated = frame.copy()
            if results.left_hand_landmarks:
                mp_drawing.draw_landmarks(annotated, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            if results.right_hand_landmarks:
                mp_drawing.draw_landmarks(annotated, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

            display = cv2.flip(annotated, 1)
            h, w = display.shape[:2]

            # AR-style caption box anchored near signer's head/shoulder
            if current_caption:
                ax_norm = (1.0 - anchor[0]) if anchor else 0.5
                ay_norm = anchor[1] if anchor else 0.18
                cx = int(np.clip(ax_norm * w, 120, w - 120))
                cy = int(np.clip(ay_norm * h, 50, h - 100))

                text = f"{current_caption.upper()}  ({current_conf:.0%})"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
                bx1, by1 = cx - tw // 2 - 18, cy - th - 14
                bx2, by2 = cx + tw // 2 + 18, cy + 14
                draw_rounded_box(display, (bx1, by1), (bx2, by2), (30, 30, 30), alpha=0.72)
                cv2.putText(display, text, (bx1 + 18, by2 - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 160), 2)

            # Top-left HUD
            hud_color = (0, 200, 255) if state == "CAPTURING" else (200, 200, 200)
            draw_rounded_box(display, (12, 12), (320, 82), (20, 20, 20), alpha=0.65, radius=10)
            cv2.putText(display, f"FPS: {fps:.1f} | State: {state}", (24, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, hud_color, 2)
            cv2.putText(display, f"Thresh: {threshold:.2f} (+/-) | q: quit", (24, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

            # Bottom sentence bar
            if sentence:
                sent_text = "Sentence: " + " ".join(sentence)
                draw_rounded_box(display, (12, h - 56), (w - 12, h - 12), (20, 20, 20), alpha=0.7, radius=10)
                cv2.putText(display, sent_text, (24, h - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow("AR Sign Language Translator", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c"):
                sentence.clear()
                current_caption = ""
            elif key in (ord("+"), ord("=")):
                threshold = min(0.95, threshold + 0.05)
            elif key == ord("-"):
                threshold = max(0.10, threshold - 0.05)

    cap.release()
    cv2.destroyAllWindows()
    lat_file.close()
    print(f"Exited cleanly. Latency log saved to {latency_path}")


if __name__ == "__main__":
    main()
