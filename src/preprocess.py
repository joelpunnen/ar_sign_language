"""Phase 1: Preprocess the 20-sign ASL subset into (N, 32, 150) arrays.

Implements the Global feature spec from SPEC.md:
- Landmarks: left_hand (21), right_hand (21), pose (33) -> 75 landmarks.
- Features per frame: (x, y) only -> 150 values.
- Normalization per frame: subtract mid-shoulder (pose 11 & 12), divide by
  shoulder width. Missing landmarks (NaN) become 0.
- Sequence length: resample (>32 frames) or zero-pad (<32 frames) to 32 frames.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

TARGET_SIGNS = [
    "hello", "bye", "thankyou", "please", "yes",
    "no", "mom", "dad", "water", "drink",
    "hungry", "thirsty", "happy", "bad", "go",
    "home", "wait", "finish", "sleep", "like",
]

SEQ_LEN = 32
N_LEFT_HAND = 21
N_RIGHT_HAND = 21
N_POSE = 33
N_LANDMARKS = N_LEFT_HAND + N_RIGHT_HAND + N_POSE  # 75
N_FEATURES = N_LANDMARKS * 2  # 150

# Offsets in the 75-landmark array
IDX_LH = 0
IDX_RH = N_LEFT_HAND
IDX_POSE = N_LEFT_HAND + N_RIGHT_HAND

# MediaPipe Pose connections (subset for clear skeleton visualization)
POSE_EDGES = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
]
HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def normalize_frame(landmarks_xy: np.ndarray) -> np.ndarray:
    """Normalize a single frame of shape (75, 2) with NaNs for missing points.

    Subtracts mid-shoulder (pose 11 and 12) and divides by shoulder width.
    Missing landmarks (NaN) become 0.0.
    """
    out = landmarks_xy.copy().astype(np.float32)
    l_sh = out[IDX_POSE + 11]
    r_sh = out[IDX_POSE + 12]
    l_ok = not np.isnan(l_sh).any()
    r_ok = not np.isnan(r_sh).any()

    if l_ok and r_ok:
        center = (l_sh + r_sh) * 0.5
        scale = float(np.linalg.norm(l_sh - r_sh))
        if scale < 1e-4:
            scale = 0.25
    elif l_ok:
        center = l_sh.copy()
        scale = 0.25
    elif r_ok:
        center = r_sh.copy()
        scale = 0.25
    else:
        center = np.array([0.5, 0.5], dtype=np.float32)
        scale = 0.25

    valid = ~np.isnan(out)
    out = (out - center) / scale
    out[~valid] = 0.0
    return out.reshape(-1)


def normalize_and_pad_sequence(frames_xy: np.ndarray) -> np.ndarray:
    """Convert raw sequence (T, 75, 2) to fixed (32, 150) float32 array."""
    t = frames_xy.shape[0]
    if t == 0:
        return np.zeros((SEQ_LEN, N_FEATURES), dtype=np.float32)

    if t > SEQ_LEN:
        idx = np.linspace(0, t - 1, SEQ_LEN).round().astype(int)
        frames_xy = frames_xy[idx]

    seq = np.zeros((SEQ_LEN, N_FEATURES), dtype=np.float32)
    for i in range(frames_xy.shape[0]):
        seq[i] = normalize_frame(frames_xy[i])
    return seq


def load_parquet_sequence(parquet_path: Path) -> tuple[np.ndarray, int, int, int, int]:
    """Load one Kaggle parquet file into (T, 75, 2) + missing-hand stats."""
    table = pq.read_table(
        parquet_path,
        columns=["frame", "type", "landmark_index", "x", "y"],
    )
    frame_arr = table["frame"].to_numpy(zero_copy_only=False)
    type_arr = table["type"].to_numpy(zero_copy_only=False)
    idx_arr = table["landmark_index"].to_numpy(zero_copy_only=False)
    x_arr = table["x"].to_numpy(zero_copy_only=False)
    y_arr = table["y"].to_numpy(zero_copy_only=False)

    unique_frames, frame_inv = np.unique(frame_arr, return_inverse=True)
    n_frames = len(unique_frames)
    frames_xy = np.full((n_frames, N_LANDMARKS, 2), np.nan, dtype=np.float32)

    # Map each landmark type to its offset in the 75-landmark array
    for ltype, offset in (("left_hand", IDX_LH), ("right_hand", IDX_RH), ("pose", IDX_POSE)):
        mask = type_arr == ltype
        if np.any(mask):
            f_idx = frame_inv[mask]
            l_idx = idx_arr[mask].astype(int) + offset
            frames_xy[f_idx, l_idx, 0] = x_arr[mask]
            frames_xy[f_idx, l_idx, 1] = y_arr[mask]

    # Missing hand stats on raw frames
    lh_missing = int(np.isnan(frames_xy[:, IDX_LH:IDX_RH, 0]).all(axis=1).sum())
    rh_missing = int(np.isnan(frames_xy[:, IDX_RH:IDX_POSE, 0]).all(axis=1).sum())
    both_missing = int(
        (
            np.isnan(frames_xy[:, IDX_LH:IDX_RH, 0]).all(axis=1)
            & np.isnan(frames_xy[:, IDX_RH:IDX_POSE, 0]).all(axis=1)
        ).sum()
    )

    seq = normalize_and_pad_sequence(frames_xy)
    return seq, n_frames, lh_missing, rh_missing, both_missing


def plot_sample_grid(seq: np.ndarray, sign_name: str, participant_id: int, out_path: Path) -> None:
    """Plot 8 evenly spaced frames of a (32, 150) sequence as a 2x4 skeleton grid."""
    frame_indices = np.linspace(0, SEQ_LEN - 1, 8).round().astype(int)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    fig.suptitle(f"Sign: '{sign_name}' | Participant: {participant_id}", fontsize=13)

    for ax, fi in zip(axes.flat, frame_indices):
        pts = seq[fi].reshape(N_LANDMARKS, 2)
        pose = pts[IDX_POSE:]
        lh = pts[IDX_LH:IDX_RH]
        rh = pts[IDX_RH:IDX_POSE]

        # Plot pose edges
        for a, b in POSE_EDGES:
            if np.any(pose[a] != 0) and np.any(pose[b] != 0):
                ax.plot([pose[a, 0], pose[b, 0]], [pose[a, 1], pose[b, 1]], "b-", lw=1.5)
        # Plot left hand (green) and right hand (red)
        for hand, color in ((lh, "g"), (rh, "r")):
            nz = np.any(hand != 0, axis=1)
            if np.any(nz):
                ax.scatter(hand[nz, 0], hand[nz, 1], c=color, s=8)
                for a, b in HAND_EDGES:
                    if nz[a] and nz[b]:
                        ax.plot([hand[a, 0], hand[b, 0]], [hand[a, 1], hand[b, 1]], color=color, lw=1.0)

        ax.set_title(f"Frame {fi}", fontsize=9)
        ax.set_xlim(-2.0, 2.0)
        ax.set_ylim(2.0, -2.0)  # Invert y-axis so top of image is up
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    raw_dir = Path("data/raw")
    proc_dir = Path("data/processed")
    res_dir = Path("results")
    proc_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_dir / "train.csv")
    sub = df[df["sign"].isin(TARGET_SIGNS)].reset_index(drop=True)

    labels = sorted(TARGET_SIGNS)
    label_to_idx = {s: i for i, s in enumerate(labels)}

    paths = [raw_dir / p for p in sub["path"].tolist()]
    y = np.array([label_to_idx[s] for s in sub["sign"]], dtype=np.int64)
    participants = sub["participant_id"].to_numpy(dtype=np.int64)

    print(f"Processing {len(paths)} clips across {len(labels)} signs and {len(np.unique(participants))} participants...")

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(load_parquet_sequence, paths))

    X = np.stack([r[0] for r in results], axis=0).astype(np.float32)
    total_frames = sum(r[1] for r in results)
    lh_missing = sum(r[2] for r in results)
    rh_missing = sum(r[3] for r in results)
    both_missing = sum(r[4] for r in results)

    np.save(proc_dir / "X.npy", X)
    np.save(proc_dir / "y.npy", y)
    np.save(proc_dir / "participants.npy", participants)
    with open(proc_dir / "labels.json", "w") as f:
        json.dump(labels, f, indent=2)

    class_counts = {labels[i]: int((y == i).sum()) for i in range(len(labels))}
    stats = {
        "num_samples": int(len(X)),
        "sequence_length": SEQ_LEN,
        "num_features": N_FEATURES,
        "num_classes": len(labels),
        "num_participants": int(len(np.unique(participants))),
        "total_raw_frames": int(total_frames),
        "missing_left_hand_frame_frac": round(lh_missing / total_frames, 4),
        "missing_right_hand_frame_frac": round(rh_missing / total_frames, 4),
        "missing_both_hands_frame_frac": round(both_missing / total_frames, 4),
        "class_counts": class_counts,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(res_dir / "preprocess_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"Saved X.npy {X.shape}, y.npy {y.shape}, participants.npy {participants.shape}")
    print(f"Participants: {stats['num_participants']} | Total raw frames: {total_frames}")
    print(
        f"Missing hand frames -> left: {stats['missing_left_hand_frame_frac']:.2%}, "
        f"right: {stats['missing_right_hand_frame_frac']:.2%}, "
        f"both: {stats['missing_both_hands_frame_frac']:.2%}"
    )
    print("Class counts:", class_counts)

    # Sanity check: plot 3 random samples
    rng = np.random.default_rng(42)
    sample_idxs = rng.choice(len(X), size=3, replace=False)
    for k, idx in enumerate(sample_idxs, start=1):
        out_png = res_dir / f"sanity_sample_{k}.png"
        plot_sample_grid(X[idx], labels[y[idx]], int(participants[idx]), out_png)
        print(f"Saved sanity plot: {out_png}")

    print(f"Done in {stats['elapsed_sec']}s.")


if __name__ == "__main__":
    main()
