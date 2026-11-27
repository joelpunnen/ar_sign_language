# AR Sign Language Translator

Real-time isolated American Sign Language (ASL) recognition for 20 signs using MediaPipe Holistic landmarks, a PyTorch Bidirectional GRU (`SignGRU`), and an AR-style OpenCV caption overlay anchored near the signer's head/shoulders.

## Target Signs (20)
`bad`, `bye`, `dad`, `drink`, `finish`, `go`, `happy`, `hello`, `home`, `hungry`, `like`, `mom`, `no`, `please`, `sleep`, `thankyou`, `thirsty`, `wait`, `water`, `yes`

## Project Structure
```text
ar_sign_language/
  SPEC.md              # Project specification and phased plan
  REPORT.md            # Technical report draft with results from results/
  requirements.txt     # Python dependencies
  data/
    raw/               # Kaggle asl-signs files (train.csv, sign map, parquet files)
    processed/         # X.npy, y.npy, participants.npy, labels.json
  src/
    test_webcam.py     # Phase 0: 10s webcam + MediaPipe Holistic sanity check
    preprocess.py      # Phase 1: Parquet -> normalized (N, 32, 150) arrays
    model.py           # Phase 2/3: SignGRU and SignCNN1D architectures
    train.py           # Phase 2/3: Participant-level split training
    evaluate.py        # Phase 3: Test metrics, confusion matrices, comparison table
    realtime.py        # Phase 4/5: Live webcam AR caption overlay + latency logging
    live_test.py       # Phase 5: Interactive live protocol & latency/threshold analysis
  models/
    best_model.pt      # Best SignGRU checkpoint (final choice)
    best_cnn_model.pt  # Best SignCNN1D checkpoint
  results/             # Metrics JSON/CSV, plots, confusion matrices, latency logs
```

## Setup
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
Place the Kaggle `asl-signs` dataset (`train.csv`, `sign_to_prediction_index_map.json`, `train_landmark_files/`) in `data/raw/`.

## Run Instructions

### 1. Webcam + MediaPipe Check (`src/test_webcam.py`)
```powershell
.\.venv\Scripts\python.exe src\test_webcam.py
```

### 2. Preprocessing (`src/preprocess.py`)
Extracts 75 landmarks (`left_hand` 21, `right_hand` 21, `pose` 33; `x, y` only = 150 features), normalizes by mid-shoulder and shoulder width, resamples/pads to 32 frames, and saves arrays to `data/processed/` plus sanity plots to `results/`.
```powershell
.\.venv\Scripts\python.exe src\preprocess.py
```

### 3. Training (`src/train.py`)
Trains on a disjoint participant-level split (`15` train / `3` val / `3` test participants).
```powershell
# Baseline Bidirectional GRU (saves models/best_model.pt)
.\.venv\Scripts\python.exe src\train.py --model gru

# 1D-CNN comparison model (saves models/best_cnn_model.pt)
.\.venv\Scripts\python.exe src\train.py --model cnn
```

### 4. Evaluation & Model Comparison (`src/evaluate.py`)
Generates confusion matrices, per-class precision/recall/F1, Top-1/Top-3 accuracy, latency benchmarks, and `results/model_comparison.{csv,md}`.
```powershell
.\.venv\Scripts\python.exe src\evaluate.py
```

### 5. Real-Time AR Webcam App (`src/realtime.py`)
```powershell
.\.venv\Scripts\python.exe src\realtime.py
```
Optional flags:
- `--tts`: enable `pyttsx3` text-to-speech output
- `--threshold 0.55`: confidence threshold (tunable live with `+`/`-`)
- `--smooth-window 3`: majority-vote smoothing window
- `--min-frames 10`: minimum frames per segmented sign
- `--timeout 2.0`: max capture duration per sign (seconds)
- `--checkpoint models/best_model.pt`: model checkpoint path

Controls: `q` to quit, `c` to clear sentence, `+`/`-` to adjust confidence threshold.

### 6. Live Testing & Latency Analysis (`src/live_test.py`)
```powershell
# Run interactive 5-attempt-per-sign protocol (writes results/live_test.csv)
.\.venv\Scripts\python.exe src\live_test.py --condition indoor_normal --attempts 5

# Recompute latency summary and validation threshold sweep from results/latency.csv
.\.venv\Scripts\python.exe src\live_test.py --analyze-only
```

## Key Results Summary
- **Offline Unseen-Signer Test (`SignGRU`, 1,012 clips)**: **66.01%** Top-1 accuracy, **83.00%** Top-3 accuracy, **0.6564** Macro F1 (`0.761 ms` CUDA / `7.902 ms` CPU per sample).
- **Live Webcam Streaming**: **22.47 FPS** mean (**24.31 FPS** p95), **11.842 ms** mean / **5.194 ms** p95 total prediction latency across 99 logged predictions.
- See [REPORT.md](REPORT.md) for full tables, figures, live test breakdown, and limitations.
