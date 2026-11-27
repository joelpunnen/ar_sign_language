# Technical Report: Real-Time AR Sign Language Translation

## 1. Problem
Communication barriers between Deaf/hard-of-hearing signers and non-signing listeners motivate lightweight, real-time sign language recognition systems. Unlike batch video classification, an augmented-reality (AR) captioning prototype must run at interactive frame rates on commodity hardware, normalize across varying camera distances and body sizes, generalize to unseen signers, and anchor readable captions in the visual scene without obscuring the signer's hands.

## 2. Related Work
- **Landmark-based Sign Recognition**: Using pose and hand keypoints (e.g., MediaPipe Holistic) decouples appearance/background clutter from motion kinematics, enabling compact sequence models (RNNs/GRUs, 1D-CNNs, Transformers) to run in milliseconds compared to heavy 3D-CNN/video backbones.
- **Google Isolated Sign Language Recognition (`asl-signs`)**: Standardized a large multi-participant corpus of MediaPipe Holistic landmark sequences for 250 ASL signs, highlighting the challenge of **signer-independent generalization** when splitting strictly by participant.

## 3. Method

### 3.1 Global Feature Specification
Identical preprocessing is shared between training ([src/preprocess.py](src/preprocess.py)) and live inference ([src/realtime.py](src/realtime.py)):
- **Landmarks**: `left_hand` (21), `right_hand` (21), and `pose` (33) = **75 landmarks** (face excluded).
- **Coordinates**: `(x, y)` only (`z` excluded) $\rightarrow$ **150 features per frame**.
- **Per-frame Normalization**: Subtract the mid-shoulder point (`pose` landmarks 11 and 12) and divide by shoulder width; missing (`NaN`) landmarks are set to `0.0`.
- **Temporal Alignment**: Clips longer than 32 frames are uniformly subsampled; shorter clips are zero-padded to **32 frames** (`(32, 150)`).
- **Camera Convention**: Frames are **not** mirrored before MediaPipe Holistic; only the final display frame is horizontally flipped.

### 3.2 Models & Training
- **Participant-Level Split** (`results/split.json`): 21 participants split disjointly into **15 train** (5,433 clips), **3 validation** (1,174 clips), and **3 unseen test** (1,012 clips).
- **Baseline (`SignGRU`)**: 2-layer bidirectional GRU (`hidden_dim=128`, `dropout=0.3`), masked mean pooling over non-padded frames, `LayerNorm`, linear classifier (`517,140` parameters).
- **Comparison (`SignCNN1D`)**: 3-layer temporal 1D-CNN (`128 -> 192 -> 256` channels, kernels `5, 5, 3`, `BatchNorm1d`, `GELU`, `Dropout`), masked global average pooling, linear classifier (`373,204` parameters).
- **Optimization & Augmentation**: `AdamW(lr=1e-3, weight_decay=1e-4)`, `CosineAnnealingLR`, `CrossEntropyLoss(label_smoothing=0.1)`, batch size 64, early stopping (patience 15) on validation accuracy. Train-only augmentations: random rotation ($\pm 12^\circ$), scaling ($0.9\text{–}1.1$), shift ($\pm 0.08$), and random frame dropout (1–3 frames, $p=0.5$).

### 3.3 Real-Time Segmentation & AR Overlay
- **Segmentation**: Capturing starts when at least one hand wrist is visible above the hip (`pose` 23/24) and ends when hands drop for 5 consecutive frames or after a `2.0s` timeout (minimum `10` frames after tuning).
- **Smoothing & Thresholding**: Majority vote over the last `3` accepted predictions above confidence threshold `0.55` (tuned from `0.60` via validation sweep).
- **AR Overlay**: Semi-transparent rounded caption bubble anchored above the signer's head/shoulders (`pose` 0, 11, 12), bottom sentence bar, live FPS/state HUD, and optional `pyttsx3` TTS.

## 4. Dataset
From Kaggle `asl-signs` (94,477 total clips, 250 signs), we extracted the **20-sign subset** (`results/preprocess_stats.json`):
- **Clips**: **7,619** across **21 participants** (346–402 clips per sign; **277,789** raw frames).
- **Missing Hand Statistics (raw frames)**: left hand missing in **70.02%** of frames, right hand missing in **67.29%**, and both hands missing in **37.61%**.

## 5. Results

### 5.1 Offline Model Comparison (Unseen Signers Test Set, 1,012 clips)
From `results/model_comparison.csv`:

| Model | Params | Val Top-1 | Test Top-1 | Test Top-3 | Macro F1 | CPU ms/sample | CUDA ms/sample |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SignGRU` | 517,140 | 0.7802 | **0.6601** | **0.8300** | **0.6564** | 7.902 | **0.761** |
| `SignCNN1D` | 373,204 | **0.7853** | 0.6235 | 0.8132 | 0.6153 | **0.643** | 0.997 |

`SignGRU` is selected as the final model due to stronger unseen-signer generalization (**+3.66%** Test Top-1, **+4.11%** Macro F1).

### 5.2 Figures
- Sanity skeleton grids: `results/sanity_sample_1.png`, `results/sanity_sample_2.png`, `results/sanity_sample_3.png`
- Training curves: `results/gru_training_curves.png`, `results/cnn_training_curves.png`
- Confusion matrices: `results/gru_confusion_matrix.png`, `results/cnn_confusion_matrix.png`

### 5.3 Top 3 Most Confused Sign Pairs (`SignGRU` Test Set)
From `results/confused_pairs.json`:
1. **`bad` ↔ `thankyou`** (15 errors: 12 `bad` → `thankyou`, 3 `thankyou` → `bad`) — both begin with a flat hand at the chin/mouth moving forward/downward; without depth (`z`) or facial cues, 2D trajectories overlap.
2. **`go` ↔ `yes`** (14 errors: 11 `go` → `yes`, 3 `yes` → `go`) — compact wrist/hand motion near chest height blurs in 2D projection.
3. **`hungry` ↔ `like`** (13 errors: 7 `hungry` → `like`, 6 `like` → `hungry`) — both occur on the upper chest/sternum with downward/outward motion that is ambiguous without depth.

### 5.4 Real-Time Latency, FPS & Threshold Sweep
From `results/latency_summary.json` (99 logged live predictions in `results/latency.csv`):
- **Preprocess latency**: mean **1.581 ms**, p95 **1.971 ms**
- **Inference latency**: mean **10.260 ms** (includes 3 cold-start CUDA spikes of 133–445 ms, mitigated by adding startup warmup), p95 **3.453 ms**
- **Total prediction latency**: mean **11.842 ms**, p95 **5.194 ms**
- **Webcam + MediaPipe FPS**: mean **22.47 FPS**, p95 **24.31 FPS**
- **Validation threshold sweep** (`results/threshold_sweep.json`): lowering threshold from `0.60` to `0.55` increases coverage from **81.94%** to **83.65%** while maintaining **84.93%** accuracy on accepted predictions.

### 5.5 Live Webcam Protocol (`results/live_test.csv`)
Across **50 live trials** (`indoor_normal`, 10 signs × 5 attempts each):
- **Overall live accuracy**: **9/50 (18.0%)** (`24/50` accepted at `0.55`, **5/24 (20.8%)** correct on accepted).
- **Per-sign hits**: `thirsty` (**5/5**), `thankyou` (**2/5**), `hello` (**1/5**), `yes` (**1/5**); `bye`, `dad`, `finish`, `mom`, `no`, `water` scored **0/5** (e.g., `dad` was repeatedly classified as `hello` with `0.82–0.93` confidence, and `hello` as `mom` in 4/5 trials).

## 6. Limitations
1. **Signer Variation & Domain Shift**: Even offline, `SignGRU` drops from **78.02%** (validation) to **66.01%** (unseen test signers). Live webcam accuracy (**18.0%**) drops further due to camera angle, focal length, framing (laptop webcam vs Kaggle smartphone recordings), and individual signing style.
2. **Isolated Signs Only**: Hip-based segmentation assumes discrete pauses between signs and cannot segment co-articulated continuous signing.
3. **No Facial Grammar or Depth**: Excluding face landmarks and `z` coordinates removes non-manual markers (eyebrows, mouth morphemes) and front-to-back depth cues critical for pairs like `bad`/`thankyou` and `hungry`/`like`.

## 7. Future Work
- **Signer Adaptation & Domain Augmentation**: Collect a small calibration set (3–5 clips/sign) from the target user/webcam for few-shot fine-tuning, and add perspective/pitch augmentation.
- **Continuous Signing**: Replace discrete hip-threshold segmentation with sliding-window CTC or transducer decoding.
- **On-Device Mobile & AR Glasses**: Export `SignGRU` to ONNX/TFLite or run MediaPipe Tasks JS in-browser for low-latency mobile/AR-glasses deployment.
