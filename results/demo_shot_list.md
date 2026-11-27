# Phase 5: Live Test Checklist & Demo Video Shot List

## 1. Environment Test Checklist
Run `.\.venv\Scripts\python.exe src\live_test.py --condition <label>` across these conditions:

- [ ] **Lighting**:
  - `indoor_normal`: Standard room lighting facing the camera.
  - `low_light`: Dim room / evening lamp only (check hand landmark stability).
  - `backlit`: Bright window or lamp behind signer (check false hand drops).
- [ ] **Distance**:
  - `close` (~0.5 m): Upper torso + shoulders clearly visible.
  - `medium` (~1.0 m): Torso + hips visible (ideal for hip-based segmentation).
  - `far` (~1.8 m): Verify shoulder-width normalization keeps predictions stable.
- [ ] **Background**:
  - `plain_wall`: Clean solid background.
  - `cluttered`: Bookshelf / furniture / moving background.

---

## 2. 1–2 Minute Demo Video Shot List
- **0:00 – 0:15 | Hook & Setup**: Show laptop webcam + terminal launching `src/realtime.py`. Briefly state the goal (20 ASL signs, MediaPipe Holistic + BiGRU, AR-style caption overlay).
- **0:15 – 0:45 | Live Isolated Signs**: Sign 5–6 clear signs (`hello`, `yes`, `no`, `water`, `dad`, `thirsty`). Point out the AR caption bubble tracking above the head/shoulders, confidence %, and live FPS (~22–24 FPS).
- **0:45 – 1:10 | Sentence Building & Controls**: Sign a 3–4 word sequence (`hello`, `mom`, `water`, `please`) showing the bottom sentence bar, then press `+`/`-` to adjust threshold and `c` to clear.
- **1:10 – 1:30 | Robustness & Failure Mode**: Briefly show a faster/ambiguous sign or low-light angle, plus the `0.55` threshold filtering out low-confidence noise.
- **1:30 – 1:45 | Results Recap**: Flash `results/model_comparison.md` and `results/gru_confusion_matrix.png` (66.01% unseen-signer Test Top-1, 83.00% Top-3, ~4.5 ms steady-state prediction latency).
