# System Understanding — 5G MEC IDS Pipeline

## What the system does

A real-time, on-device human pose inference and behavioral intrusion detection pipeline targeting **≤25ms P95 end-to-end latency** on edge hardware. It ingests video frames, detects 17-point COCO skeletons via YOLOv8n-pose, assigns persistent track IDs via DeepSORT, and classifies five threat types (loitering, crowd formation, perimeter breach, low-confidence pose, anomalous gait) using pure geometric rules — zero additional ML inference cost.

The system was built during a Summer Research Internship at the 5G Lab, Delhi Technological University, under the URLLC/MEC track of their 5G Standalone programme.

## Architecture (as intended — not as currently runnable)

```
Camera feed (file/webcam) → Preprocess → Pose Model → DeepSORT → IDS → Output
                                    ↑
                          Alternate-frame: full inference every 2nd frame,
                          optical-flow propagation on intermediate frames
```

### 7 source files, ~3,800 lines total

| File | Role | Lines |
|---|---|---|
| `quantized_pipeline.py` | Main pipeline orchestrator | ~420 |
| `benchmark.py` | Latency/throughput benchmark harness | ~530 |
| `export_quantize.py` | One-time model export + INT8/FP16 preparation | ~300 |
| `ids_layer.py` | Behavioral IDS — 5 geometric threat rules | ~350 |
| `draw.py` | OpenCV annotation utilities (skeleton, HUD, alerts) | ~260 |
| `logger.py` | Structured threat + metrics logging | ~240 |
| `README.md` | Documentation, benchmarks, research context | ~300 |

### Model variants supported

| Variant | Format | Backend | Size vs FP32 |
|---|---|---|---|
| FP32 | PyTorch `.pt` (Ultralytics YOLO) | CUDA / MPS / CPU | 1× |
| FP16 | PyTorch `.pt` (half-precision) | CUDA / MPS | 0.5× |
| INT8 | ONNX static quantized | ONNX Runtime (CUDA/CPU EP) | 0.25× |

### Pipeline stages per frame

1. **Ingest + Preprocess** — BGR→RGB, HWC→NCHW, normalize to [0,1], resize to 640×480
2. **Alternate-frame inference** — Full YOLOv8n-pose every 2nd frame; Lucas-Kanade optical flow (Shi-Tomasi corners, pyramid LK, 3-level) propagates bboxes on skipped frames
3. **DeepSORT tracker** — Persistent track IDs across occlusion (max_age=30)
4. **Behavioral IDS** — 5 geometric rules: loitering, crowd, perimeter, low-confidence, anomalous gait
5. **Render** — Skeleton overlay, track labels, threat banners, latency HUD

### Key design decisions

- **Alternate-frame inference** halves model inference load. Assumes temporal coherence is sufficient for 2-frame propagation. Same strategy as Core ML camera pipelines.
- **Geometric IDS rules** instead of learned classifiers. Zero ML cost. Justification: "fast enough to run inline within the 25ms budget."
- **Centroid-based track-to-keypoint association** in the main loop (O(n²) per frame) rather than using DeepSORT's built-in feature vector matching.
- **Per-frame timing via perf_counter** on MPS, CUDA events on CUDA. Accurate but adds bookkeeping overhead.
- **Static INT8 quantization via entropy calibration** on 300 frames rather than dynamic quantization or QAT.

### Data flow

```
VideoCapture → resize(640×480) → alt_engine.process(frame)
  ├── full frame: pose_model.infer(frame) → (kps_list, bboxes_list)
  └── skip frame: optical flow → propagate last bboxes
→ DeepSort.update_tracks(detections) → tracks
→ Centroid matching: associate kps_list with track bboxes (<80px radius)
→ ids_layer.update(tracks, kp_by_id, frame_number) → threats[]
→ Draw skeletons, track labels, threat banners, latency HUD
→ Display + optional save
```

## Key strengths

1. **Well-structured codebase** — clean separation of concerns, consistent style, thorough docstrings on all public interfaces
2. **Multi-backend support** — CUDA, MPS (Apple Silicon/Metal), and CPU paths with appropriate instrumentation per backend
3. **Structured output** — ThreatEvent dataclasses with JSON serialization, newline-delimited threat logging, metrics in the same format as benchmarks
4. **Comprehensive benchmarking** — per-stage P50/P95/P99, CUDA event timers, machine + human-readable output
5. **Research framing** — the README explicitly connects design choices (alternate-frame, FP16 autocast, INT8 export) to Core ML/Neural Engine equivalents, making it a strong portfolio piece
6. **Model compression awareness** — not just "we quantized" but documented methodology (per-channel entropy calibration, calibration frame count, per-variant size/throughput/accuracy tradeoffs)

## Key limitations

> **Status note:** This section originated as an initial-snapshot review. Items marked `[Resolved]` have since been fixed in the current codebase; see [README.md](README.md) and [plan.md](plan.md) for current details.

### Critical (originally prevented running)

1. **`[Resolved]` Import structure** — earlier snapshots lacked a `utils/` package. The `utils/` package is now present and imports resolve cleanly.
2. **`[Pending artifacts]` Benchmark/eval archival** — `tests/` (37 passing tests), `eval_map.py`, and `benchmark.py` (with 20-frame warm-up exclusion) are now in place. Note that raw outputs and quantized weights from the separate RTX 3060 run referenced in `README.md` are pending upload to this local repository copy.

### Architectural

3. **`[Resolved]` Optical flow uses a single translation vector for all bboxes** — replaced with per-person Lucas-Kanade corner extraction and flow propagation in `AltFrameInference`.
4. **`[Partially resolved]` Flow failure handling** — corner loss is now isolated per bbox; DeepSORT `max_age` expires stale tracks.
5. **`[Design note]` ONNX INT8 backend** — the repository uses ONNX Runtime static INT8 quantization (`CUDAExecutionProvider`, fallback `CPUExecutionProvider`) for portability; `benchmark.py` logs `actual_providers` to report which execution provider actually ran. TensorRT remains an optional future production backend for NVIDIA GPUs.
6. **`[Resolved — simulated]` No actual 5G/network component** — software-simulated URLLC uplink is implemented in `urllc.py` and `urllc_priority.py` (no real 5G hardware).
7. **No multi-camera support** — a real MEC edge node serves multiple cameras. This is a single-stream pipeline (a prototype `utils/camera_multiplexer.py` exists for future integration).

### Performance

8. **`[Resolved]` O(n²) centroid matching per frame** — replaced with IoU-based keypoint association (`_associate_keypoints_iou`) with centroid fallback.
9. **Optical flow cost may offset savings** — Shi-Tomasi corner detection + pyramid LK costs ~1–3ms per frame, partially offsetting alternate-frame savings.
10. **No GPU-accelerated preprocessing** — frame resize, color conversion, and normalization are CPU numpy operations.
11. **No decode acceleration** — OpenCV's `VideoCapture` uses CPU software decode.

### Code quality

12. **`[Resolved]` Duplicated constants** — centralized in `config.py`.
13. **Inconsistent type hints** — some public methods have full annotations, others have none.
14. **Stale comment blocks** — minor cleanup remaining across older files.
15. **`[Resolved]` No tests** — `tests/` now has `test_ids_layer.py` and `test_tier1.py` (37 passing pytest tests).
16. **`[Resolved]` No configuration management** — centralized in `config.py`.

### Behavioral IDS

17. **Heuristic confidence scores** — rule confidence values (0.90 / 0.70 / 0.50) are configured scores, not calibrated probabilities.
18. **Per-person crowd alerts** — `ThreatConfirmationBuffer` now adds temporal confirmation and cooldown deduplication, though crowd events are still emitted per track.
19. **`[Resolved — optional]` No adaptive thresholds** — `utils/scene_calibration.py` (`SceneCalibrator`) adds optional height-based pixel-to-meter scaling with fallback to `config.py` pixel thresholds.
20. **Gait angle rule is fragile** — the hip-shoulder lateral angle is computed in image space, not world space. Camera perspective distorts it. A person walking directly toward the camera will have a near-zero angle and trigger ANOMALOUS_GAIT.
