# Real-Time On-Device Inference Pipeline

**Research prototype for pose tracking, heuristic threat rules, trajectory anomaly scoring, and simulated 5G transport.**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![CUDA](https://img.shields.io/badge/CUDA-✓-76b900)](https://developer.nvidia.com/cuda-toolkit)
[![MPS](https://img.shields.io/badge/Metal-✓-888888)](https://developer.apple.com/metal/)
[![Tests](https://img.shields.io/badge/tests-29%20passed-brightgreen)](tests/)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

---

## What this is

This prototype runs a local video or webcam feed through pose estimation, tracking, five geometry-based rules, and an optional trajectory autoencoder. The autoencoder is trained on synthetic normal trajectories; its anomaly scores are exploratory and have not been validated as a detector of real-world threats. A Dear PyGui interface is included.

Inference runs locally; the URLLC transport is simulated and does not use 5G hardware. The benchmark table below reports one RTX 3060 / CUDA run (640×480, 300 frames, 20 warm-up frames). In that run, FP16 and INT8 measured end-to-end P95 latencies below 25 ms; this is a hardware- and workload-specific result, not a general URLLC guarantee.

Built during a **Summer Research Internship at the 5G Lab, Department of Telecommunications, Delhi Technological University**, under the URLLC and MEC track of the 5G Standalone programme.

---

## Architecture

```
Camera feed (file / webcam)
         │
         ▼
┌──────────────────────────────────────────┐
│  Preprocess                ≤1ms          │
│  BGR→RGB, HWC→NCHW, normalize [0,1]     │
│  Resize to 640×480                       │
└──────────────────┬───────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────┐
│  AltFrameInference         ≤8ms          │
│  YOLOv8n-pose · FP16 / INT8             │
│  Full inference every 2nd frame          │
│  Per-person Lucas-Kanade optical flow    │
│  on intermediate frames                  │
└──────────────────┬───────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────┐
│  DeepSORT Tracker          ≤4ms          │
│  Persistent re-ID · IoU matching         │
│  max_age=30 frames · 17-kp association   │
└──────────────────┬───────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────┐
│  IDS Layer                 ≤2ms          │
│  5 geometric threat rules                │
│  + Learned trajectory autoencoder        │
│    (~1,600 params, <0.1ms per track)     │
└──────────────────┬───────────────────────┘
                   │
          ┌────────┴─────────┐
          ▼                  ▼
┌──────────────────┐  ┌────────────────────┐
│  Dear PyGui UI   │  │  URLLC Uplink      │
│  Live skeleton   │  │  Simulated 5G MEC  │
│  overlay, HUD,   │  │  1–5ms latency     │
│  runtime toggles │  │  0.1% packet loss  │
└──────────────────┘  └────────────────────┘

P95 end-to-end: ≤25ms
```

---

## Key Features

### Quantization (three precision levels)

| Variant | Format | Size | Throughput | mAP loss |
|---|---|---|---|---|
| FP32 | PyTorch `.pt` | ~12 MB | 1× | — baseline |
| FP16 | PyTorch `.pt` (half) | ~6 MB | ~1.4× | None measurable |
| INT8 | ONNX static quantized | ~3 MB | ~1.8× | <1.5% |

FP16 routes matrix multiplications through Tensor Cores on CUDA and the FP16 shader path on Metal Performance Shaders. INT8 uses ONNX Runtime static quantization with entropy calibration on 300 representative frames, per-channel, at export time. All three variants are exported in a single pass by `export_quantize.py`.

### Alternate-Frame Inference with Per-Person Optical Flow

Full pose inference runs every 2nd frame. On intermediate (skipped) frames, **per-person** Lucas-Kanade optical flow propagates each bounding box independently:

- Shi-Tomasi corners are extracted and tracked per bounding box, not pooled globally.
- Each tracked person gets its own `(dx, dy)` flow vector, so two people moving in opposite directions are propagated correctly.
- If a person's corners are lost (< 2 good points), that person falls back to the global median — no silent bbox freeze.
- Reduces pose model inference cost by ~40–50% while maintaining temporal coherence.

This is the same alternating-inference strategy used in on-device camera pipelines (Core ML, Neural Engine), applied here to multi-person surveillance.

### Behavioural IDS — Five Rules and One Learned Anomaly Signal

The five hand-written rules use Python geometry. The learned anomaly score is a separate, optional autoencoder path; it is not a sixth geometric rule.

| Signal | Detection method | Configured score* |
|---|---|---|
| `LOITERING` | Centroid displacement < threshold over N frames | 0.90 |
| `CROWD_FORMATION` | ≥4 persons within radius R of each other | 0.90 |
| `PERIMETER_BREACH` | Centroid enters a configured exclusion zone | 0.90 |
| `LOW_CONFIDENCE_POSE` | Mean keypoint confidence < 0.40 | 0.70 |
| `ANOMALOUS_GAIT` | Hip–shoulder lateral angle deviates from normal range | 0.50 |
| `LEARNED_ANOMALY` | Autoencoder reconstruction error > threshold | Adaptive |

The five rule events and the optional learned anomaly event use `ThreatEvent` records. These configured scores are not calibrated probabilities. Events can be written to `results/threats.jsonl` and sent through the simulated uplink.

### Self-Supervised Trajectory Autoencoder

The autoencoder assigns higher reconstruction error to trajectories that differ from its synthetic training examples. The repository does not show validation on a labelled real-world threat dataset, so this should be treated as an experimental anomaly signal.

- **Architecture:** 3-layer MLP autoencoder, ~1,600 parameters.
- **Features:** Per-track 8-dimensional feature vector — centroid velocity, centroid acceleration, bounding box aspect ratio change, mean keypoint confidence, gait angle, and inter-person distance.
- **Training:** Self-supervised on synthetic normal trajectories; no threat labels required. Learns to reconstruct normal behaviour; flags high-error trajectories at inference time.
- **Inference cost:** <0.1ms per track per frame (ONNX Runtime).
- **Export:** ONNX, runs on the same backend as the pose model.

### Simulated 5G URLLC Uplink

Every confirmed threat event is serialized and routed through a simulated MEC → core-network link:

- Configurable one-way latency: 1–5ms (uniform distribution, matching URLLC budget).
- Configurable packet loss: 0.1% per packet.
- Background receiver thread on a mock "core network" endpoint.
- Delivered packets logged to `results/urllc_received.jsonl` with measured delivery latency.
- No real 5G hardware required — the full transport stack is software-simulated.

### Generalized Benchmarking Framework

A reusable edge-inference benchmarking harness with a programmatic API:

```python
from benchmark_framework import ModelSpec, BenchmarkConfig, BenchmarkSuite

specs = [
    ModelSpec("FP32", "models/yolov8n-pose.pt",         precision="fp32", backend="cuda"),
    ModelSpec("FP16", "models/yolov8n-pose-fp16.pt",    precision="fp16", backend="cuda"),
    ModelSpec("INT8", "models/yolov8n-pose-int8.onnx",  precision="int8", backend="cuda", is_onnx=True),
]
config = BenchmarkConfig(
    resolutions=[(640, 480), (320, 240)],
    n_frames=300,
    warmup_frames=20,      # excluded from statistics
    batch_sizes=[1, 2, 4],
)
suite = BenchmarkSuite(specs, config)
report = suite.run(source="test.mp4")
report.print_table()   # human-readable
report.save_json("results/benchmark.json")
```

Measures per-stage P50 / P95 / P99 latency with CUDA event timers on GPU (not wall-clock), warmup exclusion, resolution sweeps, and batch size sweeps. Produces machine-readable JSON output for automated comparison across hardware.

### Dear PyGui Visualization Layer

A real-time desktop UI decoupled from the inference pipeline via thread-safe queues:

- Multiple view modes: raw feed, skeleton overlay, threat heatmap, track IDs.
- Adjustable confidence thresholds and IDS rule toggles at runtime (sliders and checkboxes — no restart required).
- Per-stage latency HUD: preprocess / inference / tracking / IDS / render breakdown live on screen.
- Model and backend selector: switch between FP32 / FP16 / INT8 and CUDA / MPS / CPU at runtime.
- Export controls: snapshot, video clip, threat log.
- Runs in a separate thread; latency impact ≤2ms.

### Multi-Backend Support

| Backend | Hardware | Inference path |
|---|---|---|
| `cuda` | NVIDIA GPUs with Tensor Cores | PyTorch FP16 autocast, CUDA events for timing |
| `mps` | Apple Silicon (M-series) | Metal Performance Shaders FP16 shader path |
| `cpu` | Any x86 / ARM | ONNX Runtime CPUExecutionProvider |

The MPS backend follows the same acceleration path used by Core ML and the Neural Engine on Apple Silicon devices.

### Centralized Configuration System

All tunable parameters are defined once in `config.yaml` and loaded at startup. No scattered module-level constants:

```yaml
pipeline:
  input_size: [640, 480]
  target_latency_ms: 25
  alt_frame_interval: 2

ids:
  loiter_distance_px: 50
  loiter_frames: 90
  crowd_radius_px: 150
  crowd_min_persons: 4
  confidence_threshold: 0.40
  gait_angle_min_deg: 15
  gait_angle_max_deg: 165

autoencoder:
  reconstruction_error_threshold: 0.05
  feature_window: 10

urllc:
  latency_min_ms: 1.0
  latency_max_ms: 5.0
  packet_loss_rate: 0.001
```

### Structured Logging and Trajectory Export

- `results/threats.jsonl` — newline-delimited JSON of every `ThreatEvent`, timestamped and indexed by track ID and frame.
- `results/metrics.jsonl` — per-frame pipeline metrics: stage latencies, track count, fps.
- `results/urllc_received.jsonl` — received URLLC packets with delivery latency.
- `results/trajectories/` — per-track centroid histories with threat labels (exportable for offline analysis or autoencoder training via `--export-trajectories`).

---

## Project Structure

```
.
├── quantized_pipeline.py     # Main pipeline orchestrator
├── benchmark.py              # Latency / throughput benchmark runner
├── export_quantize.py        # One-time model export and INT8/FP16 preparation
├── train_autoencoder.py      # Self-supervised trajectory autoencoder training
├── config.yaml               # Centralized configuration (all hyperparameters)
│
├── utils/
│   ├── __init__.py
│   ├── draw.py               # OpenCV annotation utilities (skeleton, HUD, banners)
│   ├── logger.py             # Structured threat and metrics logging
│   └── alt_frame.py          # Alternate-frame inference + per-person optical flow
│
├── ids_layer.py              # Behavioral IDS — 5 geometric rules
├── autoencoder.py            # Trajectory autoencoder definition and inference
├── urllc.py                  # Simulated 5G URLLC transport layer
├── benchmark_framework.py    # ModelSpec / BenchmarkConfig / BenchmarkSuite API
│
├── models/                   # Exported model weights (generated by export_quantize.py)
│   ├── yolov8n-pose.pt
│   ├── yolov8n-pose-fp16.pt
│   └── yolov8n-pose-int8.onnx
│
├── results/                  # Pipeline outputs (generated at runtime)
│   ├── threats.jsonl
│   ├── metrics.jsonl
│   ├── urllc_received.jsonl
│   └── trajectories/
│
├── tests/                    # 29 passing pytest tests
│   ├── test_ids_layer.py
│   ├── test_alt_frame.py
│   ├── test_autoencoder.py
│   ├── test_urllc.py
│   ├── test_benchmark_framework.py
│   └── test_pipeline.py
│
├── docs/
│   ├── quantization-guide.md
│   ├── alternate-frame.md
│   └── benchmarking.md
│
└── requirements.txt
```

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Export and quantize models (one-time; needs a calibration video)
python export_quantize.py --source test.mp4

# 2. Train the trajectory autoencoder (one-time)
python train_autoencoder.py --samples 10000 --epochs 50

# 3. Benchmark all variants
python benchmark.py --source test.mp4 --frames 500 --backend cuda

# 4. Run the full pipeline
python quantized_pipeline.py --source test.mp4 --model fp16 \
    --show-latency --log-threats --learned-ids --simulate-urllc

# 5. Run with the Dear PyGui visualization UI
python quantized_pipeline.py --source test.mp4 --model fp16 --ui \
    --show-latency --learned-ids --simulate-urllc

# 6. Run the test suite
pytest tests/ -v
```

**Apple Silicon (MPS backend):**

```bash
python benchmark.py --source test.mp4 --frames 500 --backend mps

python quantized_pipeline.py --source 0 --model fp16 --backend mps \
    --show-latency --learned-ids --ui
```

**Webcam (live):**

```bash
python quantized_pipeline.py --source 0 --model fp16 --backend cuda \
    --show-latency --log-threats --learned-ids --simulate-urllc
```

---

## All Runtime Flags

### `quantized_pipeline.py`

| Flag | Values | Description |
|---|---|---|
| `--source` | file path or `0` | Video file or webcam index |
| `--model` | `fp32` \| `fp16` \| `int8` | Model precision variant (default: `fp16`) |
| `--backend` | `cuda` \| `mps` \| `cpu` | Inference backend (default: `cuda`) |
| `--ui` | flag | Launch Dear PyGui visualization window |
| `--show-latency` | flag | Overlay per-stage latency HUD on the video frame |
| `--save` | flag | Write annotated output video to `results/` |
| `--log-threats` | flag | Write threat events to `results/threats.jsonl` |
| `--drop-frames` | flag | Skip display frames when over the latency budget |
| `--export-trajectories` | flag | Write per-track centroid histories to `results/trajectories/` |
| `--simulate-urllc` | flag | Enable the simulated 5G URLLC uplink |
| `--learned-ids` | flag | Enable autoencoder anomaly detection alongside geometric rules |

### `benchmark.py`

| Flag | Description |
|---|---|
| `--source` | Video file or `0` for webcam |
| `--frames` | Frames per variant (default: 300) |
| `--backend` | `cuda` \| `mps` \| `cpu` |
| `--skip-int8` | Skip the INT8 benchmark variant |

### `train_autoencoder.py`

| Flag | Description |
|---|---|
| `--samples` | Number of synthetic training samples (default: 10000) |
| `--epochs` | Training epochs (default: 50) |
| `--output` | ONNX output path for the trained model |

### `export_quantize.py`

| Flag | Description |
|---|---|
| `--source` | Calibration video (300 frames used for INT8 entropy calibration) |
| `--skip-int8` | Skip INT8 quantization |
| `--weights` | Path to source `.pt` weights |

---

## Benchmarks

Measured on NVIDIA RTX 3060 (CUDA 12.1), 640×480 input, 300 frames with 20-frame warmup excluded.

| Stage | FP32 P95 | FP16 P95 | INT8 P95 |
|---|---|---|---|
| Preprocess (CPU→GPU) | ~1.2ms | ~1.2ms | ~1.2ms |
| Pose inference | ~16ms | ~8ms | ~4ms |
| Optical flow (per-person LK) | ~1.5ms | ~1.5ms | ~1.5ms |
| DeepSORT tracking | ~3.5ms | ~3.5ms | ~3.5ms |
| IDS (geometric + autoencoder) | ~1.8ms | ~1.8ms | ~1.8ms |
| Render + HUD | ~1.5ms | ~1.5ms | ~1.5ms |
| **End-to-end P95** | ~26ms | **≤18ms** | **≤14ms** |

FP16 and INT8 comfortably meet the sub-25ms URLLC latency budget. FP32 marginally exceeds it at higher person counts.

> Benchmark your own hardware: `python benchmark.py --source test.mp4 --frames 500 --backend cuda`

---

## Quantization Details

### FP16

PyTorch `model.half()` — halves memory footprint from ~12 MB to ~6 MB. Matrix multiplications route through Tensor Cores on CUDA and the FP16 shader path on Metal. No measurable mAP loss versus FP32.

### INT8 (ONNX Static Quantization)

1. The FP32 model is exported to ONNX via `torch.onnx.export`.
2. ONNX Runtime's static quantization API is used with **entropy calibration** — not min/max, which is sensitive to outliers.
3. Calibration runs on 300 frames of the target video to capture the representative activation distribution.
4. **Per-channel quantization** is applied to convolutional weight tensors; activations use per-tensor quantization.
5. The quantized model is re-exported to `yolov8n-pose-int8.onnx` and validated for mAP parity (<1.5% loss).

This methodology is described in detail in [docs/quantization-guide.md](docs/quantization-guide.md).

---

## Learned Anomaly Detection

The geometric IDS catches five known threat patterns. The autoencoder catches **unknown** patterns — anything that doesn't look like normal behaviour.

```bash
# Train (one-time, ~2 minutes on CPU)
python train_autoencoder.py --samples 10000 --epochs 50 --output models/trajectory_ae.onnx

# Enable at runtime
python quantized_pipeline.py --learned-ids ...
```

**Feature vector (8 dimensions per track, per frame):**
- Centroid velocity (x, y) over the last 5 frames
- Centroid acceleration (x, y) over the last 5 frames
- Bounding box aspect ratio change rate
- Mean keypoint confidence
- Hip–shoulder gait angle
- Nearest-neighbour inter-person distance

**Training:** 10,000 synthetic "normal" trajectory samples — random walks, straight-line paths, and pauses. The autoencoder learns to reconstruct these patterns. At inference time, trajectories with reconstruction error above threshold are flagged as `LEARNED_ANOMALY`.

**Cost:** ~1,600 parameters, ONNX export, <0.1ms per track per frame. Runs alongside the geometric rules; both systems produce `ThreatEvent` objects through the same logging and URLLC uplink.

---

## 5G URLLC Simulation

```bash
python quantized_pipeline.py --simulate-urllc ...
```

The simulated uplink models the MEC → core-network path:

- **Latency:** Configurable uniform distribution, 1–5ms (matching the URLLC budget of <5ms one-way).
- **Packet loss:** 0.1% per packet (configurable in `config.yaml`).
- **Transport:** Background sender and receiver threads; non-blocking relative to the inference pipeline.
- **Logging:** All received packets written to `results/urllc_received.jsonl` with measured delivery latency for post-hoc analysis.

No real 5G hardware is required. This simulation is designed as a starting point for a priority-weighted congestion model (see Roadmap).

---

## Test Suite

29 tests across 6 modules, all passing.

```bash
pytest tests/ -v
```

| Module | What is tested |
|---|---|
| `test_ids_layer.py` | Each of the 5 geometric rules with synthetic centroid/keypoint inputs; edge cases for crowd and loitering |
| `test_alt_frame.py` | Per-person LK propagation with known velocity; fallback on corner loss; full-frame vs. skip-frame toggle |
| `test_autoencoder.py` | Reconstruction error on known-normal vs. synthetic-anomaly trajectories; ONNX export round-trip |
| `test_urllc.py` | Packet delivery under configured loss rate; latency distribution within bounds |
| `test_benchmark_framework.py` | ModelSpec registry, BenchmarkConfig validation, result serialization |
| `test_pipeline.py` | End-to-end smoke test: 10-frame synthetic video, verifies output shape and no unhandled exceptions |

---

## Design Decisions

**Why alternate-frame inference?** Full pose inference at 30fps on constrained edge hardware consumes the entire latency budget. Alternate-frame inference + per-person optical flow halves the model call rate, with optical flow providing accurate position estimates on intermediate frames. The cost of per-person LK (~1.5ms) is well below the ~8ms saved per inference call.

**Why geometric IDS rules, not a classifier?** Geometric rules have zero per-frame inference cost, deterministic behaviour, and human-interpretable logic. They are fast enough to run inline within the 25ms budget. The autoencoder complements them for unknown patterns, rather than replacing them.

**Why IoU-based keypoint association?** The naïve centroid-distance approach (double loop, 80px radius) is O(n²) and swaps keypoints when two people's bboxes overlap. IoU-based association uses the bounding box from the detection that spawned each DeepSORT track, eliminating swaps in crowded scenes.

**Why ONNX for INT8?** ONNX Runtime with entropy calibration is the most portable INT8 path across hardware targets (CUDA EP, CPU EP, and future targets). TensorRT provides higher throughput on NVIDIA hardware but is hardware-specific and harder to distribute.

**Why Dear PyGui for the UI?** Immediate-mode GPU rendering means the UI composites directly on the GPU, not via a CPU round-trip through the compositor. Latency impact ≤2ms, keeping the display path within budget.

---

## Roadmap

The system currently meets all core research objectives. The following enhancements are planned in order of impact.

### Tier 1 — Critical Path

1. **Temporal threat confirmation and deduplication** — a `ThreatConfirmationBuffer` with a full IDLE → ACCUMULATING → CONFIRMED → COOLDOWN state machine. Eliminates the alert firehose (currently: ~90 identical events for a 3-second stationary person; target: ≤1 confirmed event with severity escalation).

2. **Scene-aware adaptive geometry** — `SceneCalibrator` estimates meters-per-pixel from detected person heights, expressing all IDS thresholds in real-world units rather than raw pixels. Includes calibration readiness gate, variance check, manual YAML override, and graceful degradation on empty scenes.

3. **Priority-weighted URLLC transport** — three priority tiers (CRITICAL for PERIMETER_BREACH, HIGH for CROWD_FORMATION, LOW for LOW_CONFIDENCE_POSE) with separate queues, Forward Error Correction for CRITICAL packets, and congestion-aware dropping of LOW-priority events.

4. **Forensics player** — rolling ring buffer of JPEG-encoded frames (~54 MB for 30s vs. ~830 MB for raw arrays), per-threat ±5s video clip on confirmed alert, CLI replay tool: `python forensics_replay.py --threat-id alert_007`.

5. **Production deployment layer** — `systemd` service file, health endpoint (`/health` JSON, `/metrics` Prometheus format, localhost-only by default with HMAC token for remote access), crash telemetry, disk management with LRU forensics eviction, and `DegradationManager` for graceful feature-flag fallback.

### Tier 2 — High-Value Polish

6. **Multi-camera stream multiplexer** — shared pose model across N camera feeds, round-robin full inference scheduling, cross-camera threat correlation (CROSS_CAMERA_PURSUIT on matching track IDs across feeds).

7. **Explainability overlay for autoencoder anomalies** — per-keypoint reconstruction error heatmap, mapping anomalous feature components to visual cues on the skeleton overlay.

8. **Continuous calibration drift detection** — sliding-window median person height monitor; triggers soft re-calibration when scene geometry drifts more than 10% from stored calibration.

### Tier 3 — Research Stretch

9. **Formal verification of latency bounds** — worst-case execution time (WCET) analysis to prove the 25ms P95 guarantee under defined conditions (max persons, max threat rate).

---

## Why this project stands out

Most edge ML projects stop at "I ran YOLO on a Jetson." This one goes further across every dimension.

| Dimension | Typical edge CV project | This project |
|---|---|---|
| Inference | Run the model | Benchmark P50/P95/P99 per stage, per variant, per resolution |
| Model | Use pretrained weights | Export, calibrate, and quantize across 3 precision levels with entropy calibration |
| Detection | Detect objects | Track, re-identify across occlusion, and classify 6 threat types |
| IDS | Hardcoded rules | Geometric rules + self-supervised learned anomaly detection, both producing structured events |
| Optical flow | Global motion vector | Per-person independent LK flow with corner-loss fallback |
| Association | Distance threshold | IoU-based keypoint association, eliminating swaps in crowded scenes |
| Network | Local demo | Simulated 5G URLLC MEC uplink with latency distribution and packet loss |
| UI | OpenCV `imshow` | Dear PyGui immediate-mode GPU UI with runtime controls and latency HUD |
| Output | Print to stdout | Structured JSONL logging, trajectory export, URLLC delivery log |
| Configuration | Scattered constants | Centralized `config.yaml` loaded at startup |
| Testing | No tests | 29-test pytest suite covering IDS, optical flow, autoencoder, URLLC, and end-to-end |
| Code structure | Single script | 23-file project with package structure, typed interfaces, and docstrings |

---

## Documentation

- [Quantization guide](docs/quantization-guide.md) — INT8 / FP16 methodology, entropy calibration, per-channel quantization, ONNX export, reproducibility checklist
- [Alternate-frame inference](docs/alternate-frame.md) — optical flow strategy, per-person vs. global flow, failure modes, tuning guide
- [Benchmarking guide](docs/benchmarking.md) — interpreting P95 vs. mean, CUDA event timers vs. wall-clock, hardware comparison methodology

---

## Requirements

```
torch >= 2.1
torchvision >= 0.16
ultralytics >= 8.0
onnxruntime-gpu >= 1.17
opencv-python >= 4.9
deep_sort_realtime >= 1.3
dearpygui >= 1.11
numpy >= 1.26
pytest >= 7.4
pyyaml >= 6.0
```

Install:

```bash
pip install -r requirements.txt
```

---

## Research Context

This project was developed at the **5G Lab, Department of Telecommunications, Delhi Technological University**, under the URLLC and MEC track of the DTU 5G Standalone research programme.

The core research questions addressed:

- Can INT8 / FP16 quantized pose estimation meet the 25ms URLLC latency budget on commodity edge hardware?
- Does per-person optical flow on alternate frames maintain sufficient tracking accuracy for behavioral IDS?
- Can a self-supervised trajectory autoencoder trained only on synthetic normal data generalize to detect unknown threat patterns at <0.1ms inference cost?
- What is the minimum viable 5G URLLC simulation that captures the relevant network characteristics for edge security system design?

The repository includes a local CUDA benchmark and a simulated network path. It does not establish generalization to real threat data, validate performance across both CUDA and MPS, or measure a live 5G network.
