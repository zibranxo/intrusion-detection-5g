"""
eval_map.py
-----------
Pose mAP parity evaluation script for the 5G MEC IDS pipeline.

Evaluates exported YOLOv8n-pose variants (FP32, FP16, INT8 ONNX) on a
YOLO-format pose validation dataset (e.g., coco-pose.yaml / coco8-pose.yaml),
computes mAP@0.50 and mAP@0.50-0.95 deltas against FP32, checks the <1.5%
parity threshold documented in README.md, and saves results to
results/map_eval.json.

Usage:
    python eval_map.py --data coco-pose.yaml --device cuda
    python eval_map.py --data coco8-pose.yaml --device cpu --skip-int8
"""

import argparse
import json
import time
from pathlib import Path
from typing import Optional

from config import (
    FP16_PT_PATH,
    INPUT_SIZE,
    ONNX_FP32_PATH,
    ONNX_INT8_PATH,
    RESULTS_DIR,
    YOLO_WEIGHTS,
)

MAX_ALLOWED_MAP_DROP_PCT = 1.5


def evaluate_variant(
    variant: str,
    model_path: str,
    data_yaml: str,
    device: str,
    imgsz: int,
    half: bool = False,
) -> dict:
    """Run Ultralytics validation on a single model variant."""
    from ultralytics import YOLO

    print(f"[eval_map] Evaluating {variant}: {model_path} (device={device}, imgsz={imgsz}, half={half})")
    model = YOLO(model_path, task="pose")
    metrics = model.val(
        data=data_yaml,
        imgsz=imgsz,
        device=device,
        half=half,
        verbose=False,
    )

    pose = getattr(metrics, "pose", None)
    box = getattr(metrics, "box", None)

    return {
        "variant": variant,
        "model_path": model_path,
        "device": device,
        "imgsz": imgsz,
        "half": half,
        "pose_map50": round(float(pose.map50), 5) if pose is not None else None,
        "pose_map50_95": round(float(pose.map), 5) if pose is not None else None,
        "box_map50": round(float(box.map50), 5) if box is not None else None,
        "box_map50_95": round(float(box.map), 5) if box is not None else None,
    }


def _pct_drop(baseline: Optional[float], candidate: Optional[float]) -> Optional[float]:
    if baseline is None or candidate is None or baseline <= 0:
        return None
    return round(((baseline - candidate) / baseline) * 100.0, 3)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate mAP parity across FP32, FP16, and INT8 YOLOv8n-pose models."
    )
    parser.add_argument("--data", required=True, help="Pose dataset YAML (e.g., coco-pose.yaml)")
    parser.add_argument("--device", default="cuda", help="Device for validation (cuda/mps/cpu)")
    parser.add_argument("--imgsz", type=int, default=max(INPUT_SIZE), help="Validation image size")
    parser.add_argument("--skip-fp16", action="store_true", help="Skip FP16 evaluation")
    parser.add_argument("--skip-int8", action="store_true", help="Skip INT8 ONNX evaluation")
    parser.add_argument("--include-fp32-onnx", action="store_true", help="Also evaluate FP32 ONNX")
    parser.add_argument("--output", default=str(RESULTS_DIR / "map_eval.json"), help="Output JSON path")
    args = parser.parse_args()

    variants: list[tuple[str, str, bool]] = []
    if Path(YOLO_WEIGHTS).exists():
        variants.append(("FP32", YOLO_WEIGHTS, False))
    else:
        print(f"[eval_map] Skipping FP32 — {YOLO_WEIGHTS} not found")

    if not args.skip_fp16:
        fp16_path = FP16_PT_PATH if Path(FP16_PT_PATH).exists() else YOLO_WEIGHTS
        if Path(fp16_path).exists():
            variants.append(("FP16", fp16_path, args.device != "cpu"))
        else:
            print(f"[eval_map] Skipping FP16 — {fp16_path} not found")

    if args.include_fp32_onnx:
        if Path(ONNX_FP32_PATH).exists():
            variants.append(("FP32-ONNX", ONNX_FP32_PATH, False))
        else:
            print(f"[eval_map] Skipping FP32-ONNX — {ONNX_FP32_PATH} not found")

    if not args.skip_int8:
        if Path(ONNX_INT8_PATH).exists():
            variants.append(("INT8-ONNX", ONNX_INT8_PATH, False))
        else:
            print(f"[eval_map] Skipping INT8-ONNX — {ONNX_INT8_PATH} not found")

    if not variants:
        raise RuntimeError("No model variants found to evaluate.")

    results: list[dict] = []
    for name, path, half in variants:
        results.append(evaluate_variant(name, path, args.data, args.device, args.imgsz, half=half))

    baseline = next((r for r in results if r["variant"] == "FP32"), results[0])
    for r in results:
        drop_pose = _pct_drop(baseline["pose_map50_95"], r["pose_map50_95"])
        drop_box = _pct_drop(baseline["box_map50_95"], r["box_map50_95"])
        r["pose_map50_95_drop_pct"] = drop_pose
        r["box_map50_95_drop_pct"] = drop_box
        r["within_1_5_pct"] = (drop_pose <= MAX_ALLOWED_MAP_DROP_PCT) if drop_pose is not None else None

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "data": args.data,
            "device": args.device,
            "imgsz": args.imgsz,
            "max_allowed_drop_pct": MAX_ALLOWED_MAP_DROP_PCT,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2))

    print(f"\n{'Variant':<12} {'Pose mAP50':>11} {'Pose mAP50-95':>14} {'Drop %':>8} {'≤1.5%?':>8}")
    print("-" * 57)
    for r in results:
        p50 = f"{r['pose_map50']:.4f}" if r["pose_map50"] is not None else "—"
        p95 = f"{r['pose_map50_95']:.4f}" if r["pose_map50_95"] is not None else "—"
        drop = f"{r['pose_map50_95_drop_pct']:.2f}" if r["pose_map50_95_drop_pct"] is not None else "—"
        ok = "YES" if r["within_1_5_pct"] else ("NO" if r["within_1_5_pct"] is False else "—")
        print(f"{r['variant']:<12} {p50:>11} {p95:>14} {drop:>8} {ok:>8}")
    print(f"\n[save] Results → {out_path}")


if __name__ == "__main__":
    main()
