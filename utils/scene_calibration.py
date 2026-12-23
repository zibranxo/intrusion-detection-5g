"""
utils/scene_calibration.py
--------------------------
Scene calibration for converting real-world thresholds to pixel thresholds.

New in plan4.md §2: readiness gate + fallback strategy, variance checks,
manual override, and graceful degradation.

Status flow: PENDING → READY (or DEGRADED on failure).
"""

from __future__ import annotations

import json
import logging
import statistics
from collections import deque
from enum import Enum, auto
from pathlib import Path
from typing import List, Optional, Tuple

# Guard against missing numpy in test environments
try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore
    _HAS_NUMPY = False

# Graceful import of config constants
try:
    from config import INPUT_SIZE
    _input_size = INPUT_SIZE if isinstance(INPUT_SIZE, tuple) and len(INPUT_SIZE) == 2 else (640, 480)
except Exception:  # pragma: no cover
    _input_size = (640, 480)

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Calibration status enum
# ──────────────────────────────────────────────────────────────────────────────

class CalibrationStatus(Enum):
    """Calibration readiness states."""
    PENDING   = auto()   # Collecting samples
    READY     = auto()   # Calibrated and variance is acceptable
    DEGRADED  = auto()   # Calibration failed; using pixel fallback


# ──────────────────────────────────────────────────────────────────────────────
# SceneCalibrator
# ──────────────────────────────────────────────────────────────────────────────

class SceneCalibrator:
    """
    Adaptive scene calibrator with readiness gate, variance checks,
    manual override, and graceful degradation per plan4.md §2.
    """

    # Gate thresholds (plan4.md §2)
    MIN_DETECTIONS      = 10         # min person detections before considering
    MAX_HEIGHT_CV       = 0.35     # coeff of variation threshold
    MIN_SAMPLES_PER_BIN = 5          # per perspective bin
    NOMINAL_SCALE_PXPM  = 70.0       # nominal pixels-per-meter fallback

    def __init__(
        self,
        camera_id: str = "default",
        min_samples: int = 30,
        history_maxlen: int = 300,
        calibration_dir: Path | str = Path("results/calibrations"),
        fps: float = 30.0,
        manual_override: dict | None = None,
    ) -> None:
        self.camera_id = str(camera_id)
        self.min_samples = min_samples
        self.history_maxlen = history_maxlen
        self.calibration_dir = Path(calibration_dir)
        self.calibration_dir.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self._manual_override = manual_override or {}

        # Collect frame-by-frame for readiness gate
        self._total_frames = 0
        # (height_px, y_position) tuples
        self._samples: deque[Tuple[float, float]] = deque(maxlen=history_maxlen)

        # Perspective lookup table
        self._num_bins = 10
        self._scale_lookup: List[Optional[float]] = [None] * self._num_bins
        self._overall_scale: float = 0.0
        self._is_calibrated = False

        # Status
        self._status = CalibrationStatus.PENDING

        # Try manual override first
        if self._try_manual_override():
            self._status = CalibrationStatus.READY
            self._is_calibrated = True
        else:
            self._load_calibration()
            if self._is_calibrated:
                self._status = CalibrationStatus.READY

    # ── Status / Gate API ───────────────────────────────────────────────

    def is_calibrated(self) -> bool:
        """Return True if calibration has been computed or overridden."""
        return self._is_calibrated and self._status == CalibrationStatus.READY

    def is_ready(self) -> bool:
        """Return True if calibration is accurate enough to trust."""
        if self._manual_override:
            return True
        return self._status == CalibrationStatus.READY

    def calibration_status(self) -> CalibrationStatus:
        """Return the current calibration status."""
        return self._status

    def calibration_status_dict(self) -> dict:
        """Structured dict for the health endpoint."""
        return {
            "status": self._status.name,
            "is_calibrated": self._is_calibrated,
            "samples": len(self._samples),
            "meters_per_pixel": self.meters_per_pixel if self._is_calibrated else None,
            "cv": self._height_cv() if self._samples else None,
        }

    # ── Public calibration API ──────────────────────────────────────────

    @property
    def meters_per_pixel(self) -> float:
        """Current scale (meters per pixel). Falls back to nominal if uncalibrated."""
        if self._is_calibrated and self._overall_scale > 0:
            return 1.0 / self._overall_scale
        # Nominal: 1.7 m person over ~1/4 of frame height
        h = _input_size[1]
        return 1.7 / (h / 4)

    def get_scale(self, y_position: float = 0) -> float:
        """Return pixels-per-meter at the given y-position."""
        if self._is_calibrated:
            bin_idx = int((y_position / _input_size[1]) * self._num_bins)
            bin_idx = max(0, min(self._num_bins - 1, bin_idx))
            scale_bin = self._scale_lookup[bin_idx]
            if scale_bin is not None:
                return scale_bin
            return self._overall_scale if self._overall_scale > 0 else self.NOMINAL_SCALE_PXPM
        return self.NOMINAL_SCALE_PXPM

    def update(self, keypoints_by_id=None, bboxes_by_id=None) -> None:
        """
        Collect height samples from current detections.
        Backward-compatible: accepts same args as original interface.
        """
        if not bboxes_by_id:
            return
        # Collect height from each bbox as a proxy measure
        for track_id, bbox in (bboxes_by_id or {}).items():
            x1, y1, x2, y2 = bbox
            height_px = float(y2 - y1)
            y_position = float((y1 + y2) / 2.0)
            self._samples.append((height_px, y_position))

        self._total_frames += 1
        # Periodically try auto-calibrating if enough samples
        if len(self._samples) >= self.min_samples:
            self._maybe_compute_calibration()

    def get_pixel_threshold(self, real_world_meters: float, y_position: float = 0) -> float:
        """Convert real-world meters to pixel threshold."""
        if self._is_calibrated:
            scale = self.get_scale(y_position)
            return real_world_meters * scale
        # Fallback: rough heuristic
        return real_world_meters * 100.0

    def force_recalibration(self) -> None:
        """Discard calibration and start fresh."""
        self._samples.clear()
        self._scale_lookup = [None] * self._num_bins
        self._is_calibrated = False
        self._status = CalibrationStatus.PENDING
        cal_file = self.calibration_dir / f"{self.camera_id}.json"
        if cal_file.is_file():
            try:
                cal_file.unlink()
            except OSError:
                pass

    # ── Internal helpers ──────────────────────────────────────────────

    def _height_cv(self) -> float:
        """Coefficient of variation of sample heights."""
        if not self._samples:
            return float('inf')
        heights = [h for h, _ in self._samples]
        if len(heights) < 2:
            return float('inf')
        if _HAS_NUMPY:
            med = float(np.median(heights))
        else:
            med = float(statistics.median(heights))
        mean = sum(heights) / len(heights)
        std = (sum((h - mean) ** 2 for h in heights) / len(heights)) ** 0.5
        return std / med if med != 0 else float('inf')

    def _try_manual_override(self) -> bool:
        """Check for manual calibration override from config."""
        if not self._manual_override:
            return False
        mpp = self._manual_override.get("meters_per_pixel")
        if mpp is not None:
            self._overall_scale = 1.0 / float(mpp)
            self._is_calibrated = True
            logger.info("[calibration] Manual override: mpp=%.4f", mpp)
            return True
        camera_height = self._manual_override.get("camera_height_m")
        if camera_height is not None:
            nominal = self.NOMINAL_SCALE_PXPM
            self._overall_scale = nominal * (4.0 / float(camera_height))
            self._is_calibrated = True
            logger.info("[calibration] Manual camera_height: %.1f m", camera_height)
            return True
        return False

    def _maybe_compute_calibration(self) -> None:
        """Try to compute calibration from collected samples."""
        cv = self._height_cv()
        if cv > self.MAX_HEIGHT_CV:
            # High variance — could be mixed ages, occluded scene, etc.
            logger.warning(
                "[calibration] High CV (%.2f > %.2f), skipping auto-cal", cv, self.MAX_HEIGHT_CV
            )
            self._status = CalibrationStatus.DEGRADED
            return

        # Split samples into bins by y_position
        bin_samples: List[List[float]] = [[] for _ in range(self._num_bins)]
        overall_scales: List[float] = []

        for height_px, y_pos in self._samples:
            scale = height_px / 1.7  # pixels per meter
            overall_scales.append(scale)
            bin_idx = int((y_pos / _input_size[1]) * self._num_bins)
            bin_idx = max(0, min(self._num_bins - 1, bin_idx))
            bin_samples[bin_idx].append(scale)

        # Median scale for each bin
        self._scale_lookup = []
        for samples in bin_samples:
            if len(samples) >= self.MIN_SAMPLES_PER_BIN:
                if _HAS_NUMPY:
                    self._scale_lookup.append(float(np.median(samples)))
                else:
                    self._scale_lookup.append(float(statistics.median(samples)))
            else:
                self._scale_lookup.append(None)

        # Overall median
        if overall_scales:
            if _HAS_NUMPY:
                self._overall_scale = float(np.median(overall_scales))
            else:
                self._overall_scale = float(statistics.median(overall_scales))
        else:
            self._overall_scale = self.NOMINAL_SCALE_PXPM

        self._is_calibrated = True
        self._status = CalibrationStatus.READY
        self._save_calibration()

    def _save_calibration(self) -> None:
        """Save calibration to disk."""
        data = {
            "camera_id": self.camera_id,
            "scale_lookup": self._scale_lookup,
            "overall_scale": self._overall_scale,
            "num_samples": len(self._samples),
            "num_bins": self._num_bins,
            "status": self._status.name,
        }
        out_file = self.calibration_dir / f"{self.camera_id}.json"
        try:
            with open(out_file, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.warning("[calibration] Could not save calibration: %s", e)

    def _load_calibration(self) -> None:
        """Load calibration from disk."""
        in_file = self.calibration_dir / f"{self.camera_id}.json"
        if not in_file.is_file():
            return
        try:
            with open(in_file) as f:
                data = json.load(f)
            self._scale_lookup = data.get("scale_lookup", [])
            self._overall_scale = data.get("overall_scale", 0.0)
            self._is_calibrated = True
            logger.info("[calibration] Loaded calibration for camera %s", self.camera_id)
        except Exception as e:
            logger.warning("[calibration] Could not load calibration: %s", e)
            self._is_calibrated = False
