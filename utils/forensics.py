"""
utils/forensics.py
------------------
Threat forensics ring buffer and background clip writer.

Implements plan4.md §4 — stores *encoded JPEG bytes* (not raw NumPy arrays)
to keep memory usage at ~54 MB for 30 seconds instead of ~830 MB.
Includes DiskManager (plan4.md §6a) for LRU forensics cleanup.

Usage:
    from utils.forensics import ForensicsBuffer, DiskManager

    # In the pipeline, on every frame:
    forensics.add_frame(frame)

    # On confirmed threat:
    forensics.save_clip(threat_id="alert_007", output_dir=Path("results/forensics"))
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)

# Guard against missing cv2/numpy in test environments
try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore
    _HAS_NUMPY = False

try:
    import cv2
    _HAS_CV2 = True
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore
    _HAS_CV2 = False


# ──────────────────────────────────────────────────────────────────────────────
# ForensicsBuffer — ring buffer of encoded JPEG bytes
# ──────────────────────────────────────────────────────────────────────────────

class ForensicsBuffer:
    """
    Ring buffer that stores *encoded JPEG bytes* per frame, not raw ndarrays.
    Memory: ~60 KB/frame at 640x480 JPEG quality 75.
    For 30 s @ 30 fps → 900 frames × 60 KB ≈ 54 MB (was 900 MB raw).
    """

    def __init__(
        self,
        buffer_seconds: int = 30,
        fps: float = 30.0,
        jpeg_quality: int = 75,
        post_trigger_seconds: int = 5,
    ) -> None:
        self._buffer_seconds = buffer_seconds
        self._fps = int(fps)
        self._jpeg_quality = jpeg_quality
        self._post_trigger = post_trigger_seconds  # frames to capture after trigger
        self._maxlen = int(self._buffer_seconds * self._fps)
        # Ring buffer of (frame_number, jpeg_bytes, timestamp)
        self._ring: deque[tuple[int, bytes, float]] = deque(maxlen=self._maxlen)
        self._lock = threading.Lock()
        self._last_frame_number = 0

    # ── Public API ───────────────────────────────────────────────────────

    def add_frame(self, frame, frame_number: Optional[int] = None) -> None:
        """Encode and append a frame to the ring buffer."""
        if not _HAS_CV2:
            return
        fn = frame_number if frame_number is not None else (self._last_frame_number + 1)
        self._last_frame_number = fn
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality])
        if buf is not None:
            with self._lock:
                self._ring.append((fn, buf.tobytes(), time.perf_counter()))

    def save_clip(
        self,
        threat_id: str,
        output_dir: Path | str,
        frame_start: Optional[int] = None,
        frame_end: Optional[int] = None,
    ) -> Optional[Path]:
        """
        Decode ring-buffer frames and write ±buffer_seconds clip to disk.
        Returns the written file path or None on failure.
        """
        if not _HAS_CV2 or not _HAS_NUMPY:
            logger.error("[forensics] cv2/numpy unavailable — cannot save clip")
            return None

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"{threat_id}.mp4"

        with self._lock:
            # Determine frame range
            if frame_start is None:
                # Default: write the entire current buffer
                frames_to_write = list(self._ring)
            else:
                # Collect frames within range
                frames_to_write = [
                    r for r in self._ring if (frame_start - int(self._maxlen / 2)) <= r[0] <= (frame_end or r[0])
                ]

            if not frames_to_write:
                logger.warning("[forensics] No frames available for %s", threat_id)
                return None

        # Write on a background thread to avoid blocking inference
        writer_thread = threading.Thread(
            target=self._write_clip,
            args=(frames_to_write, out_path),
            daemon=True,
        )
        writer_thread.start()
        return out_path

    # ── Internal ───────────────────────────────────────────────────────

    def _write_clip(
        self,
        frames: List[tuple[int, bytes, float]],
        out_path: Path,
        fps: float = 30.0,
        crf: int = 28,
    ) -> None:
        """Background thread: decode JPEG bytes and write to H.264/mp4."""
        if not _HAS_CV2:
            return
        if not frames:
            return

        # Assume all frames are the same shape; decode first to get shape
        first = frames[0][1]
        first_decoded = cv2.imdecode(np.frombuffer(first, np.uint8), cv2.IMREAD_COLOR)
        if first_decoded is None:
            logger.error("[forensics] Failed to decode first frame")
            return
        h, w = first_decoded.shape[:2]

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
        if not writer.isOpened():
            logger.error("[forensics] Could not open VideoWriter for %s", out_path)
            return

        for _, raw_bytes, _ in frames:
            decoded = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
            if decoded is not None:
                writer.write(decoded)

        writer.release()
        logger.info("[forensics] Wrote clip %s (%d frames)", out_path, len(frames))


# ──────────────────────────────────────────────────────────────────────────────
# DiskManager — LRU forensics cleanup (plan4.md §6a)
# ──────────────────────────────────────────────────────────────────────────────

class DiskManager:
    """Enforces a storage quota and minimum free space for forensics clips."""

    def __init__(
        self,
        forensics_dir: Path | str,
        max_gb: float = 10.0,
        min_free_gb: float = 2.0,
    ) -> None:
        self._dir = Path(forensics_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._max_bytes = max_gb * 1024 ** 3
        self._min_free = min_free_gb * 1024 ** 3

    # ── Public API ───────────────────────────────────────────────────────

    @property
    def used_bytes(self) -> int:
        total = 0
        try:
            for f in self._dir.glob("*.mp4"):
                total += f.stat().st_size
        except OSError:
            pass
        return total

    @property
    def used_mb(self) -> float:
        return self.used_bytes / (1024 * 1024)

    @property
    def clip_count(self) -> int:
        return len(list(self._dir.glob("*.mp4")))

    def enforce_quota(self) -> None:
        """Delete oldest clips until under quota and above free-space threshold."""
        # Gather all clips sorted by mtime (oldest first)
        clips = sorted(self._dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
        used = sum(c.stat().st_size for c in clips)

        while clips:
            free = self._free_space()
            if used <= self._max_bytes and free >= self._min_free:
                break

            oldest = clips.pop(0)
            try:
                size = oldest.stat().st_size
                oldest.unlink()
                used -= size
                logger.info("disk: evicted forensics clip %s", oldest.name)
            except OSError:
                pass

    def health(self) -> dict:
        """Return disk health info for the health endpoint."""
        try:
            free = self._free_space()
            clips = list(self._dir.glob("*.mp4"))
            used = sum(c.stat().st_size for c in clips)
            return {
                "disk_free_mb": round(free / (1024 * 1024), 1),
                "forensics_clips": len(clips),
                "forensics_size_mb": round(used / (1024 * 1024), 1),
                "disk_quota_pct": round(100.0 * used / self._max_bytes, 1) if self._max_bytes else 0.0,
            }
        except Exception:
            return {"disk_free_mb": 0, "forensics_clips": 0, "forensics_size_mb": 0, "disk_quota_pct": 0.0}

    # ── Internal ───────────────────────────────────────────────────────

    def _free_space(self) -> int:
        """Return available bytes on the volume containing self._dir."""
        try:
            import shutil
            return shutil.disk_usage(self._dir).free
        except Exception:
            return 0


# ──────────────────────────────────────────────────────────────────────────────
# Helper: create a ForensicsBuffer from settings
# ──────────────────────────────────────────────────────────────────────────────

def create_forensics_buffer(config: dict) -> ForensicsBuffer:
    """Factory to build a ForensicsBuffer from a config dict."""
    return ForensicsBuffer(
        buffer_seconds=config.get("buffer_seconds", 30),
        fps=config.get("fps", 30.0),
        jpeg_quality=config.get("jpeg_quality", 75),
    )
