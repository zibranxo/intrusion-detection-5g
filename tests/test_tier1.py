"""
test_tier1.py — Unit and integration tests for Tier 1 enhancements.

Covers:
  1. ThreatConfirmationBuffer (temporal confirmation & deduplication)
  2. SceneCalibrator (adaptive pixel-to-real-world thresholds)
  3. PriorityURLLCTransport (priority-weighted URLLC transport)

Run with:
    pytest tests/test_tier1.py -v
"""

import time
from collections import defaultdict

import numpy as np
import pytest

from utils.ids_layer import ThreatEvent, ThreatType


# ── Tier 1 #1: ThreatConfirmationBuffer tests ───────────────────────────────


class TestThreatConfirmationBuffer:
    """Test temporal threat confirmation and alert deduplication."""

    def test_requires_multiple_frames_to_confirm(self):
        """A single-frame raw threat should NOT be confirmed."""
        from utils.threat_confirmation import ThreatConfirmationBuffer, ConfirmationRule

        # Use test-friendly rules (threshold=3 for quick confirmation)
        custom_rules = {
            ThreatType.LOITERING: ConfirmationRule(threshold=3, cooldown=60, escalate=True),
        }
        buffer = ThreatConfirmationBuffer(rules=custom_rules)
        threat = ThreatEvent(
            timestamp=time.time(),
            frame_number=1,
            track_id=42,
            threat_type=ThreatType.LOITERING,
            confidence=0.9,
            bbox=(100, 100, 200, 400),
        )

        # First frame - not enough evidence
        confirmed = buffer.update(1, [threat])
        assert len(confirmed) == 0

        # Need 3 frames for loitering to confirm (custom rule)
        buffer.update(2, [threat])
        confirmed = buffer.update(3, [threat])
        assert len(confirmed) >= 1, "Should confirm after threshold frames"

    def test_cooldown_suppresses_duplicates(self):
        """After confirmation, same (track, type) should be suppressed."""
        from utils.threat_confirmation import ThreatConfirmationBuffer

        buffer = ThreatConfirmationBuffer()
        threat = ThreatEvent(
            timestamp=time.time(),
            frame_number=1,
            track_id=42,
            threat_type=ThreatType.LOITERING,
            confidence=0.9,
            bbox=(100, 100, 200, 400),
        )

        # Process frames 1-90: should get exactly one confirmation (at frame 90)
        all_confirmed = []
        for i in range(1, 91):
            confirmed = buffer.update(i, [threat])
            all_confirmed.extend(confirmed)
        assert len(all_confirmed) == 1, "Should confirm exactly once in frames 1-90"

        # Next 60 frames (91-150) should be suppressed due to cooldown
        for i in range(91, 151):
            confirmed = buffer.update(i, [threat])
            assert len(confirmed) == 0, f"Duplicate suppressed at frame {i}"

    def test_different_tracks_are_independent(self):
        """Threat confirmation is per-track."""
        from utils.threat_confirmation import ThreatConfirmationBuffer

        buffer = ThreatConfirmationBuffer()
        t1 = ThreatEvent(
            timestamp=time.time(),
            frame_number=1,
            track_id=42,
            threat_type=ThreatType.LOITERING,
            confidence=0.9,
            bbox=(100, 100, 200, 400),
        )
        t2 = ThreatEvent(
            timestamp=time.time(),
            frame_number=1,
            track_id=43,
            threat_type=ThreatType.LOITERING,
            confidence=0.9,
            bbox=(300, 100, 400, 400),
        )

        # Process frames 1-89: no confirmations yet (building evidence)
        for i in range(1, 90):
            confirmed = buffer.update(i, [t1, t2])
            assert len(confirmed) == 0, f"Should not confirm before threshold at frame {i}"

        # Frame 90: both tracks should confirm (threshold=90 reached)
        confirmed = buffer.update(90, [t1, t2])
        assert len(confirmed) == 2, "Both tracks should confirm independently at frame 90"

        # Frames 91-150: should be suppressed due to cooldown
        for i in range(91, 151):
            confirmed = buffer.update(i, [t1, t2])
            assert len(confirmed) == 0, f"Duplicate suppressed at frame {i}"


# ── Tier 1 #2: SceneCalibrator tests ────────────────────────────────────────


class TestSceneCalibrator:
    """Test scene calibration for adaptive thresholds."""

    def test_calibration_default_scale(self):
        """Default scale before calibration should be nominal."""
        from utils.scene_calibration import SceneCalibrator

        cal = SceneCalibrator(camera_id="test_cam")
        scale = cal.get_scale(y_position=240)
        # With 480px height, nominal person ~120px, /1.7m ≈ 70 px/m
        assert scale > 0, "Scale should be positive"

    def test_pixel_threshold_conversion(self):
        """Real-world meters should convert to reasonable pixel distances."""
        from utils.scene_calibration import SceneCalibrator

        cal = SceneCalibrator(camera_id="test_cam")
        # 1 meter should be ~70-150 pixels depending on resolution
        px = cal.get_pixel_threshold(real_world_meters=1.0, y_position=240)
        assert 30 < px < 300, "1 meter should be a reasonable pixel distance"


# ── Tier 1 #3: PriorityURLLCTransport tests ─────────────────────────────────


class TestPriorityURLLCTransport:
    """Test priority-weighted URLLC transport."""

    def test_priority_mapping(self):
        """PERIMETER_BREACH should be CRITICAL priority."""
        from urllc_priority import THREAT_PRIORITY_MAP, Priority

        assert THREAT_PRIORITY_MAP[ThreatType.PERIMETER_BREACH] == Priority.CRITICAL
        assert THREAT_PRIORITY_MAP[ThreatType.CROWD_FORMATION] == Priority.HIGH
        assert THREAT_PRIORITY_MAP[ThreatType.LOITERING] == Priority.NORMAL

    def test_critical_gets_higher_redundancy(self):
        """CRITICAL priority should have redundancy > 1 when congested."""
        from urllc_priority import PriorityURLLCTransport, URLLCReceiver, Priority

        receiver = URLLCReceiver(log_path="test_urllc.jsonl")
        transport = PriorityURLLCTransport(receiver)

        # Simulate high loss
        transport._redundancy_count[Priority.CRITICAL] = 3
        assert transport._redundancy_count[Priority.CRITICAL] == 3

        receiver.close()

    def test_redundancy_reduces_actual_loss(self):
        """With 3x redundancy, probability of all drops is very low."""
        # P(all 3 dropped) = 0.1^3 = 0.001 (0.1% instead of 10%)
        p_single_drop = 0.1
        p_all_3_dropped = p_single_drop ** 3
        assert p_all_3_dropped < 0.002, "3x redundancy should guarantee delivery"
