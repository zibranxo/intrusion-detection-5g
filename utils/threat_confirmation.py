"""
utils/threat_confirmation.py
--------------------------
Temporal threat confirmation & alert deduplication.

Full state machine: IDLE → ACCUMULATING → CONFIRMED → COOLDOWN → IDLE
Defined in plan4.md §1.

Accumulates evidence per track across frames before confirming a threat,
suppresses duplicate alerts within a cooldown window, supports severity
escalation for persistent threats, and provides explicit EXIT conditions.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional, Set

from .ids_layer import ThreatEvent, ThreatType


# ──────────────────────────────────────────────────────────────────────────────
# Enums
# ──────────────────────────────────────────────────────────────────────────────

class Severity(str, Enum):
    """Threat severity — automatically escalated for prolonged conditions."""
    LOW      = "LOW"
    MEDIUM   = "MEDIUM"
    HIGH     = "HIGH"
    CRITICAL = "CRITICAL"


class State(Enum):
    """States in the threat confirmation state machine."""
    IDLE          = auto()   # No evidence yet
    ACCUMULATING  = auto()   # Building evidence toward threshold
    CONFIRMED     = auto()   # Just confirmed; emits alert once
    COOLDOWN      = auto()   # Alert emitted; waiting before re-arming


# ──────────────────────────────────────────────────────────────────────────────
# Confirmation rule per threat type
# ──────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ConfirmationRule:
    """
    Rule controlling when a raw threat becomes a confirmed alert.

    Attributes:
        threshold:        Frames before first alert
        cooldown:         Frames to suppress repeat alerts
        exit_frames:      Frames of no detection → reset to IDLE
        decay:            Whether to decay counter on no-raw-threat (vs hard reset)
        decay_speed:      How many frames of counter to remove on no-threat
        escalate:         Whether to escalate severity
        escalation_frames: Frames after confirmation for escalation
        inactivity_reset:  Frames of inactivity → hard reset counter
    """
    threshold:         int  = 90
    cooldown:          int  = 60
    exit_frames:       int  = 60     # 2s at 30fps of no detections → EXIT
    decay:             bool = True
    decay_speed:       int  = 2       # Decrement counter by this many per no-threat frame
    escalate:          bool = True
    escalation_frames: int  = 150     # 5s after confirmation
    inactivity_reset:  int  = 10


# ──────────────────────────────────────────────────────────────────────────────
# Severity map
# ──────────────────────────────────────────────────────────────────────────────

THREAT_TYPE_SEVERITY: dict[ThreatType, Severity] = {
    ThreatType.LOITERING:        Severity.MEDIUM,
    ThreatType.CROWD_FORMATION:  Severity.HIGH,
    ThreatType.PERIMETER_BREACH: Severity.CRITICAL,
    ThreatType.LOW_CONFIDENCE:   Severity.LOW,
    ThreatType.ANOMALOUS_GAIT:   Severity.LOW,
    ThreatType.LEARNED_ANOMALY:  Severity.MEDIUM,
}


# ──────────────────────────────────────────────────────────────────────────────
# Per-track-type state
# ──────────────────────────────────────────────────────────────────────────────

class _TrackState:
    """Per-track-type state machine for threat confirmation."""

    def __init__(self) -> None:
        self.state: State = State.IDLE
        self.counter: int = 0           # consecutive raw-threat frames
        self.last_seen: int = 0         # last frame this (track, type) was active
        self.last_confirmed: int = 0     # frame at which we last emitted alert
        self.escalation_level: int = 0   # 0=base, 1=+1, 2=max
        self.site_since: int = 0         # frame we entered ACCUMULATING (for druation)


# ──────────────────────────────────────────────────────────────────────────────
# Buffer
# ──────────────────────────────────────────────────────────────────────────────

class ThreatConfirmationBuffer:
    """
    Threat confirmation with full state machine (plan4.md §1).

    States: IDLE → ACCUMULATING → CONFIRMED → COOLDOWN → IDLE
    """

    def __init__(self, rules: Optional[dict[ThreatType, ConfirmationRule]] = None) -> None:
        self._rules = rules or _default_rules()
        # track_id → (ThreatType → _TrackState)
        self._tracks: dict[int, dict[ThreatType, _TrackState]] = {}

    # ── Public API ───────────────────────────────────────────────────────

    def update(
        self,
        frame_number: int,
        raw_threats: list[ThreatEvent],
    ) -> list[ThreatEvent]:
        """
        Process raw threats and return only confirmed alerts.
        """
        confirmed: list[ThreatEvent] = []
        active: Set[tuple[int, ThreatType]] = {
            (t.track_id, t.threat_type) for t in raw_threats}

        # --- 1. Advance all states (decay or exit for inactive) ---
        for track_id in list(self._tracks):
            for ttype, state in list(self._tracks[track_id].items()):
                if (track_id, ttype) not in active:
                    self._advance_inactive(state, frame_number, ttype)

        # --- 2. Process active threats ---
        for threat in raw_threats:
            track_id, ttype = threat.track_id, threat.threat_type

            # Lazy create per-track dict
            if track_id not in self._tracks:
                self._tracks[track_id] = {}
            if ttype not in self._tracks[track_id]:
                state = _TrackState()
                state.last_seen = frame_number
                self._tracks[track_id][ttype] = state

            state = self._tracks[track_id][ttype]
            result = self._advance_active(state, frame_number, ttype, threat)
            if result is not None:
                confirmed.append(result)

        # --- 3. Prune exited tracks ---
        self._prune_tracks(frame_number)

        return confirmed

    # ── State machine transitions ────────────────────────────────────────

    def _advance_inactive(self, state: _TrackState,
                          frame_number: int, ttype: ThreatType) -> None:
        """Advance state for a (track, type) that has no raw threat this frame."""
        rule = self._rules.get(ttype)
        if rule is None:
            return

        # EXIT: too many frames without raw threat → reset to IDLE
        if frame_number - state.last_seen > rule.exit_frames:
            state.state = State.IDLE
            state.counter = 0
            state.escalation_level = 0

    def _advance_active(self, state: _TrackState,
                        frame_number: int, ttype: ThreatType,
                        threat: ThreatEvent) -> Optional[ThreatEvent]:
        """Advance state for an active raw threat; returns confirmed ThreatEvent
        or None."""
        rule = self._rules.get(ttype)
        if rule is None:
            return None

        prev_last_seen = state.last_seen
        state.last_seen = frame_number

        # Decay on missed frames before advancing
        if rule.decay and state.state == State.ACCUMULATING:
            missed_frames = frame_number - prev_last_seen - 1
            if missed_frames > 0:
                state.counter = max(0, state.counter - rule.decay_speed * missed_frames)

        if state.state == State.IDLE:
            state.state = State.ACCUMULATING
            state.counter = 1
            state.site_since = frame_number
            return None

        if state.state == State.ACCUMULATING:
            state.counter += 1
            if state.counter >= rule.threshold:
                # Transition to CONFIRMED → emit alert
                state.state = State.CONFIRMED
                state.last_confirmed = frame_number
                state.escalation_level = 0
                severity = self._severity_for(threat, 0)
                return self._make_event(threat, frame_number, state.counter, severity)
            return None

        if state.state == State.CONFIRMED:
            # After emitting, immediately move to COOLDOWN
            state.state = State.COOLDOWN
            state.counter += 1
            # Check escalation
            if rule.escalate:
                if frame_number - state.last_confirmed >= rule.escalation_frames:
                    state.escalation_level = min(state.escalation_level + 1, 2)
                    severity = self._severity_for(threat, state.escalation_level)
                    return self._make_event(threat, frame_number, state.counter, severity)
            return None

        if state.state == State.COOLDOWN:
            state.counter += 1
            # Cooldown expired?
            if state.last_confirmed and (frame_number - state.last_confirmed) > rule.cooldown:
                state.state = State.IDLE
                state.counter = 0
            return None

        return None

    def _make_event(self, threat: ThreatEvent, frame_number: int,
                    confirmed_frames: int, severity: Severity) -> ThreatEvent:
        return ThreatEvent(
            timestamp=threat.timestamp,
            frame_number=frame_number,
            track_id=threat.track_id,
            threat_type=threat.threat_type,
            confidence=threat.confidence,
            bbox=threat.bbox,
            metadata={
                **threat.metadata,
                "confirmed_frames": confirmed_frames,
                "severity": severity.value,
                "escalation_level": None,
            }
        )

    def _prune_tracks(self, frame_number: int) -> None:
        """Remove tracks that are far gone and have no state worth keeping."""
        # In a full implementation, we could prune based on age
        pass

    # ── Helpers ──────────────────────────────────────────────────────────

    def _severity_for(self, threat: ThreatEvent, escalation_level: int) -> Severity:
        base = THREAT_TYPE_SEVERITY.get(threat.threat_type, Severity.LOW)
        if escalation_level == 0:
            return base
        order = [Severity.LOW, Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL]
        idx = order.index(base)
        return order[min(idx + escalation_level, len(order) - 1)]


# ──────────────────────────────────────────────────────────────────────────────
# Default rules
# ──────────────────────────────────────────────────────────────────────────────

def _default_rules() -> dict[ThreatType, ConfirmationRule]:
    return {
        ThreatType.LOITERING:        ConfirmationRule(threshold=90,  cooldown=60,  exit_frames=60,  decay=True,  escalate=True),   # 3s confirm
        ThreatType.CROWD_FORMATION:  ConfirmationRule(threshold=15,  cooldown=120, exit_frames=60,  decay=True,  escalate=False),  # 0.5s confirm
        ThreatType.PERIMETER_BREACH: ConfirmationRule(threshold=5,   cooldown=60,  exit_frames=30,  decay=False, escalate=True),   # near-instant
        ThreatType.LOW_CONFIDENCE:   ConfirmationRule(threshold=15,  cooldown=60,  exit_frames=60,  decay=True,  escalate=False),
        ThreatType.ANOMALOUS_GAIT:   ConfirmationRule(threshold=10,  cooldown=60,  exit_frames=45,  decay=True,  escalate=False),
        ThreatType.LEARNED_ANOMALY:  ConfirmationRule(threshold=5,   cooldown=60,  exit_frames=30,  decay=False, escalate=False),
    }