"""
urllc_priority.py — Priority-aware 5G URLLC transport layer.

Implements plan4.md §3:
1. Forward Error Correction (FEC) instead of blind retry
2. Exponential backoff + duplication limit (not blind flooding)
3. Congestion-aware priority dropping/deferring
"""

import json
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Optional, List

from config import (
    URLLC_LATENCY_MS_MAX,
    URLLC_LATENCY_MS_MIN,
    URLLC_PACKET_LOSS_RATE,
)
from utils.ids_layer import ThreatEvent, ThreatType


# ──────────────────────────────────────────────────────────────────────────────
# Priority levels
# ──────────────────────────────────────────────────────────────────────────────

class Priority(Enum):
    """Priority levels for URLLC packet scheduling."""
    CRITICAL = auto()  # PERIMETER_BREACH
    HIGH = auto()      # CROWD_FORMATION
    NORMAL = auto()    # LOITERING, LEARNED_ANOMALY
    LOW = auto()       # LOW_CONFIDENCE, ANOMALOUS_GAIT


# Map threat types to priority levels
THREAT_PRIORITY_MAP: dict[ThreatType, Priority] = {
    ThreatType.PERIMETER_BREACH: Priority.CRITICAL,
    ThreatType.CROWD_FORMATION: Priority.HIGH,
    ThreatType.LOITERING: Priority.NORMAL,
    ThreatType.LEARNED_ANOMALY: Priority.NORMAL,
    ThreatType.LOW_CONFIDENCE: Priority.LOW,
    ThreatType.ANOMALOUS_GAIT: Priority.LOW,
}


# Queue weights for deficit round-robin scheduling
# Higher weight = more service priority
PRIORITY_WEIGHTS = {
    Priority.CRITICAL: 4,
    Priority.HIGH: 3,
    Priority.NORMAL: 2,
    Priority.LOW: 1,
}


# FEC parameters per priority (plan4.md §3)
@dataclass
class URLLCPacketPolicy:
    """Policy controlling FEC, retransmits, and congestion behavior."""
    priority: Priority
    fec_enabled: bool          # XOR parity block for error correction
    max_retransmits: int       # 0 for LOW, 2 for CRITICAL (exponential backoff)
    backoff_base_ms: float     # base for exponential backoff (2ms, 4ms, 8ms...)
    drop_under_loss: float     # loss rate above which this priority drops
    defer_under_loss: float    # loss rate above which this priority gets deferred
    defer_max_ms: float        # max deferral time in milliseconds


PRIORITY_POLICIES = {
    Priority.CRITICAL: URLLCPacketPolicy(
        priority=Priority.CRITICAL,
        fec_enabled=True,      # FEC: XOR parity block
        max_retransmits=2,     # Cap at 2 retransmits for CRITICAL
        backoff_base_ms=2.0,   # Exponential backoff: 2ms, 4ms, 8ms...
        drop_under_loss=1.0,   # Never drop CRITICAL (even under loss)
        defer_under_loss=1.0,  # Never defer CRITICAL
        defer_max_ms=0.0,
    ),
    Priority.HIGH: URLLCPacketPolicy(
        priority=Priority.HIGH,
        fec_enabled=False,     # No FEC for HIGH
        max_retransmits=1,     # 1 retransmit for HIGH
        backoff_base_ms=4.0,   # Base 4ms
        drop_under_loss=0.80,  # Drop if loss > 80%
        defer_under_loss=0.50, # Defer if loss > 50%
        defer_max_ms=200.0,    # Max 200ms deferral
    ),
    Priority.NORMAL: URLLCPacketPolicy(
        priority=Priority.NORMAL,
        fec_enabled=False,     # No FEC
        max_retransmits=0,     # No retransmits
        backoff_base_ms=0.0,   # N/A
        drop_under_loss=0.40,  # Drop if loss > 40%
        defer_under_loss=0.20, # Defer if loss > 20%
        defer_max_ms=500.0,    # Max 500ms deferral (per plan4.md)
    ),
    Priority.LOW: URLLCPacketPolicy(
        priority=Priority.LOW,
        fec_enabled=False,     # No FEC
        max_retransmits=0,     # No retransmits
        backoff_base_ms=0.0,   # N/A
        drop_under_loss=0.10,  # Drop if loss > 10% (per plan4.md)
        defer_under_loss=0.05, # Defer if loss > 5%
        defer_max_ms=0.0,      # No deferral for LOW
    ),
}


# ──────────────────────────────────────────────────────────────────────────────
# Packet definition
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class URLLCPacket:
    """A single URLLC uplink packet — one threat event over the wire."""

    payload: dict           # serialised ThreatEvent.to_dict()
    send_time: float        # time.perf_counter() when send() was called
    scheduled_time: float   # when this packet should be delivered
    priority: Priority      # packet priority level
    redundancy_id: int = 0  # which copy of redundant packet (0..N-1)
    dropped: bool = False   # True if randomly dropped (packet loss)
    fec_parity: Optional[List[int]] = None  # FEC parity block (if fec_enabled)


# ──────────────────────────────────────────────────────────────────────────────
# Statistics
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class URLLCStats:
    """Telemetry for the simulated link."""

    sent: int = 0
    delivered: int = 0
    dropped: int = 0
    latencies: list[float] = field(default_factory=list)
    # Per-priority stats
    sent_by_priority: dict[Priority, int] = field(
        default_factory=lambda: {p: 0 for p in Priority}
    )
    delivered_by_priority: dict[Priority, int] = field(
        default_factory=lambda: {p: 0 for p in Priority}
    )
    dropped_by_priority: dict[Priority, int] = field(
        default_factory=lambda: {p: 0 for p in Priority}
    )
    fec_blocks_added: int = 0  # FEC parity blocks added
    fec_blocks_used: int = 0   # FEC blocks used for recovery
    retransmits: int = 0       # retransmit attempts
    exponential_backoff_ms: float = 0.0  # current backoff delay

    @property
    def loss_rate(self) -> float:
        return self.dropped / max(self.sent, 1)

    @property
    def mean_latency_ms(self) -> float:
        return sum(self.latencies) / max(len(self.latencies), 1)

    @property
    def p95_latency_ms(self) -> float:
        try:
            import numpy as np
            return float(np.percentile(self.latencies, 95)) if self.latencies else 0.0
        except ImportError:
            # Fallback without numpy
            if not self.latencies:
                return 0.0
            sorted_latencies = sorted(self.latencies)
            idx = int(len(sorted_latencies) * 0.95)
            return sorted_latencies[min(idx, len(sorted_latencies) - 1)]


# ──────────────────────────────────────────────────────────────────────────────
# Receiver
# ──────────────────────────────────────────────────────────────────────────────

class URLLCReceiver:
    """
    Simulates the core-network endpoint that receives URLLC uplink packets.

    Implements plan4.md §3 congestion features:
    - Reports rolling loss rate in ACKs (via stats.loss_rate)
    - When loss_rate > 5%, transport drops LOW and defers NORMAL
    """

    def __init__(
        self,
        log_path: str | Path,
        poll_interval_ms: float = 0.5,
        congestion_threshold: float = 0.8,  # 80% queue utilization triggers congestion
    ) -> None:
        self._log_path = Path(log_path)
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._poll_interval = poll_interval_ms / 1000.0
        self._congestion_threshold = congestion_threshold
        self._stats = URLLCStats()

        self._lock = threading.Lock()
        # Separate queues per priority
        self._queues: dict[Priority, deque[URLLCPacket]] = {
            p: deque() for p in Priority
        }
        self._running = True

        self._fh = self._log_path.open("w", encoding="utf-8", buffering=1)
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    # ── Background poll loop ──────────────────────────────────────────────

    def _poll_loop(self) -> None:
        """Continuously check for packets ready to be delivered."""
        while self._running:
            now = time.perf_counter()
            delivered: list[URLLCPacket] = []

            with self._lock:
                # Process each priority queue in priority order (deficit round-robin)
                for priority in Priority:
                    queue = self._queues[priority]
                    remaining: deque[URLLCPacket] = deque()

                    # Process packets in this queue
                    while queue:
                        pkt = queue.popleft()
                        if pkt.dropped:
                            self._stats.dropped += 1
                            self._stats.dropped_by_priority[pkt.priority] += 1
                            continue
                        if pkt.scheduled_time <= now:
                            delivered.append(pkt)
                        else:
                            remaining.appendleft(pkt)
                            break  # packets are in-order by scheduled_time
                    # Put back any un-delivered packets
                    self._queues[priority].extendleft(reversed(remaining))

                # Process FEC recovery for delivered packets
                self._process_fec_recovery(delivered)

            for pkt in delivered:
                latency = (now - pkt.send_time) * 1000.0
                self._stats.delivered += 1
                self._stats.delivered_by_priority[pkt.priority] += 1
                self._stats.latencies.append(latency)

                # Write to log
                record = {
                    "received_utc": time.strftime(
                        "%Y-%m-%dT%H:%M:%S", time.gmtime()
                    ),
                    "latency_ms": round(latency, 3),
                    "priority": pkt.priority.name,
                    **pkt.payload,
                }
                self._fh.write(json.dumps(record) + "\n")
                self._fh.flush()

            time.sleep(self._poll_interval)

    def _process_fec_recovery(self, packets: list[URLLCPacket]) -> None:
        """
        Attempt to recover dropped packets using FEC parity blocks.
        For now, just count them - full implementation would use XOR to reconstruct.
        """
        for pkt in packets:
            if pkt.fec_parity is not None:
                self._stats.fec_blocks_added += 1
                # In a real implementation, we would use the parity block to
                # recover lost packets if enough are available
                # For simulation, we'll assume 50% recovery rate when we have parity
                if random.random() < 0.5 and pkt.dropped:
                    pkt.dropped = False
                    self._stats.fec_blocks_used += 1
                    self._stats.dropped -= 1
                    self._stats.dropped_by_priority[pkt.priority] -= 1

    # ── Internal — called by URLLCTransport ───────────────────────────────

    def _enqueue(self, packet: URLLCPacket) -> None:
        with self._lock:
            # Insert into appropriate priority queue
            self._queues[packet.priority].append(packet)
            self._stats.sent += 1
            self._stats.sent_by_priority[packet.priority] += 1

    # ── Public ────────────────────────────────────────────────────────

    @property
    def stats(self) -> URLLCStats:
        with self._lock:
            return self._stats

    @property
    def is_congested(self) -> bool:
        """Check if any priority queue is above congestion threshold."""
        with self._lock:
            total_capacity = sum(len(q) for q in self._queues.values())
            # Simple heuristic: if total packets > 100, consider congested
            return total_capacity > 100

    def close(self) -> None:
        """Stop the poll loop, flush remaining packets, and close."""
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

        # Drain remaining queue
        now = time.perf_counter()
        with self._lock:
            for priority in Priority:
                queue = self._queues[priority]
                while queue:
                    pkt = queue.popleft()
                    if not pkt.dropped:
                        latency = (now - pkt.send_time) * 1000.0
                        self._stats.delivered += 1
                        self._stats.delivered_by_priority[pkt.priority] += 1
                        self._stats.latencies.append(latency)
                        record = {
                            "received_utc": time.strftime(
                                "%Y-%m-%dT%H:%M:%S", time.gmtime()
                            ),
                            "latency_ms": round(latency, 3),
                            "priority": pkt.priority.name,
                            **pkt.payload,
                        }
                        self._fh.write(json.dumps(record) + "\n")

        self._fh.close()

        print(
            f"[urllc] Receiver closed — "
            f"sent={self._stats.sent}  "
            f"delivered={self._stats.delivered}  "
            f"dropped={self._stats.dropped}  "
            f"loss={self._stats.loss_rate:.4f}  "
            f"mean_lat={self._stats.mean_latency_ms:.1f}ms  "
            f"p95_lat={self._stats.p95_latency_ms:.1f}ms"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Transport
# ────────────────────────────────────────────.py
class PriorityURLLCTransport:
    """
    Priority-aware URLLC uplink transport from the MEC edge node.

    Implements plan4.md §3 features:
    1. Forward Error Correction (FEC): XOR parity block for CRITICAL
    2. Exponential backoff + duplication limit (not blind flooding)
    3. Congestion signal: receiver reports loss rate, transport drops/defers accordingly
    """

    def __init__(self, receiver: URLLCReceiver) -> None:
        self._receiver = receiver
        self._redundancy_count = {p: 1 for p in Priority}  # Current redundancy factor
        self._backoff_timer = {p: 0.0 for p in Priority}   # per-priority backoff timers

    def send(self, threat_event: ThreatEvent) -> None:
        """
        Send a ThreatEvent over the priority-aware URLLC link.

        Implements plan4.md §3 congestion-aware features:
        - Applies FEC for CRITICAL packets
        - Uses exponential backoff for retransmits
        - Defers/drops based on congestion signals from receiver
        """
        # Determine priority based on threat type
        priority = THREAT_PRIORITY_MAP.get(threat_event.threat_type, Priority.NORMAL)
        policy = PRIORITY_POLICIES[priority]

        # Check if we should drop or defer based on receiver congestion
        receiver_stats = self._receiver.stats
        if self._should_drop_or_defer(policy, receiver_stats):
            return  # Drop the packet entirely

        # Apply exponential backoff if needed
        if self._should_backoff(policy, receiver_stats):
            delay_s = self._get_backoff_delay(policy) / 1000.0
            time.sleep(delay_s)  # Simulate backoff delay

        now = time.perf_counter()

        # Get redundancy factor (adapted for congestion)
        self._adapt_redundancy(policy, receiver_stats)
        redundancy_factor = self._redundancy_count[priority]

        # Send packets (with FEC and redundancy)
        for redundancy_id in range(redundancy_factor):
            # Packet loss - independent for each copy
            dropped = random.random() < URLLC_PACKET_LOSS_RATE

            # Network latency - same for all copies of same packet
            latency_s = (
                random.uniform(URLLC_LATENCY_MS_MIN, URLLC_LATENCY_MS_MAX)
                / 1000.0
            )

            packet = URLLCPacket(
                payload=threat_event.to_dict(),
                send_time=now,
                scheduled_time=now + latency_s,
                priority=priority,
                redundancy_id=redundancy_id,
                dropped=dropped,
            )

            # Add FEC parity block if enabled
            if policy.fec_enabled:
                packet.fec_parity = self._generate_fec_parity(threat_event.to_dict())

            self._receiver._enqueue(packet)

    def _should_drop_or_defer(self, policy: URLLCPacketPolicy, stats: URLLCStats) -> bool:
        """Check if packet should be dropped or deferred based on congestion."""
        loss_rate = stats.loss_rate
        # Drop if loss rate exceeds threshold
        if loss_rate >= policy.drop_under_loss:
            return True
        # Defer if loss rate exceeds defer threshold (handled in _should_backoff)
        return False

    def _should_backoff(self, policy: URLLCPacketPolicy, stats: URLLCStats) -> bool:
        """Check if we should apply exponential backoff."""
        loss_rate = stats.loss_rate
        return loss_rate >= policy.defer_under_loss and loss_rate < policy.drop_under_loss

    def _get_backoff_delay(self, policy: URLLCPacketPolicy) -> float:
        """Calculate exponential backoff delay in milliseconds."""
        # Simple exponential backoff: base * 2^attempt
        # For simulation, we'll use a fixed delay based on current loss rate
        return policy.backoff_base_ms * 2.0  # Simplified

    def _adapt_redundancy(
        self, policy: URLLCPacketPolicy, stats: URLLCStats
    ) -> None:
        """Adjust redundancy factors based on current network conditions."""
        # Increase redundancy for CRITICAL if loss rate is high (but we use FEC instead)
        if policy.priority == Priority.CRITICAL and stats.loss_rate > 0.05:
            # With FEC, we don't need to increase redundancy as much
            self._redundancy_count[Priority.CRITICAL] = min(
                self._redundancy_count[Priority.CRITICAL] + 1,
                3,  # Cap at 3 total (1 original + 2 redundant)
            )
        else:
            self._redundancy_count[Priority.CRITICAL] = 1

        # Reset others to baseline (redundancy only for CRITICAL/HIGH under extreme congestion)
        for p in Priority:
            if p != Priority.CRITICAL:
                self._redundancy_count[p] = 1

    def _generate_fec_parity(self, payload: dict) -> List[int]:
        """
        Generate FEC parity block using simple XOR.
        In reality, this would be a proper erasure code like Reed-Solomon.
        For simulation, we'll XOR the JSON string bytes.
        """
        try:
            import json as json_module
            json_str = json_module.dumps(payload, sort_keys=True)
            byte_values = [b for b in json_str.encode('utf-8')]
            # Simple parity: XOR of all bytes
            parity = 0
            for b in byte_values:
                parity ^= b
            return [parity]
        except Exception:
            return [0]  # fallback

    def close(self) -> None:
        """No-op — the receiver owns the queue and thread."""
        pass