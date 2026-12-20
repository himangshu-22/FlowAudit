"""Experimental drift monitor adapted from the previous project."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from river.drift import ADWIN


@dataclass
class AdaptiveConfig:
    """Conservative adaptation settings; tune only with held-out experiments."""

    adwin_delta: float = 0.002
    candidate_min: int = 1000  # fresh observations per confirmation period
    stability_window: int = 500
    stability_tolerance: float = 0.05
    min_flows_between_updates: int = 1000
    max_step_fraction: float = 0.02
    max_total_deviation_fraction: float = 0.10
    max_alert_fraction: float = 0.35
    burst_window: int = 32
    deadband: float = 0.01


class AdaptiveDetector:
    """Experimental, unlabeled adaptation. Assumes a representative clean startup.
    Compare robust centers of full windows, avoiding truncation at the alert cutoff.
    Fresh evidence and burst vetoes mitigate contamination but cannot verify benignity.
    """

    def __init__(self, base_threshold: float, config: AdaptiveConfig | None = None):
        if not np.isfinite(base_threshold) or base_threshold <= 0:
            raise ValueError("Base threshold must be a positive finite number.")
        self.base_threshold = float(base_threshold)
        self.threshold = float(base_threshold)
        self.config = config or AdaptiveConfig()
        self.adwin = ADWIN(delta=self.config.adwin_delta)
        cfg = self.config
        self.candidates = deque(maxlen=max(cfg.candidate_min, 2 * cfg.stability_window))
        self.alerts = deque(maxlen=cfg.burst_window)
        self.reference = None
        self.pending = False
        self.flows_since_update = 0
        self.drift_events = self.threshold_updates = 0
        self.last_drift = self.last_update = False

    def step(self, score: float) -> tuple[int, float, bool, bool]:
        if not np.isfinite(score):
            raise ValueError("Anomaly score must be finite.")
        cfg = self.config
        base = self.base_threshold
        flagged = int(score > self.threshold)
        self.last_update = False
        self.flows_since_update += 1
        self.alerts.append(score > base)
        self.adwin.update(float(score))
        self.last_drift = bool(self.adwin.drift_detected)
        if self.last_drift:
            self.drift_events += 1
            self.candidates.clear()
            self.pending = self.reference is not None

        # A burst veto cancels pending adaptation, even between drift signals.
        if (
            len(self.alerts) == cfg.burst_window
            and sum(self.alerts) >= 0.75 * cfg.burst_window
        ):
            self.pending = False
            self.candidates.clear()
        elif not self.last_drift and (self.pending or self.reference is None):
            self.candidates.append(float(score))
            if len(self.candidates) == self.candidates.maxlen:
                self._confirm()
        return flagged, self.threshold, self.last_drift, self.last_update

    def _confirm(self):
        cfg = self.config
        base = self.base_threshold
        values = np.asarray(self.candidates)
        self.pending = False
        self.candidates.clear()
        halves = np.array_split(values, 2)
        if any(np.mean(h > base) > cfg.max_alert_fraction for h in halves):
            return
        a, b = map(np.median, halves)
        if abs(a - b) > cfg.stability_tolerance * base:
            return
        if self.reference is None:
            self.reference = float(np.median(values))
            return
        if self.flows_since_update < cfg.min_flows_between_updates:
            return
        # Require both halves to support the same direction of change.
        offsets = np.array([a, b]) - self.reference
        errors = base + offsets - self.threshold
        if errors.prod() <= 0 or min(abs(errors)) < cfg.deadband * base:
            return
        limit = cfg.max_step_fraction * base
        bound = cfg.max_total_deviation_fraction * base
        move = np.clip(errors.mean(), -limit, limit)
        updated = float(np.clip(self.threshold + move, base - bound, base + bound))
        if not np.isclose(updated, self.threshold):
            self.threshold = updated
            self.threshold_updates += 1
            self.last_update = True
            self.flows_since_update = 0

    def run(
        self, scores: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        predictions, thresholds, drifts, updates = [], [], [], []
        for score in scores:
            pred, threshold, drift, update = self.step(float(score))
            predictions.append(pred)
            thresholds.append(threshold)
            drifts.append(int(drift))
            updates.append(int(update))
        return (
            np.asarray(predictions, dtype=int),
            np.asarray(thresholds, dtype=float),
            np.asarray(drifts, dtype=int),
            np.asarray(updates, dtype=int),
        )
