"""Core data types shared across the tracking pipeline."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["State", "Candidate", "Detection", "Result"]


class State:
    """Per-frame tracking state."""

    TRACKING = "tracking"
    PREDICTED = "predicted"
    UNAVAILABLE = "unavailable"
    LOST = "lost"


@dataclass(frozen=True)
class Candidate:
    """Localized target hypothesis from a matcher or proposal stage."""

    kind: str
    cx: float
    cy: float
    score: float
    sharpness: float
    ambiguous: bool = False
    w: int = 0
    h: int = 0
    psr: float | None = None


@dataclass(frozen=True)
class Detection:
    """Object detector proposal in frame coordinates."""

    cx: float
    cy: float
    w: float
    h: float
    confidence: float
    class_id: int = 0
    class_probs: tuple[float, ...] | None = None


@dataclass(frozen=True)
class Result:
    """Per-frame tracker output."""

    cx: float
    cy: float
    w: float
    h: float
    state: str
    confidence: float
    quality: float
    has_position: bool = True
    w_measured: bool = False
    target_id: int = 0
    suppressed: bool = False
    suppressed_by: int = -1
    sig: float | None = None
    psr: float | None = None
    cam_shift: tuple[float, float] = (0.0, 0.0)
    class_id: int = 0
    class_probs: tuple[float, ...] | None = None
    conformal_set: tuple[int, ...] | None = None
    sensor_health: str = "healthy"
    covariance_xy: tuple[float, float, float, float] | None = None
    llr: float = 0.0
    wingbeat_score: float = 0.0
    freeze_source: str | None = None

    @property
    def lost(self) -> bool:
        return self.state in (State.LOST, State.UNAVAILABLE)

    @property
    def prediction_only(self) -> bool:
        return self.state == State.PREDICTED

    def box(self) -> tuple[float, float, float, float]:
        """Return (x, y, w, h) top-left bounding box."""
        return (self.cx - self.w / 2.0, self.cy - self.h / 2.0, self.w, self.h)
