"""Low-latency threaded live camera / RTSP / video reader for IoT edge deployment.

Uses a latest-frame overwrite slot so slow consumer frames never build up an
unbounded latency queue on resource-constrained ARM / SBC hardware, while
providing monotonic timestamps, bounded ``dt`` and optional input downscaling with
exact coordinate scale factors back to native resolution.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time

import numpy as np

__all__ = ["LiveFrame", "LatestFrameCapture", "downscale_frame"]


@dataclass(frozen=True)
class LiveFrame:
    """Timestamped frame ready for real-time tracking."""

    frame: np.ndarray
    timestamp: float
    dt: float
    frame_index: int
    scale_x: float = 1.0  # native_w / frame_w
    scale_y: float = 1.0  # native_h / frame_h
    dropped: int = 0


def downscale_frame(
    frame: np.ndarray, max_width: int = 0
) -> tuple[np.ndarray, float, float]:
    """Resize only when ``0 < max_width < frame width``.

    Each resized dimension is at least 32 pixels. This can exceed the requested
    width or change the aspect ratio of a small frame.
    Returns ``(resized, scale_x, scale_y)`` where multiplying tracked boxes by
    ``(scale_x, scale_y)`` maps back to original sensor pixel coordinates.
    """
    h, w = frame.shape[:2]
    if max_width <= 0 or w <= max_width:
        return frame, 1.0, 1.0
    ratio = float(max_width) / float(w)
    new_w = max(32, int(round(w * ratio)))
    new_h = max(32, int(round(h * ratio)))
    try:
        import cv2

        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    except Exception:
        ys = np.linspace(0, h - 1, num=new_h).astype(np.intp)
        xs = np.linspace(0, w - 1, num=new_w).astype(np.intp)
        resized = np.ascontiguousarray(frame[ys[:, None], xs[None, :]])
    return resized, float(w) / float(new_w), float(h) / float(new_h)


def _is_live_source(source: int | str) -> bool:
    return (isinstance(source, int) or source.isdigit() or source.startswith("/dev/video")
            or source.lower().startswith(("rtsp://", "rtmp://", "http://", "https://")))


class LatestFrameCapture:
    """Threaded live capture (webcam index, V4L2 path, RTSP URL, or file) with frame dropping.

    For live sources (``realtime=True``), a background reader thread continuously
    drains the camera/RTSP buffer and overwrites a single latest-frame slot so
    glass-to-track latency never drifts upward when compute spikes.
    """

    def __init__(
        self,
        source: int | str,
        max_width: int = 0,
        realtime: bool = True,
        nominal_fps: float = 30.0,
    ):
        import cv2

        self.source = int(source) if (isinstance(source, str) and source.isdigit()) else source
        self.max_width = int(max_width)
        self.realtime = bool(realtime)
        self.nominal_dt = 1.0 / max(float(nominal_fps), 1.0)

        self._live = _is_live_source(self.source)
        self._cap = None
        try:
            self._cap = cv2.VideoCapture(self.source)
            if not self._cap.isOpened():
                raise RuntimeError("Capture did not open")
            if self.realtime:
                self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            # Native error messages can include the complete camera URL.
            if self._cap is not None:
                self._release()
            raise RuntimeError("Failed to open video or camera source") from None

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest: tuple[np.ndarray, float, int] | None = None
        self._seq = 0
        self._dropped_total = 0
        self._stopped = False
        self._eof = False
        self._error: str | None = None
        self._last_ts: float | None = None
        self._thread: threading.Thread | None = None

        if self.realtime:
            self._thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._thread.start()

    def _release(self) -> None:
        try:
            self._cap.release()
        except Exception:
            raise RuntimeError("Failed to close video source") from None

    def _read_frame(self) -> np.ndarray | None:
        try:
            ok, frame = self._cap.read()
        except Exception:
            raise RuntimeError("Failed to read video frame") from None
        if ok and frame is not None:
            return frame
        if self._live:
            raise RuntimeError("Failed to read live video frame")
        return None

    def _reader_loop(self) -> None:
        error = None
        try:
            while not self._stopped:
                frame = self._read_frame()
                if frame is None:
                    break
                ts = time.monotonic()
                with self._cond:
                    if self._latest is not None:
                        self._dropped_total += 1
                    self._seq += 1
                    self._latest = (frame, ts, self._seq)
                    self._cond.notify_all()
        except RuntimeError as exc:
            error = str(exc)
        finally:
            # Never release the capture from another thread during a blocking read.
            try:
                self._release()
            except RuntimeError as exc:
                error = error or str(exc)
            with self._cond:
                self._error = error
                self._eof = True
                self._cond.notify_all()

    def read(self, timeout_s: float = 2.0) -> LiveFrame | None:
        """Return a frame, or None at file end or after close.

        A threaded wait can raise TimeoutError. Call read again to retry.
        Read failures raise RuntimeError. The first interval is nominal; later
        threaded intervals are limited to 0.001 to 1 second.
        """
        if self._stopped:
            return None
        if not self.realtime:
            frame = self._read_frame()
            if frame is None:
                return None
            self._seq += 1
            resized, sx, sy = downscale_frame(frame, self.max_width)
            return LiveFrame(
                frame=resized,
                timestamp=self._seq * self.nominal_dt,
                dt=self.nominal_dt,
                frame_index=self._seq - 1,
                scale_x=sx,
                scale_y=sy,
                dropped=0,
            )

        with self._cond:
            ready = self._cond.wait_for(
                lambda: self._latest is not None or self._eof or self._stopped, timeout=timeout_s
            )
            if not ready:
                raise TimeoutError("Timed out waiting for a video frame")
            if self._stopped:
                return None
            if self._latest is None:
                if self._error:
                    raise RuntimeError(self._error)
                return None
            frame, ts, seq = self._latest
            dropped = self._dropped_total
            self._latest = None
            self._dropped_total = 0

        if self._last_ts is None:
            dt = self.nominal_dt
        else:
            dt = float(np.clip(ts - self._last_ts, 1e-3, 1.0))
        self._last_ts = ts
        resized, sx, sy = downscale_frame(frame, self.max_width)
        return LiveFrame(
            frame=resized,
            timestamp=ts,
            dt=dt,
            frame_index=seq - 1,
            scale_x=sx,
            scale_y=sy,
            dropped=dropped,
        )

    def close(self) -> None:
        with self._cond:
            if self._stopped:
                return
            self._stopped = True
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        else:
            self._release()

    def __enter__(self) -> "LatestFrameCapture":
        return self

    def __exit__(self, *args) -> None:
        self.close()
