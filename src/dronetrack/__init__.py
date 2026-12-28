"""dronetrack: camera-agnostic drone tracking engine in pure NumPy."""

from .calibration import ConformalCalibrator, expected_calibration_error
from .config import (
    DetectorConfig,
    GMCConfig,
    GateConfig,
    IRSTConfig,
    MatcherConfig,
    MotionConfig,
    ReacquireConfig,
    ScaleConfig,
    TBDConfig,
    TemplateConfig,
    TrackerConfig,
)
from .fusion import (
    Cartesian3DTrackFilter,
    MSCBearingFilter,
    TriangulationResult,
    covariance_intersection,
    lrf_range_gate,
    triangulate_bearings,
)
from .geometry import (
    CameraIntrinsics,
    LOSMeasurement,
    PlatformPose,
    ZoomIntrinsicsLUT,
    deskew_rolling_shutter,
    eo_to_ir_homography,
    los_rates_inertial,
    pixel_to_los,
    rodrigues,
    rotation_homography,
)
from .gmc import CameraTransform, GlobalMotionEstimator, estimate_camera_shift
from .health import HealthStatus, SensorHealthMonitor, SensorHealthReport, normalize_radiometric
from .irst import IRSTDetector, mpcm_snr_map, plume_leading_edge
from .live import LatestFrameCapture, LiveFrame, downscale_frame
from .multi import MultiTracker
from .onnx_detector import ONNXDetector, decode_yolo_output, letterbox_image
from .spectral import MicroMotionAnalyzer, SpectralFeatures
from .tbd import (
    ByteTrackTBD,
    ManagedTrack,
    TrackLifecycle,
    linear_sum_assignment,
    normalized_wasserstein_distance,
)
from .temporal import TemporalFrameBuffer, build_temporal_triplet, warp_homography, warp_shift
from .tracker import Tracker
from .types import Candidate, Detection, Result, State
from .vit_matcher import ViTMatch, ViTTrackMatcher

__all__ = [
    "Tracker",
    "MultiTracker",
    "ByteTrackTBD",
    "ManagedTrack",
    "TrackLifecycle",
    "linear_sum_assignment",
    "normalized_wasserstein_distance",
    "TemporalFrameBuffer",
    "build_temporal_triplet",
    "warp_shift",
    "warp_homography",
    "CameraTransform",
    "GlobalMotionEstimator",
    "estimate_camera_shift",
    "HealthStatus",
    "SensorHealthReport",
    "SensorHealthMonitor",
    "normalize_radiometric",
    "IRSTConfig",
    "IRSTDetector",
    "mpcm_snr_map",
    "plume_leading_edge",
    "ONNXDetector",
    "letterbox_image",
    "decode_yolo_output",
    "LiveFrame",
    "LatestFrameCapture",
    "downscale_frame",
    "MicroMotionAnalyzer",
    "SpectralFeatures",
    "ConformalCalibrator",
    "expected_calibration_error",
    "CameraIntrinsics",
    "ZoomIntrinsicsLUT",
    "PlatformPose",
    "LOSMeasurement",
    "rodrigues",
    "rotation_homography",
    "eo_to_ir_homography",
    "pixel_to_los",
    "los_rates_inertial",
    "deskew_rolling_shutter",
    "MSCBearingFilter",
    "Cartesian3DTrackFilter",
    "TriangulationResult",
    "covariance_intersection",
    "triangulate_bearings",
    "lrf_range_gate",
    "TrackerConfig",
    "GateConfig",
    "MotionConfig",
    "TemplateConfig",
    "ScaleConfig",
    "GMCConfig",
    "ReacquireConfig",
    "MatcherConfig",
    "DetectorConfig",
    "TBDConfig",
    "ViTTrackMatcher",
    "ViTMatch",
    "State",
    "Result",
    "Candidate",
    "Detection",
]
