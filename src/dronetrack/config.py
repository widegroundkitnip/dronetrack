"""Typed, immutable configuration for the tracking engine."""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "GateConfig",
    "MotionConfig",
    "TemplateConfig",
    "ScaleConfig",
    "GMCConfig",
    "ReacquireConfig",
    "MatcherConfig",
    "DetectorConfig",
    "IRSTConfig",
    "TBDConfig",
    "TrackerConfig",
]


@dataclass(frozen=True)
class GateConfig:
    """Acceptance gate thresholds."""

    min_score_template: float = 0.30
    min_score_motion: float = 0.15
    min_score_contrast: float = 0.30
    max_score: float = 1.01
    min_variance: float = 4.0
    min_gradient: float = 0.35
    min_sharpness: float = 0.02
    brightness_tolerance: float = 12.0
    min_psr: float = 6.0
    min_psr_weak: float = 5.2
    strong_score: float = 0.75
    min_signed_contrast: float = 6.0
    min_refine_score: float = 0.45
    min_non_template_edge_sim: float = 0.35
    strict_non_template: bool = True


@dataclass(frozen=True)
class MotionConfig:
    """Motion estimation and gating parameters."""

    mode: str = "imm"  # "imm" or "ema"
    tau: float = 0.1
    sigma_a_cruise: float = 40.0
    sigma_a_maneuver: float = 2000.0
    maneuver_tau: float = 0.15
    init_vel_std: float = 250.0
    sigma_det: float = 2.5
    sigma_match_base: float = 5.0
    gate_chi2: float = 16.0
    gate_floor_px: float = 12.0
    use_oru: bool = True
    use_ocm: bool = True
    coast_vel_decay_tau: float = 0.25
    gravity_px_s2: float = 0.0
    speed_gate_scale: float = 0.0


@dataclass(frozen=True)
class TemplateConfig:
    """Template representation, spatial weighting, and adaptation."""

    weighted_ncc: bool = True
    pad_px: int = 16
    bg_min_weight: float = 0.05
    min_size: int = 16
    max_size: int = 128
    enable_adaptation: bool = True
    learn_rate_dyn: float = 0.10
    learn_rate_det: float = 0.25
    learn_rate_anc: float = 0.08
    learn_min_psr: float = 7.0
    backtrack_frames: int = 3
    backtrack_min_corr: float = 0.55
    anchor_min_corr: float = 0.45
    anchor_blend: float = 0.25
    anchor_update_min_conf: float = 0.45


@dataclass(frozen=True)
class ScaleConfig:
    """Target scale estimation parameters."""

    enabled: bool = True
    method: str = "fdsst"  # "fdsst" or "extent"
    num_scales: int = 17
    scale_step: float = 1.03
    sigma_scale: float = 1.25
    reg_lambda: float = 0.01
    learn_rate: float = 0.025
    min_psr: float = 3.5
    max_step_ratio: float = 1.06
    alpha: float = 0.30
    holdoff: int = 3
    min_size: int = 8
    max_size: int = 320


@dataclass(frozen=True)
class GMCConfig:
    """Global motion compensation (tiered homography or pure-NumPy FFT phase correlation)."""

    enabled: bool = True
    method: str = "fft"  # "fft" (pure NumPy) or "homography" (PyrLK+RANSAC with FFT fallback)
    downsample: int = 4
    min_peak_ratio: float = 3.5
    min_shift_px: float = 0.75
    max_shift_px: float = 240.0
    min_frame_std: float = 3.0
    max_corners: int = 160
    fb_max_px: float = 1.0
    ransac_thresh_px: float = 2.0


@dataclass(frozen=True)
class ReacquireConfig:
    """Miss handling, coasting, and global re-acquisition."""

    coast_frames: int = 3
    max_misses: int = 30
    confirm_frames: int = 2
    min_score: float = 0.55
    step_floor: float = 0.20
    wide_arbiter: bool = True
    wide_arbiter_score: float = 0.90
    wide_arbiter_margin: float = 0.10
    global_reacquire: bool = True
    coarse_downsample: int = 4
    coarse_scales: tuple[float, ...] = (0.75, 1.0, 1.25)
    motion_saliency_topk: int = 6
    coarse_topk: int = 4
    grid_stride: int = 160
    grid_radius: int = 96


@dataclass(frozen=True)
class MatcherConfig:
    """Appearance matcher backend selection and ViTTrack ONNX parameters."""

    kind: str = "ncc"  # "ncc" (pure NumPy) or "vit" (ViTTrack ONNX)
    model_path: str | None = None
    device: str = "cpu"  # "cpu", "cuda", or "auto"
    template_factor: float = 2.0
    search_factor: float = 4.0
    min_search_crop: float = 64.0
    accept_score: float = 0.44
    weak_score: float = 0.26
    reacquire_score: float = 0.54
    size_blend: float = 0.25
    use_hanning: bool = True


@dataclass(frozen=True)
class DetectorConfig:
    """Optional object detector integration."""

    enabled: bool = False
    weights: str | None = None
    imgsz: int = 640
    conf: float = 0.25
    conf_track: float = 0.15
    classes: tuple[int, ...] | None = None
    device: str = "auto"
    detect_every: int = 3
    topk: int = 5
    tiles: int = 1
    tile_overlap: float = 0.2
    jump_ratio: float = 0.55
    box_blend: float = 0.25
    bridge_max_px: float = 10.0
    bridge_stale_intervals: int = 6
    grayscale: bool = False
    temporal: bool = False
    temporal_lag_far: int = 4
    temporal_lag_near: int = 1
    use_kalman_bridge: bool = True


@dataclass(frozen=True)
class IRSTConfig:
    """Zero-ML Infrared Small Target (IRST) point-target & rocket-plume detector config."""

    scales: tuple[int, ...] = (1, 2, 4)
    polarity: str = "bright"  # "bright", "dark", or "both"
    snr_thresh: float = 4.5
    noise_floor: float = 3.0
    plume_blend: float = 0.15
    temporal_weight: float = 0.25
    nms_radius: int = 12
    border_px: int = 6
    topk: int = 20


@dataclass(frozen=True)
class TBDConfig:
    """ByteTrack 2-stage association, calibrated Wald SPRT, and Track-Before-Detect parameters."""

    high_conf: float = 0.35
    low_conf: float = 0.12
    confirm_frames: int = 5
    confirm_min_hits: int = 4
    confirm_score_threshold: float = 1.6
    max_coast_frames: int = 15
    dormant_max_frames: int = 120
    tentative_max_misses: int = 2
    tentative_max_age: int = 7
    static_disp_min_px: float = 4.0
    static_override_conf: float = 0.72
    max_assoc_dist_factor: float = 2.8
    max_jerk_ratio: float = 4.5
    size_blend: float = 0.30
    target_classes: tuple[int, ...] = (0,)
    use_sprt: bool = True
    sprt_alert_thresh: float = 3.2
    sprt_cue_thresh: float = 1.6
    sprt_reject_thresh: float = -4.0
    sprt_corr_discount: float = 0.45
    use_spectral: bool = True
    temperature: float = 1.0
    conformal_q: float = 0.85
    plume_lead_ratio: float = 0.0


@dataclass(frozen=True)
class TrackerConfig:
    """Top-level configuration for single-target tracking."""

    color_order: str = "bgr"
    scene_guard: bool = False
    scene_ratio: float = 3.0
    scene_floor: float = 4.0
    scene_reach: float = 0.30
    scene_max_std: float = 35.0
    small_area: int = 101
    gate: GateConfig = field(default_factory=GateConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    template: TemplateConfig = field(default_factory=TemplateConfig)
    scale: ScaleConfig = field(default_factory=ScaleConfig)
    gmc: GMCConfig = field(default_factory=GMCConfig)
    reacquire: ReacquireConfig = field(default_factory=ReacquireConfig)
    matcher: MatcherConfig = field(default_factory=MatcherConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    irst: IRSTConfig = field(default_factory=IRSTConfig)
    tbd: TBDConfig = field(default_factory=TBDConfig)

    @classmethod
    def high_speed_preset(
        cls,
        *,
        color_order: str = "bgr",
        polarity: str = "bright",
        plume_lead_ratio: float = 0.35,
        gravity_px_s2: float = 0.0,
        detector_weights: str | None = "irst",
    ) -> "TrackerConfig":
        """Preset tuned for high-speed rockets, boost-phase plumes, and diving FPV targets."""
        return cls(
            color_order=color_order,
            motion=MotionConfig(
                mode="imm",
                sigma_a_cruise=150.0,
                sigma_a_maneuver=6000.0,
                maneuver_tau=0.25,
                init_vel_std=800.0,
                sigma_det=3.5,
                gate_chi2=25.0,
                gate_floor_px=18.0,
                coast_vel_decay_tau=0.60,
                gravity_px_s2=gravity_px_s2,
                speed_gate_scale=0.35,
            ),
            gmc=GMCConfig(enabled=True, max_shift_px=320.0),
            detector=DetectorConfig(
                enabled=detector_weights is not None,
                weights=detector_weights,
                detect_every=1,
                conf=0.30,
                conf_track=0.15,
            ),
            irst=IRSTConfig(
                scales=(1, 2, 4, 6),
                polarity=polarity,
                snr_thresh=4.5,
                plume_blend=0.20,
                temporal_weight=0.25,
            ),
            tbd=TBDConfig(
                high_conf=0.40,
                low_conf=0.18,
                confirm_frames=4,
                confirm_min_hits=3,
                confirm_score_threshold=1.2,
                max_assoc_dist_factor=5.0,
                max_jerk_ratio=8.0,
                use_spectral=False,
                plume_lead_ratio=plume_lead_ratio,
            ),
        )
