import time
from typing import Tuple, Optional
from src.config import (
    TARGET_PROCESSING_FPS,
    IDLE_PROCESSING_FPS,
    IDLE_TRANSITION_TIME,
    ACTIVE_TRANSITION_FRAMES,
)

# =============================================================================
# COORDINATE MAPPING
# =============================================================================


class CoordinateMapper:
    """Maps camera coordinates to screen coordinates with frame reduction."""

    def __init__(
        self,
        camera_width: int,
        camera_height: int,
        screen_width: int,
        screen_height: int,
        border_fraction: float = 0.2,
    ):
        self.cam_w = camera_width
        self.cam_h = camera_height
        self.screen_w = screen_width
        self.screen_h = screen_height
        self.border = border_fraction

        self.x_min = border_fraction
        self.x_max = 1.0 - border_fraction
        self.y_min = border_fraction
        self.y_max = 1.0 - border_fraction

        self.active_width = self.x_max - self.x_min
        self.active_height = self.y_max - self.y_min

    def map(self, norm_x: float, norm_y: float) -> Tuple[int, int]:
        """Map normalized camera coordinates to screen coordinates."""
        x = max(self.x_min, min(self.x_max, norm_x))
        y = max(self.y_min, min(self.y_max, norm_y))

        screen_x = ((x - self.x_min) / self.active_width) * self.screen_w
        screen_y = ((y - self.y_min) / self.active_height) * self.screen_h

        screen_x = max(0, min(self.screen_w - 1, int(screen_x)))
        screen_y = max(0, min(self.screen_h - 1, int(screen_y)))

        return (screen_x, screen_y)

    def get_active_region_pixels(self) -> Tuple[int, int, int, int]:
        """Get active region bounds in camera pixel coordinates."""
        return (
            int(self.x_min * self.cam_w),
            int(self.y_min * self.cam_h),
            int(self.x_max * self.cam_w),
            int(self.y_max * self.cam_h),
        )


def get_screen_size() -> Tuple[int, int]:
    """Get the primary screen resolution on macOS."""
    try:
        from AppKit import NSScreen

        main_screen = NSScreen.mainScreen()
        frame = main_screen.frame()
        return (int(frame.size.width), int(frame.size.height))
    except ImportError:
        print("Warning: AppKit not available, using fallback screen size")
        return (1920, 1080)


# =============================================================================
# PERFORMANCE MANAGEMENT (Adaptive Throttling)
# =============================================================================


class AdaptiveThrottler:
    """Manages adaptive frame processing based on hand presence."""

    def __init__(
        self,
        target_fps: float = TARGET_PROCESSING_FPS,
        idle_fps: float = IDLE_PROCESSING_FPS,
        idle_transition_time: float = IDLE_TRANSITION_TIME,
        active_transition_frames: int = ACTIVE_TRANSITION_FRAMES,
    ):
        self.target_fps = target_fps
        self.idle_fps = idle_fps
        self.idle_transition_time = idle_transition_time
        self.active_transition_frames = active_transition_frames

        # State
        self._is_idle = False
        self._last_hand_time: float = time.time()
        self._consecutive_hand_frames: int = 0
        self._last_process_time: float = 0.0
        self._frame_count: int = 0

    @property
    def is_idle(self) -> bool:
        """Whether currently in low-power idle mode."""
        return self._is_idle

    @property
    def current_target_fps(self) -> float:
        """Current target FPS based on idle state."""
        return self.idle_fps if self._is_idle else self.target_fps

    @property
    def current_frame_time(self) -> float:
        """Target time between processed frames."""
        return 1.0 / self.current_target_fps

    def should_process_frame(self, current_time: float) -> bool:
        """Determine if this frame should be processed by MediaPipe."""
        self._frame_count += 1

        elapsed = current_time - self._last_process_time
        if elapsed >= self.current_frame_time:
            self._last_process_time = current_time
            return True

        return False

    def update_hand_state(self, hand_detected: bool, current_time: float):
        """Update idle/active state based on hand detection."""
        if hand_detected:
            self._last_hand_time = current_time
            self._consecutive_hand_frames += 1

            # Check for idle → active transition
            if (
                self._is_idle
                and self._consecutive_hand_frames >= self.active_transition_frames
            ):
                self._is_idle = False
        else:
            self._consecutive_hand_frames = 0

            # Check for active → idle transition
            if not self._is_idle:
                time_since_hand = current_time - self._last_hand_time
                if time_since_hand >= self.idle_transition_time:
                    self._is_idle = True

    def get_sleep_time(self, process_duration: float) -> float:
        """Calculate how long to sleep to maintain target FPS."""
        target_time = self.current_frame_time
        remaining = target_time - process_duration

        # Leave some margin for timing jitter
        return max(0.0, remaining - 0.002)


class PerformanceMonitor:
    """Tracks and reports performance metrics for diagnostics."""

    def __init__(self, window_seconds: float = 2.0):
        self.window_seconds = window_seconds

        # Timing
        self._frame_start: float = 0.0
        self._window_start: float = time.time()

        # Counters
        self._frames_total: int = 0
        self._frames_processed: int = 0
        self._total_latency: float = 0.0

        # Cached stats
        self._fps: float = 0.0
        self._processing_fps: float = 0.0
        self._avg_latency_ms: float = 0.0
        self._skip_ratio: float = 0.0

    def frame_start(self):
        self._frame_start = time.time()

    def frame_end(self, was_processed: bool, process_time: Optional[float] = None):
        current_time = time.time()

        self._frames_total += 1
        if was_processed:
            self._frames_processed += 1
            if process_time is not None:
                self._total_latency += process_time
            else:
                self._total_latency += current_time - self._frame_start

        # Check if window has elapsed
        elapsed = current_time - self._window_start
        if elapsed >= self.window_seconds:
            self._update_stats(elapsed)
            self._reset_window(current_time)

    def _update_stats(self, elapsed: float):
        if elapsed > 0:
            self._fps = self._frames_total / elapsed
            self._processing_fps = self._frames_processed / elapsed

        if self._frames_processed > 0:
            self._avg_latency_ms = (self._total_latency / self._frames_processed) * 1000

        if self._frames_total > 0:
            self._skip_ratio = 1.0 - (self._frames_processed / self._frames_total)

    def _reset_window(self, current_time: float):
        self._window_start = current_time
        self._frames_total = 0
        self._frames_processed = 0
        self._total_latency = 0.0

    def get_stats(self) -> dict:
        return {
            "fps": self._fps,
            "processing_fps": self._processing_fps,
            "avg_latency_ms": self._avg_latency_ms,
            "skip_ratio": self._skip_ratio,
        }
