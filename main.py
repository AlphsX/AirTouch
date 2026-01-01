"""
AirMouse - Hand Tracking Cursor Control (Step 2: Movement + Click)
===================================================================

This module provides smooth cursor control and left-click using webcam hand 
tracking. It uses the One Euro Filter (Casiez et al., CHI 2012) for jitter 
reduction, and a finite state machine for reliable pinch-to-click detection.

Architecture:
    Webcam → MediaPipe Hand Landmarker → Landmark Processing
         ├─→ Pointer Averaging → One Euro Filter → Cursor Movement
         └─→ Pinch Detection (FSM) → Left Click

Requirements:
    - macOS with Accessibility permissions for Terminal/IDE
    - Python 3.9-3.12 (MediaPipe doesn't support 3.13 yet)
    - pip install opencv-python mediapipe pynput
    - Download hand_landmarker.task model

Usage:
    python main.py
    Press 'q' in the debug window to quit.

Author: AirMouse Team
License: MIT
"""

import os
import time
import math
from enum import Enum, auto
from typing import Optional, Tuple, List

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pynput.mouse import Controller as MouseController, Button

# =============================================================================
# CONFIGURATION
# =============================================================================

# Camera settings
CAMERA_INDEX = 0           # Default webcam
CAMERA_WIDTH = 640         # Good balance of speed vs detection quality
CAMERA_HEIGHT = 480

# MediaPipe Hand Landmarker settings (tuned for reliability)
# Model path - should be in the same directory as this script
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 
                          "hand_landmarker.task")
NUM_HANDS = 1              # Single hand for performance
MIN_DETECTION_CONFIDENCE = 0.7   # Higher than default 0.5 for reliability
MIN_PRESENCE_CONFIDENCE = 0.7    # Reduces detection flicker
MIN_TRACKING_CONFIDENCE = 0.7    # Stable tracking

# Frame reduction: ignore this percentage of camera borders
BORDER_FRACTION = 0.20     # 20% border = center 60% is active region

# Dead zone: minimum cursor movement to apply (pixels)
DEAD_ZONE_PIXELS = 3

# One Euro Filter parameters (tuned for hand tracking)
ONE_EURO_MIN_CUTOFF = 1.0
ONE_EURO_BETA = 0.007
ONE_EURO_D_CUTOFF = 1.0

# Index finger landmark indices for cursor control
INDEX_LANDMARKS = [5, 6, 7, 8]
INDEX_WEIGHTS = [0.1, 0.2, 0.3, 0.4]

# -----------------------------------------------------------------------------
# PINCH DETECTION CONFIGURATION
# -----------------------------------------------------------------------------

# Landmark indices for pinch detection
THUMB_TIP = 4              # Thumb fingertip
INDEX_TIP = 8              # Index fingertip
INDEX_MCP = 5              # Index knuckle (for hand size normalization)
WRIST = 0                  # Wrist landmark (for hand size normalization)

# Pinch thresholds (normalized by hand size)
# These are ratios relative to the distance from wrist to index MCP.
# A typical relaxed hand has thumb-index distance ~0.3-0.5 of hand size.
# A pinch brings them to ~0.05-0.15 of hand size.
PINCH_THRESHOLD = 0.18     # Distance below this = pinching
RELEASE_THRESHOLD = 0.25   # Distance above this = released (hysteresis)

# Timing parameters (seconds)
PINCH_DEBOUNCE_TIME = 0.06    # 60ms - pinch must be stable this long before click
CURSOR_FREEZE_TIME = 0.10     # 100ms - freeze cursor after click for accuracy

# Debug visualization
SHOW_DEBUG_WINDOW = True


# =============================================================================
# PINCH STATE MACHINE
# =============================================================================

class PinchState(Enum):
    """Finite state machine states for pinch detection.
    
    State diagram:
    
        IDLE ──(hand detected)──→ HOVER
          ↑                         │
          │                         ↓ (distance < threshold)
          │                    PINCH_DOWN ──(debounce ok)──→ [CLICK!]
          │                         │                            │
          │                         ↓                            │
          │                       HOLD ←─────────────────────────┘
          │                         │
          │                         ↓ (distance > release_threshold)
          └───(hand lost)←──── RELEASE ──(complete)──→ HOVER
    
    State meanings:
    - IDLE: No hand detected or system not ready
    - HOVER: Hand detected, fingers apart, cursor moving normally
    - PINCH_DOWN: Fingers close together, waiting for debounce
    - HOLD: Click fired, fingers still pinched (ignore until release)
    - RELEASE: Fingers separating, transitioning back to hover
    """
    IDLE = auto()
    HOVER = auto()
    PINCH_DOWN = auto()
    HOLD = auto()
    RELEASE = auto()


class PinchDetector:
    """Detects pinch gestures using a finite state machine.
    
    This class handles:
    - Normalized pinch distance calculation (relative to hand size)
    - State transitions with proper debouncing
    - Single-click firing (no repeated clicks while holding)
    - Cursor freeze signaling during click
    
    The state machine ensures:
    - One click per pinch gesture
    - No accidental clicks from brief touches
    - Clean release detection with hysteresis
    """
    
    def __init__(
        self,
        pinch_threshold: float = PINCH_THRESHOLD,
        release_threshold: float = RELEASE_THRESHOLD,
        debounce_time: float = PINCH_DEBOUNCE_TIME,
        freeze_time: float = CURSOR_FREEZE_TIME
    ):
        """Initialize pinch detector.
        
        Args:
            pinch_threshold: Normalized distance below which pinch is detected
            release_threshold: Normalized distance above which release is detected
            debounce_time: Minimum time pinch must be held before click fires
            freeze_time: Time to freeze cursor after click
        """
        self.pinch_threshold = pinch_threshold
        self.release_threshold = release_threshold
        self.debounce_time = debounce_time
        self.freeze_time = freeze_time
        
        # State machine
        self._state = PinchState.IDLE
        
        # Timing
        self._pinch_start_time: Optional[float] = None
        self._click_time: Optional[float] = None
        
        # Debug info
        self._last_distance: float = 1.0
        self._last_hand_size: float = 1.0
    
    @property
    def state(self) -> PinchState:
        """Current state of the pinch detector."""
        return self._state
    
    @property
    def should_freeze_cursor(self) -> bool:
        """Whether cursor movement should be frozen (during/after click)."""
        if self._click_time is None:
            return False
        return (time.time() - self._click_time) < self.freeze_time
    
    @property
    def normalized_distance(self) -> float:
        """Last computed normalized pinch distance (for debug display)."""
        return self._last_distance
    
    def reset(self):
        """Reset state machine to IDLE (call when hand is lost)."""
        self._state = PinchState.IDLE
        self._pinch_start_time = None
        # Don't reset _click_time - let freeze complete naturally
    
    def _calculate_hand_size(self, landmarks: List) -> float:
        """Calculate hand size for normalization.
        
        Uses the distance from wrist (landmark 0) to index MCP (landmark 5).
        This distance is relatively stable regardless of finger positions.
        
        Args:
            landmarks: List of MediaPipe hand landmarks
            
        Returns:
            Hand size as Euclidean distance (normalized coordinates)
        """
        wrist = landmarks[WRIST]
        index_mcp = landmarks[INDEX_MCP]
        
        dx = index_mcp.x - wrist.x
        dy = index_mcp.y - wrist.y
        # Include z for better 3D distance (optional, can help with depth)
        dz = (index_mcp.z - wrist.z) if hasattr(wrist, 'z') else 0
        
        return math.sqrt(dx*dx + dy*dy + dz*dz)
    
    def _calculate_pinch_distance(self, landmarks: List) -> Tuple[float, float, float]:
        """Calculate normalized distance between thumb and index fingertips.
        
        Args:
            landmarks: List of MediaPipe hand landmarks
            
        Returns:
            Tuple of (normalized_distance, raw_distance, hand_size)
        """
        thumb = landmarks[THUMB_TIP]
        index = landmarks[INDEX_TIP]
        
        # Raw Euclidean distance
        dx = index.x - thumb.x
        dy = index.y - thumb.y
        dz = (index.z - thumb.z) if hasattr(thumb, 'z') else 0
        raw_distance = math.sqrt(dx*dx + dy*dy + dz*dz)
        
        # Normalize by hand size
        hand_size = self._calculate_hand_size(landmarks)
        if hand_size < 0.01:  # Prevent division by zero
            hand_size = 0.01
        
        normalized = raw_distance / hand_size
        
        self._last_distance = normalized
        self._last_hand_size = hand_size
        
        return normalized, raw_distance, hand_size
    
    def update(self, landmarks: Optional[List], current_time: float) -> bool:
        """Update state machine and detect if click should fire.
        
        This is the main update function called every frame.
        
        Args:
            landmarks: Hand landmarks from MediaPipe, or None if no hand
            current_time: Current timestamp (from time.time())
            
        Returns:
            True if a click should be fired this frame, False otherwise
        """
        should_click = False
        
        # No hand detected → IDLE
        if landmarks is None:
            if self._state != PinchState.IDLE:
                self._state = PinchState.IDLE
                self._pinch_start_time = None
            return False
        
        # Calculate pinch distance
        norm_dist, _, _ = self._calculate_pinch_distance(landmarks)
        is_pinching = norm_dist < self.pinch_threshold
        is_released = norm_dist > self.release_threshold
        
        # State machine transitions
        if self._state == PinchState.IDLE:
            # Hand detected, transition to HOVER
            self._state = PinchState.HOVER
        
        elif self._state == PinchState.HOVER:
            # Waiting for pinch
            if is_pinching:
                self._state = PinchState.PINCH_DOWN
                self._pinch_start_time = current_time
        
        elif self._state == PinchState.PINCH_DOWN:
            # Pinch detected, waiting for debounce
            if not is_pinching:
                # Released before debounce - false positive, go back to hover
                self._state = PinchState.HOVER
                self._pinch_start_time = None
            elif (current_time - self._pinch_start_time) >= self.debounce_time:
                # Debounce passed - fire click!
                should_click = True
                self._click_time = current_time
                self._state = PinchState.HOLD
        
        elif self._state == PinchState.HOLD:
            # Click already fired, waiting for release
            # Stay in HOLD until fingers separate sufficiently
            if is_released:
                self._state = PinchState.RELEASE
        
        elif self._state == PinchState.RELEASE:
            # Fingers released, transition back to hover
            # Immediate transition - RELEASE is just for clarity
            self._state = PinchState.HOVER
            self._pinch_start_time = None
        
        return should_click
    
    def get_pinch_midpoint(self, landmarks: List) -> Tuple[float, float]:
        """Get the midpoint between thumb and index tips (for debug drawing).
        
        Args:
            landmarks: Hand landmarks from MediaPipe
            
        Returns:
            Tuple of (x, y) in normalized [0, 1] coordinates
        """
        thumb = landmarks[THUMB_TIP]
        index = landmarks[INDEX_TIP]
        
        mid_x = (thumb.x + index.x) / 2
        mid_y = (thumb.y + index.y) / 2
        
        return mid_x, mid_y


# =============================================================================
# ONE EURO FILTER IMPLEMENTATION
# =============================================================================

class LowPassFilter:
    """Simple exponential low-pass filter for real-time signal smoothing.
    
    This is a first-order IIR filter: y[n] = alpha * x[n] + (1 - alpha) * y[n-1]
    """
    
    def __init__(self, alpha: float = 1.0):
        self._alpha = alpha
        self._initialized = False
        self._prev_value = 0.0
    
    def reset(self):
        """Clear filter state."""
        self._initialized = False
        self._prev_value = 0.0
    
    @property
    def alpha(self) -> float:
        return self._alpha
    
    @alpha.setter
    def alpha(self, value: float):
        self._alpha = max(0.0, min(1.0, value))
    
    def filter(self, value: float) -> float:
        """Apply low-pass filter to new value."""
        if not self._initialized:
            self._prev_value = value
            self._initialized = True
            return value
        
        result = self._alpha * value + (1.0 - self._alpha) * self._prev_value
        self._prev_value = result
        return result


class OneEuroFilter:
    """One Euro Filter for adaptive real-time noise reduction.
    
    Reference: https://cristal.univ-lille.fr/~casiez/1euro/
    """
    
    def __init__(
        self, 
        min_cutoff: float = 1.0, 
        beta: float = 0.007, 
        d_cutoff: float = 1.0
    ):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        
        self._x_filter = LowPassFilter()
        self._dx_filter = LowPassFilter()
        
        self._prev_time: Optional[float] = None
        self._prev_value: Optional[float] = None
    
    def reset(self):
        """Clear all filter state."""
        self._x_filter.reset()
        self._dx_filter.reset()
        self._prev_time = None
        self._prev_value = None
    
    @staticmethod
    def _compute_alpha(cutoff: float, dt: float) -> float:
        """Compute smoothing factor from cutoff frequency and time delta."""
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)
    
    def filter(self, value: float, timestamp: Optional[float] = None) -> float:
        """Filter a single value."""
        if timestamp is None:
            timestamp = time.time()
        
        if self._prev_time is None:
            self._prev_time = timestamp
            self._prev_value = value
            return value
        
        dt = timestamp - self._prev_time
        if dt <= 0:
            dt = 1e-6
        
        self._prev_time = timestamp
        
        dx = (value - self._prev_value) / dt if self._prev_value is not None else 0.0
        
        self._dx_filter.alpha = self._compute_alpha(self.d_cutoff, dt)
        filtered_dx = self._dx_filter.filter(dx)
        
        cutoff = self.min_cutoff + self.beta * abs(filtered_dx)
        
        self._x_filter.alpha = self._compute_alpha(cutoff, dt)
        filtered_value = self._x_filter.filter(value)
        
        self._prev_value = value
        return filtered_value


class OneEuroFilter2D:
    """Two-dimensional One Euro Filter for (x, y) coordinates."""
    
    def __init__(
        self, 
        min_cutoff: float = 1.0, 
        beta: float = 0.007, 
        d_cutoff: float = 1.0
    ):
        self._filter_x = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._filter_y = OneEuroFilter(min_cutoff, beta, d_cutoff)
    
    def reset(self):
        """Clear filter state."""
        self._filter_x.reset()
        self._filter_y.reset()
    
    def filter(
        self, 
        x: float, 
        y: float, 
        timestamp: Optional[float] = None
    ) -> Tuple[float, float]:
        """Filter 2D coordinates."""
        fx = self._filter_x.filter(x, timestamp)
        fy = self._filter_y.filter(y, timestamp)
        return (fx, fy)


# =============================================================================
# SCREEN UTILITIES
# =============================================================================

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
# HAND TRACKING (MediaPipe Tasks API)
# =============================================================================

class HandTracker:
    """MediaPipe Hand Landmarker wrapper with pointer extraction."""
    
    def __init__(self, model_path: str):
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=NUM_HANDS,
            min_hand_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=MIN_PRESENCE_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self._frame_timestamp_ms = 0
    
    def process_frame(
        self, 
        frame_rgb: np.ndarray
    ) -> Tuple[Optional[Tuple[float, float]], Optional[List]]:
        """Process a single frame and extract pointer position.
        
        Returns:
            Tuple of:
              - (x, y) in normalized [0, 1] coordinates, or None if no hand
              - List of landmarks for further processing, or None
        """
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        self._frame_timestamp_ms += 33
        
        result = self.landmarker.detect_for_video(mp_image, self._frame_timestamp_ms)
        
        if not result.hand_landmarks:
            return None, None
        
        hand_landmarks = result.hand_landmarks[0]
        
        # Compute weighted average of index finger landmarks for cursor
        x_sum = 0.0
        y_sum = 0.0
        weight_sum = 0.0
        
        for idx, weight in zip(INDEX_LANDMARKS, INDEX_WEIGHTS):
            landmark = hand_landmarks[idx]
            x_sum += landmark.x * weight
            y_sum += landmark.y * weight
            weight_sum += weight
        
        pointer_x = x_sum / weight_sum
        pointer_y = y_sum / weight_sum
        
        return (pointer_x, pointer_y), hand_landmarks
    
    def close(self):
        """Release MediaPipe resources."""
        self.landmarker.close()


def draw_landmarks_on_frame(frame: np.ndarray, landmarks: List, 
                            frame_width: int, frame_height: int):
    """Draw hand landmarks on frame for debugging."""
    connections = [
        (5, 6), (6, 7), (7, 8),
        (9, 10), (10, 11), (11, 12),
        (13, 14), (14, 15), (15, 16),
        (17, 18), (18, 19), (19, 20),
        (1, 2), (2, 3), (3, 4),
        (0, 1), (0, 5), (0, 9), (0, 13), (0, 17),
        (5, 9), (9, 13), (13, 17),
    ]
    
    for start_idx, end_idx in connections:
        start = landmarks[start_idx]
        end = landmarks[end_idx]
        start_point = (int(start.x * frame_width), int(start.y * frame_height))
        end_point = (int(end.x * frame_width), int(end.y * frame_height))
        cv2.line(frame, start_point, end_point, (0, 255, 0), 2)
    
    for landmark in landmarks:
        x = int(landmark.x * frame_width)
        y = int(landmark.y * frame_height)
        cv2.circle(frame, (x, y), 5, (255, 0, 0), -1)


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
        border_fraction: float = 0.2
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
            int(self.y_max * self.cam_h)
        )


# =============================================================================
# CURSOR CONTROLLER (with click support)
# =============================================================================

class CursorController:
    """Controls system cursor with dead zone and click support."""
    
    def __init__(self, dead_zone_pixels: int = 3):
        self.mouse = MouseController()
        self.dead_zone = dead_zone_pixels
        self._last_x: Optional[int] = None
        self._last_y: Optional[int] = None
    
    def move_to(self, x: int, y: int):
        """Move cursor to absolute position, respecting dead zone."""
        if self._last_x is not None and self._last_y is not None:
            dx = x - self._last_x
            dy = y - self._last_y
            distance = math.sqrt(dx * dx + dy * dy)
            
            if distance < self.dead_zone:
                return
        
        self.mouse.position = (x, y)
        self._last_x = x
        self._last_y = y
    
    def click(self):
        """Perform a left mouse click."""
        self.mouse.click(Button.left, 1)
    
    def reset(self):
        """Reset dead zone state (call when tracking is lost)."""
        self._last_x = None
        self._last_y = None


# =============================================================================
# DEBUG VISUALIZATION
# =============================================================================

def draw_pinch_indicator(
    frame: np.ndarray, 
    landmarks: List,
    pinch_state: PinchState,
    pinch_distance: float,
    frame_width: int, 
    frame_height: int
):
    """Draw pinch indicator circle at the midpoint between thumb and index.
    
    Args:
        frame: BGR image to draw on
        landmarks: Hand landmarks
        pinch_state: Current state of pinch detector
        pinch_distance: Normalized pinch distance
        frame_width: Frame width in pixels
        frame_height: Frame height in pixels
    """
    # Get midpoint between thumb and index tips
    thumb = landmarks[THUMB_TIP]
    index = landmarks[INDEX_TIP]
    
    mid_x = int((thumb.x + index.x) / 2 * frame_width)
    mid_y = int((thumb.y + index.y) / 2 * frame_height)
    
    # Choose color based on state
    # Green = hovering (ready to pinch)
    # Yellow = pinch detected, waiting for debounce
    # Red = click fired, holding
    if pinch_state == PinchState.HOLD:
        color = (0, 0, 255)      # Red - click active
        radius = 20
    elif pinch_state == PinchState.PINCH_DOWN:
        color = (0, 255, 255)    # Yellow - debouncing
        radius = 15
    elif pinch_state == PinchState.RELEASE:
        color = (0, 165, 255)    # Orange - releasing
        radius = 12
    else:  # HOVER or IDLE
        color = (0, 255, 0)      # Green - ready
        radius = 10
    
    # Draw filled circle at pinch midpoint
    cv2.circle(frame, (mid_x, mid_y), radius, color, -1)
    
    # Draw outline
    cv2.circle(frame, (mid_x, mid_y), radius, (255, 255, 255), 2)
    
    # Draw line between thumb and index
    thumb_pt = (int(thumb.x * frame_width), int(thumb.y * frame_height))
    index_pt = (int(index.x * frame_width), int(index.y * frame_height))
    line_color = color if pinch_state in (PinchState.HOLD, PinchState.PINCH_DOWN) else (200, 200, 200)
    cv2.line(frame, thumb_pt, index_pt, line_color, 2)


# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main():
    """Main application entry point.
    
    Opens webcam, tracks hand, moves cursor, and handles pinch-to-click.
    Press 'q' in the debug window to quit.
    """
    print("=" * 60)
    print("AirMouse - Hand Tracking Cursor Control + Click")
    print("=" * 60)
    print()
    print("Controls:")
    print("  - Move your index finger to control the cursor")
    print("  - Pinch thumb + index finger to left-click")
    print("  - Press 'q' in the debug window to quit")
    print()
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model file not found: {MODEL_PATH}")
        print()
        print("Please download the model using:")
        print("  curl -L -o hand_landmarker.task \\")
        print("    https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task")
        return
    
    # Get screen size
    screen_width, screen_height = get_screen_size()
    print(f"Screen resolution: {screen_width} x {screen_height}")
    
    # Initialize components
    print("Initializing camera...")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    
    if not cap.isOpened():
        print("ERROR: Could not open camera")
        print("  - Check if camera is connected")
        print("  - Check if another app is using the camera")
        return
    
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera resolution: {actual_width} x {actual_height}")
    
    print("Initializing hand tracker...")
    hand_tracker = HandTracker(MODEL_PATH)
    
    print("Initializing coordinate mapper...")
    coord_mapper = CoordinateMapper(
        camera_width=actual_width,
        camera_height=actual_height,
        screen_width=screen_width,
        screen_height=screen_height,
        border_fraction=BORDER_FRACTION
    )
    
    print("Initializing One Euro Filter...")
    position_filter = OneEuroFilter2D(
        min_cutoff=ONE_EURO_MIN_CUTOFF,
        beta=ONE_EURO_BETA,
        d_cutoff=ONE_EURO_D_CUTOFF
    )
    
    print("Initializing cursor controller...")
    cursor = CursorController(dead_zone_pixels=DEAD_ZONE_PIXELS)
    
    print("Initializing pinch detector...")
    pinch_detector = PinchDetector(
        pinch_threshold=PINCH_THRESHOLD,
        release_threshold=RELEASE_THRESHOLD,
        debounce_time=PINCH_DEBOUNCE_TIME,
        freeze_time=CURSOR_FREEZE_TIME
    )
    
    print()
    print("Starting main loop... (press 'q' to quit)")
    print()
    
    # FPS calculation
    fps_start_time = time.time()
    frame_count = 0
    fps = 0.0
    
    # Tracking state
    hand_detected = False
    filtered_x, filtered_y = 0.5, 0.5
    click_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Warning: Failed to capture frame")
                continue
            
            # Flip horizontally for natural "mirror" control
            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            current_time = time.time()
            
            # Track hand and get pointer position + landmarks
            pointer, landmarks = hand_tracker.process_frame(frame_rgb)
            
            # Update pinch detector state machine
            should_click = pinch_detector.update(landmarks, current_time)
            
            if pointer is not None:
                norm_x, norm_y = pointer
                
                # Apply One Euro Filter
                filtered_x, filtered_y = position_filter.filter(
                    norm_x, norm_y, current_time
                )
                
                # Map to screen coordinates
                screen_x, screen_y = coord_mapper.map(filtered_x, filtered_y)
                
                # Move cursor (unless frozen during click)
                if not pinch_detector.should_freeze_cursor:
                    cursor.move_to(screen_x, screen_y)
                
                # Fire click if state machine says so
                if should_click:
                    cursor.click()
                    click_count += 1
                    print(f"Click #{click_count} fired at ({screen_x}, {screen_y})")
                
                if not hand_detected:
                    print("Hand detected - cursor control active")
                    hand_detected = True
            else:
                if hand_detected:
                    print("Hand lost - cursor control paused")
                    hand_detected = False
                    position_filter.reset()
                    cursor.reset()
                    pinch_detector.reset()
            
            # Debug visualization
            if SHOW_DEBUG_WINDOW:
                # Draw active region
                x1, y1, x2, y2 = coord_mapper.get_active_region_pixels()
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                if landmarks is not None:
                    # Draw hand landmarks
                    draw_landmarks_on_frame(frame, landmarks, 
                                           actual_width, actual_height)
                    
                    # Draw pointer position
                    px = int(filtered_x * actual_width)
                    py = int(filtered_y * actual_height)
                    cv2.circle(frame, (px, py), 10, (0, 0, 255), -1)
                    
                    # Draw pinch indicator
                    draw_pinch_indicator(
                        frame, landmarks, 
                        pinch_detector.state,
                        pinch_detector.normalized_distance,
                        actual_width, actual_height
                    )
                
                # Calculate FPS
                frame_count += 1
                elapsed = current_time - fps_start_time
                if elapsed >= 1.0:
                    fps = frame_count / elapsed
                    frame_count = 0
                    fps_start_time = current_time
                
                # Draw status text
                status = "Hand: DETECTED" if hand_detected else "Hand: SEARCHING..."
                cv2.putText(frame, status, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, 
                           (0, 255, 0) if hand_detected else (0, 0, 255), 2)
                cv2.putText(frame, f"FPS: {fps:.1f}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Draw pinch state info
                state_name = pinch_detector.state.name
                state_color = (0, 0, 255) if pinch_detector.state == PinchState.HOLD else (255, 255, 255)
                cv2.putText(frame, f"Pinch: {state_name}", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, state_color, 2)
                
                # Draw normalized pinch distance
                dist_text = f"Dist: {pinch_detector.normalized_distance:.2f}"
                cv2.putText(frame, dist_text, (10, 120),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
                
                # Draw click count
                cv2.putText(frame, f"Clicks: {click_count}", (10, 150),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
                
                cv2.imshow("AirMouse Debug", frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("Quit requested")
                    break
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        print("Cleaning up...")
        cap.release()
        cv2.destroyAllWindows()
        hand_tracker.close()
        print(f"Session stats: {click_count} clicks fired")
        print("Done.")


if __name__ == "__main__":
    main()
