"""
AirTouch - Hand Tracking Cursor Control (Step 3: Movement + Click + Drag)
==========================================================================

This module provides smooth cursor control, left-click, and drag & drop using 
webcam hand tracking. It uses the One Euro Filter for jitter reduction, and a 
finite state machine for reliable pinch-to-click and click-hold-to-drag detection.

Architecture:
    Webcam → MediaPipe Hand Landmarker → Landmark Processing
         ├─→ Pointer Averaging → One Euro Filter → Cursor Movement
         └─→ Pinch Detection (FSM) → Click / Drag

State Machine:
    IDLE → HOVER → PINCH_DOWN → HOLD_PENDING → DRAGGING → RELEASE
                              ↘ (quick release) → RELEASE (click only)

Requirements:
    - macOS with Accessibility permissions for Terminal/IDE
    - Python 3.9-3.12 (MediaPipe doesn't support 3.13 yet)
    - pip install opencv-python mediapipe pynput
    - Download hand_landmarker.task model

Usage:
    python main.py
    Press 'q' in the debug window to quit.

Author: AirTouch Team
License: MIT
"""

import os
import sys
import time
import math
import signal
import argparse
from enum import Enum, auto
from typing import Optional, Tuple, List, NamedTuple

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pynput.mouse import Controller as MouseController, Button

# Global flag for graceful shutdown (used by signal handlers)
_shutdown_requested = False

def signal_handler(signum, frame):
    """Handle shutdown signals gracefully."""
    global _shutdown_requested
    _shutdown_requested = True
    print(f"\nReceived signal {signum}, shutting down...")

# =============================================================================
# CONFIGURATION
# =============================================================================

# Camera settings
CAMERA_INDEX = 0           # Default webcam
CAMERA_WIDTH = 640         # Good balance of speed vs detection quality
CAMERA_HEIGHT = 480

# MediaPipe Hand Landmarker settings (tuned for fast movement tracking)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 
                          "hand_landmarker.task")
NUM_HANDS = 1              # Single hand for performance
MIN_DETECTION_CONFIDENCE = 0.5   # Lowered from 0.6 for stable fast movement
MIN_PRESENCE_CONFIDENCE = 0.5    # Lowered for stable presence during motion
MIN_TRACKING_CONFIDENCE = 0.4    # Lowered to prevent tracking loss on fast movement

# Frame reduction: ignore this percentage of camera borders
BORDER_FRACTION = 0.15     # Reduced to 15% for larger active area

# Dead zone: minimum cursor movement to apply (pixels)
# Reduced from 3 to 2 for finer control (Apple-style)
DEAD_ZONE_PIXELS = 2

# One Euro Filter parameters (optimized for Vision Pro-like responsiveness)
# - Lower min_cutoff = less jitter when hovering
# - Higher beta = MUCH faster response to speed changes
# Vision Pro uses Kalman filter + prediction - we use One Euro + velocity prediction
ONE_EURO_MIN_CUTOFF = 0.20      # Lower for smoothness when slow
ONE_EURO_BETA = 1.2             # Increased for faster response to fast movement
ONE_EURO_D_CUTOFF = 1.0

# One Euro Filter parameters for DRAGGING (maximum responsiveness)
ONE_EURO_DRAG_MIN_CUTOFF = 1.5  # Less smoothing during drag
ONE_EURO_DRAG_BETA = 2.0        # Very fast response during drag

# Index finger landmark indices for cursor control
# Using weighted blend for stability during fast motion
INDEX_LANDMARKS = [5, 6, 7, 8]  # MCP, PIP, DIP, TIP
INDEX_WEIGHTS = [0.15, 0.25, 0.25, 0.35]  # More weight on fingertip for precision

# Position prediction for latency reduction (Vision Pro-like)
# 50ms prediction compensates for ~3 frames of camera latency at 60 FPS
PREDICTION_TIME = 0.050         # 50ms look-ahead (increased for Vision Pro feel)

# Hand loss grace period (frames to keep last position when hand briefly disappears)
# At 60 FPS, 8 frames = ~133ms grace period for brief tracking drops
HAND_LOSS_GRACE_FRAMES = 8      # Increased for stable fast movement

# -----------------------------------------------------------------------------
# PINCH DETECTION CONFIGURATION
# -----------------------------------------------------------------------------

# Landmark indices for pinch detection
THUMB_TIP = 4              # Thumb fingertip
INDEX_TIP = 8              # Index fingertip (for left-click)
INDEX_PIP = 6              # Index finger PIP joint
MIDDLE_TIP = 12            # Middle fingertip (for right-click)
MIDDLE_PIP = 10            # Middle finger PIP joint
INDEX_MCP = 5              # Index knuckle (for hand size normalization)
WRIST = 0                  # Wrist landmark (for hand size normalization)

# Swipe gesture constants (index + middle finger together)
# Increased threshold for easier detection - uses TIP and PIP average
FINGER_TOGETHER_THRESHOLD = 0.20  # Increased from 0.08 - much easier to detect
SWIPE_TRIGGER_DISTANCE = 0.12     # Reduced for easier swipe trigger
SWIPE_COOLDOWN = 0.5              # 500ms cooldown between swipes

# Volume control constants (circular index finger motion)
# Tuned for BMW-like intentional gesture - requires deliberate circular motion
VOLUME_GESTURE_HISTORY = 15       # More history for better circle detection
VOLUME_MIN_RADIUS = 0.05          # Larger radius required to filter noise
VOLUME_ANGLE_THRESHOLD = 1.0      # ~57 degrees per step - more intentional
VOLUME_COOLDOWN = 0.12            # Slightly slower for controlled adjustment

# Thumb skip gesture constants (thumb extended left/right for media skip)
THUMB_CMC = 1                     # Thumb base (carpometacarpal)
THUMB_MCP = 2                     # Thumb knuckle
THUMB_SKIP_THRESHOLD = 0.08       # How far thumb must extend beyond palm
THUMB_SKIP_COOLDOWN = 0.5         # 500ms between skips to prevent rapid fire

# Pinch thresholds (normalized by hand size)
# Stricter threshold so fingers must be closer to trigger
PINCH_THRESHOLD = 0.14     # Reduced from 0.18 - requires closer pinch
RELEASE_THRESHOLD = 0.28   # Increased for stable scroll holding
GUARD_THRESHOLD = 0.30     # Allows right-click when index naturally near

# -----------------------------------------------------------------------------
# TIMING PARAMETERS
# -----------------------------------------------------------------------------

# Click timing
# PINCH_DEBOUNCE_TIME: Reduced to 15ms for instant response
# Vision Pro-like instant tap detection
PINCH_DEBOUNCE_TIME = 0.015   # 15ms - instant response like Vision Pro
CURSOR_FREEZE_TIME = 0.08     # 80ms - reduced for faster feel

# Tap window validation (based on Apple Vision Pro / Meta Quest research)
# - Taps shorter than 10ms are likely tracking noise
# - Taps longer than 200ms are likely intended as holds
TAP_MIN_DURATION = 0.01       # 10ms - catches faster intentional taps
TAP_MAX_DURATION = 0.20       # 200ms - reduced for snappier response

# Drag timing
# HOLD_THRESHOLD: Time after pinch before drag/scroll starts
# This is critical for distinguishing click from drag:
# Reduced to 350ms for faster scroll start (Vision Pro-like)
HOLD_THRESHOLD = 0.35         # 350ms - reduced for faster scroll response

# Click cooldown
# After a click completes, ignore pinch detection for this duration
# Reduced to allow quick double-taps
CLICK_COOLDOWN_TIME = 0.08    # 80ms cooldown (reduced for faster double-click)

# Double-click detection (Vision Pro-like double-tap)
# Two quick taps within this window = double-click
# Increased to 500ms for easier detection
DOUBLE_CLICK_WINDOW = 0.50    # 500ms window for double-click detection

# -----------------------------------------------------------------------------
# PERFORMANCE TUNING (Thermal-aware adaptive throttling)
# -----------------------------------------------------------------------------
# Philosophy: Stability > FPS. Lower CPU usage enables sustained operation.
# Target: <10% CPU on M1/M2 MacBook Air for 60+ minute sessions.

# Frame processing rates
# - Increased to 45 FPS for Vision Pro-level smoothness
# - Higher FPS = smoother cursor updates, more natural feel
# 45 FPS provides excellent response without excessive CPU
TARGET_PROCESSING_FPS = 60    # Increased to 60 for Vision Pro-like smoothness
IDLE_PROCESSING_FPS = 5       # MediaPipe processing rate when no hand

# Adaptive throttling thresholds
IDLE_TRANSITION_TIME = 1.0    # Seconds without hand before entering idle mode
ACTIVE_TRANSITION_FRAMES = 2  # Consecutive hand detections to leave idle mode

# Frame timing targets (computed from FPS)
TARGET_FRAME_TIME = 1.0 / TARGET_PROCESSING_FPS   # ~66.7ms per frame
IDLE_FRAME_TIME = 1.0 / IDLE_PROCESSING_FPS       # 200ms per frame

# Debug visualization
SHOW_DEBUG_WINDOW = True


# =============================================================================
# PERFORMANCE MANAGEMENT (Adaptive Throttling)
# =============================================================================

class AdaptiveThrottler:
    """Manages adaptive frame processing based on hand presence.
    
    Philosophy:
    - Process at TARGET_PROCESSING_FPS (15 FPS) when hand is detected
    - Drop to IDLE_PROCESSING_FPS (5 FPS) when no hand for IDLE_TRANSITION_TIME
    - Sleep between frames to yield CPU instead of busy-waiting
    
    This reduces CPU usage from ~25% to ~8% during typical use, enabling
    sustained operation on fanless MacBooks without thermal throttling.
    """
    
    def __init__(
        self,
        target_fps: float = TARGET_PROCESSING_FPS,
        idle_fps: float = IDLE_PROCESSING_FPS,
        idle_transition_time: float = IDLE_TRANSITION_TIME,
        active_transition_frames: int = ACTIVE_TRANSITION_FRAMES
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
        """Determine if this frame should be processed by MediaPipe.
        
        Uses time-based throttling to maintain consistent FPS regardless
        of camera capture rate.
        
        Args:
            current_time: Current timestamp from time.time()
            
        Returns:
            True if enough time has passed and frame should be processed
        """
        self._frame_count += 1
        
        elapsed = current_time - self._last_process_time
        if elapsed >= self.current_frame_time:
            self._last_process_time = current_time
            return True
        
        return False
    
    def update_hand_state(self, hand_detected: bool, current_time: float):
        """Update idle/active state based on hand detection.
        
        Transitions:
        - Active → Idle: No hand for IDLE_TRANSITION_TIME seconds
        - Idle → Active: ACTIVE_TRANSITION_FRAMES consecutive detections
        
        Args:
            hand_detected: Whether a hand was detected this frame
            current_time: Current timestamp
        """
        if hand_detected:
            self._last_hand_time = current_time
            self._consecutive_hand_frames += 1
            
            # Check for idle → active transition
            if self._is_idle and self._consecutive_hand_frames >= self.active_transition_frames:
                self._is_idle = False
                # Note: Caller can print state change if needed
        else:
            self._consecutive_hand_frames = 0
            
            # Check for active → idle transition
            if not self._is_idle:
                time_since_hand = current_time - self._last_hand_time
                if time_since_hand >= self.idle_transition_time:
                    self._is_idle = True
    
    def get_sleep_time(self, process_duration: float) -> float:
        """Calculate how long to sleep to maintain target FPS.
        
        Args:
            process_duration: How long the last frame processing took
            
        Returns:
            Seconds to sleep (0 if no sleep needed)
        """
        target_time = self.current_frame_time
        remaining = target_time - process_duration
        
        # Leave some margin for timing jitter
        return max(0.0, remaining - 0.002)


class PerformanceMonitor:
    """Tracks and reports performance metrics for diagnostics.
    
    Metrics tracked:
    - Processing FPS (how often MediaPipe actually runs)
    - Average latency per processed frame
    - Frames skipped (due to throttling)
    
    Usage:
        monitor = PerformanceMonitor()
        # In loop:
        monitor.frame_start()
        # ... process ...
        monitor.frame_end(was_processed=True)
        stats = monitor.get_stats()
    """
    
    def __init__(self, window_seconds: float = 2.0):
        """Initialize performance monitor.
        
        Args:
            window_seconds: Time window for averaging metrics
        """
        self.window_seconds = window_seconds
        
        # Timing
        self._frame_start: float = 0.0
        self._window_start: float = time.time()
        
        # Counters (reset each window)
        self._frames_total: int = 0
        self._frames_processed: int = 0
        self._total_latency: float = 0.0
        
        # Cached stats
        self._fps: float = 0.0
        self._processing_fps: float = 0.0
        self._avg_latency_ms: float = 0.0
        self._skip_ratio: float = 0.0
    
    def frame_start(self):
        """Call at the start of each frame."""
        self._frame_start = time.time()
    
    def frame_end(self, was_processed: bool, process_time: Optional[float] = None):
        """Call at the end of each frame.
        
        Args:
            was_processed: Whether MediaPipe was run this frame
            process_time: Optional explicit processing duration (else computed)
        """
        current_time = time.time()
        
        self._frames_total += 1
        if was_processed:
            self._frames_processed += 1
            if process_time is not None:
                self._total_latency += process_time
            else:
                self._total_latency += (current_time - self._frame_start)
        
        # Check if window has elapsed
        elapsed = current_time - self._window_start
        if elapsed >= self.window_seconds:
            self._update_stats(elapsed)
            self._reset_window(current_time)
    
    def _update_stats(self, elapsed: float):
        """Compute stats for the completed window."""
        if elapsed > 0:
            self._fps = self._frames_total / elapsed
            self._processing_fps = self._frames_processed / elapsed
        
        if self._frames_processed > 0:
            self._avg_latency_ms = (self._total_latency / self._frames_processed) * 1000
        
        if self._frames_total > 0:
            self._skip_ratio = 1.0 - (self._frames_processed / self._frames_total)
    
    def _reset_window(self, current_time: float):
        """Reset counters for new window."""
        self._window_start = current_time
        self._frames_total = 0
        self._frames_processed = 0
        self._total_latency = 0.0
    
    def get_stats(self) -> dict:
        """Get current performance statistics.
        
        Returns:
            Dict with keys: fps, processing_fps, avg_latency_ms, skip_ratio
        """
        return {
            'fps': self._fps,
            'processing_fps': self._processing_fps,
            'avg_latency_ms': self._avg_latency_ms,
            'skip_ratio': self._skip_ratio
        }
    
    @property
    def fps(self) -> float:
        """Current overall FPS."""
        return self._fps
    
    @property
    def processing_fps(self) -> float:
        """FPS at which MediaPipe is actually running."""
        return self._processing_fps
    
    @property
    def avg_latency_ms(self) -> float:
        """Average processing latency in milliseconds."""
        return self._avg_latency_ms


# =============================================================================
# PINCH STATE MACHINE (Extended for Drag)
# =============================================================================

class PinchState(Enum):
    """Finite state machine states for pinch/drag detection.
    
    Extended State Diagram:
    
        IDLE ──(hand detected)──→ HOVER
          ↑                         │
          │                         ↓ (distance < threshold)
          │                    PINCH_DOWN ──(debounce 60ms)──→ [CLICK DOWN!]
          │                         │                              │
          │                         │                              ↓
          │                         │                        HOLD_PENDING
          │                         │                         /        \\
          │                         │     (release before)   /          \\ (hold > 400ms)
          │                         │        400ms          /            \\
          │                         │           ↓          ↓              ↓
          │                         │      [CLICK UP!]              DRAGGING
          │                         │           │                        │
          │                         │           ↓                        │
          │                         └───→ RELEASE ←─(release)────────────┘
          │                                  │        [MOUSE UP if was dragging]
          │                                  ↓
          └─────────────────────────────── HOVER
    
    State meanings:
    - IDLE: No hand detected
    - HOVER: Hand detected, fingers apart, cursor moving normally
    - PINCH_DOWN: Fingers close, waiting for 60ms debounce
    - HOLD_PENDING: Debounce passed, mouse DOWN, waiting to see if drag or click
    - DRAGGING: Hold threshold passed, actively dragging
    - RELEASE: Fingers separated, completing click or drag
    """
    IDLE = auto()
    HOVER = auto()
    PINCH_DOWN = auto()
    HOLD_PENDING = auto()  # NEW: Between click and drag decision
    DRAGGING = auto()       # NEW: Actively dragging
    RELEASE = auto()


class PinchAction(NamedTuple):
    """Actions to perform based on state machine update."""
    mouse_down: bool = False    # Press mouse button
    mouse_up: bool = False      # Release mouse button
    is_click: bool = False      # Was this a click (not drag)?


class PinchDetector:
    """Detects pinch gestures and drag using a finite state machine.
    
    This class handles:
    - Normalized pinch distance calculation (relative to hand size)
    - State transitions with proper debouncing
    - Click vs drag discrimination based on hold duration
    - Cursor freeze signaling during click/drag transitions
    
    The state machine ensures:
    - Quick pinch+release = click (mouse down + up)
    - Pinch held > 400ms = drag (mouse down, cursor follows, mouse up on release)
    - No accidental drags during fast clicks
    - No accidental clicks during intentional drags
    """
    
    def __init__(
        self,
        pinch_threshold: float = PINCH_THRESHOLD,
        release_threshold: float = RELEASE_THRESHOLD,
        debounce_time: float = PINCH_DEBOUNCE_TIME,
        freeze_time: float = CURSOR_FREEZE_TIME,
        hold_threshold: float = HOLD_THRESHOLD
    ):
        """Initialize pinch detector.
        
        Args:
            pinch_threshold: Normalized distance below which pinch is detected
            release_threshold: Normalized distance above which release is detected
            debounce_time: Minimum time pinch must be held before any action
            freeze_time: Time to freeze cursor after click (not during drag)
            hold_threshold: Time after debounce before drag starts (click→drag boundary)
        """
        self.pinch_threshold = pinch_threshold
        self.release_threshold = release_threshold
        self.debounce_time = debounce_time
        self.freeze_time = freeze_time
        self.hold_threshold = hold_threshold
        
        # State machine
        self._state = PinchState.IDLE
        
        # Timing
        self._pinch_start_time: Optional[float] = None   # When pinch first detected
        self._hold_start_time: Optional[float] = None    # When debounce passed (mouse down)
        self._release_time: Optional[float] = None       # When click completed
        
        # Cooldown (Fix 2: Prevent double-clicks)
        self._cooldown_until: Optional[float] = None     # Ignore pinches until this time
        
        # Edge detection (Fix 3: Only detect pinch START)
        self._was_pinching: bool = False                 # Previous frame's pinch state
        
        # Drag state
        self._is_dragging = False  # True if currently in drag mode
        
        # Debug info
        self._last_distance: float = 1.0
        self._last_hand_size: float = 1.0
    
    @property
    def state(self) -> PinchState:
        """Current state of the pinch detector."""
        return self._state
    
    @property
    def is_dragging(self) -> bool:
        """Whether currently in drag mode (mouse button held)."""
        return self._state == PinchState.DRAGGING
    
    @property
    def should_freeze_cursor(self) -> bool:
        """Whether cursor movement should be frozen.
        
        Cursor is frozen:
        - During PINCH_DOWN (debounce period)
        - Briefly after a click (not drag) completes
        
        Cursor is NOT frozen during:
        - DRAGGING (cursor must follow finger)
        - HOLD_PENDING (user might be starting drag)
        """
        # Frozen during debounce
        if self._state == PinchState.PINCH_DOWN:
            return True
        
        # Frozen briefly after click (but not after drag)
        if self._release_time is not None and not self._is_dragging:
            if (time.time() - self._release_time) < self.freeze_time:
                return True
        
        return False
    
    @property
    def normalized_distance(self) -> float:
        """Last computed normalized pinch distance (for debug display)."""
        return self._last_distance
    
    @property
    def hold_progress(self) -> float:
        """Progress toward drag threshold (0.0 to 1.0, for debug display)."""
        if self._hold_start_time is None:
            return 0.0
        if self._state not in (PinchState.HOLD_PENDING, PinchState.DRAGGING):
            return 0.0
        elapsed = time.time() - self._hold_start_time
        return min(1.0, elapsed / self.hold_threshold)
    
    def reset(self):
        """Reset state machine to IDLE (call when hand is lost)."""
        # If we were dragging, we need to signal mouse up
        was_dragging = self._state == PinchState.DRAGGING
        
        self._state = PinchState.IDLE
        self._pinch_start_time = None
        self._hold_start_time = None
        self._is_dragging = False
        self._was_pinching = False  # Reset edge detection
        # Note: Don't clear _cooldown_until - let cooldown expire naturally
        
        # Return action if we need to release mouse
        return PinchAction(mouse_up=was_dragging)
    
    def _calculate_hand_size(self, landmarks: List) -> float:
        """Calculate hand size for normalization."""
        wrist = landmarks[WRIST]
        index_mcp = landmarks[INDEX_MCP]
        
        dx = index_mcp.x - wrist.x
        dy = index_mcp.y - wrist.y
        dz = (index_mcp.z - wrist.z) if hasattr(wrist, 'z') else 0
        
        return math.sqrt(dx*dx + dy*dy + dz*dz)
    
    def _calculate_pinch_distance(self, landmarks: List) -> Tuple[float, float, float]:
        """Calculate normalized distance between thumb and index fingertips."""
        thumb = landmarks[THUMB_TIP]
        index = landmarks[INDEX_TIP]
        
        dx = index.x - thumb.x
        dy = index.y - thumb.y
        dz = (index.z - thumb.z) if hasattr(thumb, 'z') else 0
        raw_distance = math.sqrt(dx*dx + dy*dy + dz*dz)
        
        hand_size = self._calculate_hand_size(landmarks)
        if hand_size < 0.01:
            hand_size = 0.01
        
        normalized = raw_distance / hand_size
        
        self._last_distance = normalized
        self._last_hand_size = hand_size
        
        return normalized, raw_distance, hand_size
    
    def update(self, landmarks: Optional[List], current_time: float) -> PinchAction:
        """Update state machine and return actions to perform.
        
        This is the main update function called every frame.
        
        Args:
            landmarks: Hand landmarks from MediaPipe, or None if no hand
            current_time: Current timestamp (from time.time())
            
        Returns:
            PinchAction with mouse_down/mouse_up/is_click flags
        """
        action = PinchAction()
        
        # No hand detected → IDLE (and release if dragging)
        if landmarks is None:
            if self._state != PinchState.IDLE:
                action = self.reset()
            return action
        
        # Calculate pinch distance
        norm_dist, _, _ = self._calculate_pinch_distance(landmarks)
        is_pinching = norm_dist < self.pinch_threshold
        is_released = norm_dist > self.release_threshold
        
        # Edge detection: detect pinch START (false → true transition)
        pinch_started = is_pinching and not self._was_pinching
        self._was_pinching = is_pinching  # Update for next frame
        
        # Cooldown check: ignore new pinches during cooldown period
        in_cooldown = (self._cooldown_until is not None and 
                       current_time < self._cooldown_until)
        
        # State machine transitions
        if self._state == PinchState.IDLE:
            # Hand detected, transition to HOVER
            self._state = PinchState.HOVER
        
        elif self._state == PinchState.HOVER:
            # Waiting for pinch START (edge-triggered, not level-triggered)
            # Also check cooldown to prevent rapid re-triggering
            if pinch_started and not in_cooldown:
                self._state = PinchState.PINCH_DOWN
                self._pinch_start_time = current_time
        
        elif self._state == PinchState.PINCH_DOWN:
            # Pinch detected, waiting for debounce
            pinch_duration = current_time - self._pinch_start_time
            
            if not is_pinching or is_released:
                # Released before debounce - but check if it was a valid quick tap!
                # This is the KEY FIX: quick taps that complete within debounce window
                # should still register as clicks if duration is in valid tap range.
                if TAP_MIN_DURATION <= pinch_duration <= TAP_MAX_DURATION:
                    # Valid quick tap! Emit click (mouse down + up together)
                    action = PinchAction(mouse_down=True, mouse_up=True, is_click=True)
                    self._release_time = current_time
                    self._state = PinchState.RELEASE
                else:
                    # Too short (noise) or we're resuming normal flow
                    self._state = PinchState.HOVER
                    self._pinch_start_time = None
            elif pinch_duration >= self.debounce_time:
                # Debounce passed - press mouse button, enter HOLD_PENDING
                # At this point we don't know if it's a click or drag yet
                action = PinchAction(mouse_down=True)
                self._hold_start_time = current_time
                self._state = PinchState.HOLD_PENDING
        
        elif self._state == PinchState.HOLD_PENDING:
            # Mouse button is down, waiting to see if this is click or drag
            if is_released:  # Use release threshold (hysteresis)
                # Released before hold threshold - this was a CLICK
                # Release mouse button immediately
                action = PinchAction(mouse_up=True, is_click=True)
                self._release_time = current_time
                self._is_dragging = False
                self._state = PinchState.RELEASE
            elif (current_time - self._hold_start_time) >= self.hold_threshold:
                # Hold threshold reached - transition to DRAGGING
                # Mouse button stays down, cursor will follow finger
                self._is_dragging = True
                self._state = PinchState.DRAGGING
                # No action needed - mouse is already down
        
        elif self._state == PinchState.DRAGGING:
            # Actively dragging - cursor follows finger
            # Wait for release (use release threshold for hysteresis)
            if is_released:
                # Drag complete - release mouse button
                action = PinchAction(mouse_up=True, is_click=False)
                self._release_time = current_time
                self._state = PinchState.RELEASE
        
        elif self._state == PinchState.RELEASE:
            # Transition state - set cooldown and go back to HOVER
            # Cooldown prevents immediate re-detection of same pinch
            self._cooldown_until = current_time + CLICK_COOLDOWN_TIME
            self._state = PinchState.HOVER
            self._pinch_start_time = None
            self._hold_start_time = None
            self._is_dragging = False
        
        return action
    
    def get_pinch_midpoint(self, landmarks: List) -> Tuple[float, float]:
        """Get the midpoint between thumb and index tips (for debug drawing)."""
        thumb = landmarks[THUMB_TIP]
        index = landmarks[INDEX_TIP]
        
        mid_x = (thumb.x + index.x) / 2
        mid_y = (thumb.y + index.y) / 2
        
        return mid_x, mid_y


class RightClickDetector:
    """Simple detector for thumb + middle finger pinch → right-click.
    
    Quick pinch with middle finger triggers right-click (context menu).
    No drag support - just tap detection.
    """
    
    def __init__(
        self,
        pinch_threshold: float = PINCH_THRESHOLD,
        release_threshold: float = RELEASE_THRESHOLD,
        cooldown_time: float = CLICK_COOLDOWN_TIME
    ):
        self.pinch_threshold = pinch_threshold
        self.release_threshold = release_threshold
        self.cooldown_time = cooldown_time
        
        self._is_pinching = False
        self._was_pinching = False
        self._pinch_start_time: Optional[float] = None
        self._cooldown_until: Optional[float] = None
    
    def reset(self):
        """Reset state when hand is lost."""
        self._is_pinching = False
        self._was_pinching = False
        self._pinch_start_time = None
    
    def _calculate_hand_size(self, landmarks: List) -> float:
        """Calculate hand size for normalization."""
        wrist = landmarks[WRIST]
        index_mcp = landmarks[INDEX_MCP]
        
        dx = index_mcp.x - wrist.x
        dy = index_mcp.y - wrist.y
        dz = (index_mcp.z - wrist.z) if hasattr(wrist, 'z') else 0
        
        return math.sqrt(dx*dx + dy*dy + dz*dz)
    
    def _calculate_middle_pinch_distance(self, landmarks: List) -> float:
        """Calculate normalized distance between thumb and MIDDLE fingertips."""
        thumb = landmarks[THUMB_TIP]
        middle = landmarks[MIDDLE_TIP]
        
        dx = middle.x - thumb.x
        dy = middle.y - thumb.y
        dz = (middle.z - thumb.z) if hasattr(thumb, 'z') else 0
        raw_distance = math.sqrt(dx*dx + dy*dy + dz*dz)
        
        hand_size = self._calculate_hand_size(landmarks)
        if hand_size < 0.01:
            hand_size = 0.01
        
        return raw_distance / hand_size
    
    def update(self, landmarks: Optional[List], current_time: float) -> bool:
        """Update state and return True if right-click should be triggered.
        
        Uses same debounce logic as PinchDetector for reliable detection.
        
        Returns:
            True if right-click should be performed, False otherwise.
        """
        if landmarks is None:
            self.reset()
            return False
        
        # Check cooldown
        if self._cooldown_until is not None and current_time < self._cooldown_until:
            return False
        
        # Calculate distance
        norm_dist = self._calculate_middle_pinch_distance(landmarks)
        self._last_distance = norm_dist
        
        is_pinching = norm_dist < self.pinch_threshold
        is_released = norm_dist > self.release_threshold
        
        # Edge detection
        pinch_started = is_pinching and not self._was_pinching
        pinch_ended = not is_pinching and self._was_pinching
        
        should_click = False
        
        # State machine similar to PinchDetector
        if not hasattr(self, '_state'):
            self._state = 'IDLE'
        
        if self._state == 'IDLE':
            if pinch_started:
                self._pinch_start_time = current_time
                self._state = 'PINCH_DOWN'
        
        elif self._state == 'PINCH_DOWN':
            # Debounce phase
            time_in_pinch = current_time - self._pinch_start_time if self._pinch_start_time else 0
            
            if is_released:
                # Released during debounce - check if was valid quick tap
                pinch_duration = time_in_pinch
                if TAP_MIN_DURATION <= pinch_duration <= TAP_MAX_DURATION:
                    should_click = True
                    self._cooldown_until = current_time + self.cooldown_time
                self._pinch_start_time = None
                self._state = 'IDLE'
            elif time_in_pinch >= PINCH_DEBOUNCE_TIME:
                # Debounce passed - confirmed pinch
                self._state = 'CONFIRMED'
        
        elif self._state == 'CONFIRMED':
            if is_released:
                # Released after confirmed pinch
                pinch_duration = (current_time - self._pinch_start_time) if self._pinch_start_time else 0
                if TAP_MIN_DURATION <= pinch_duration <= TAP_MAX_DURATION:
                    should_click = True
                    self._cooldown_until = current_time + self.cooldown_time
                self._pinch_start_time = None
                self._state = 'IDLE'
        
        self._was_pinching = is_pinching
        self._is_pinching = is_pinching
        return should_click
    
    def get_middle_pinch_midpoint(self, landmarks: List) -> Tuple[float, float]:
        """Get the midpoint between thumb and MIDDLE finger tips (for debug drawing)."""
        thumb = landmarks[THUMB_TIP]
        middle = landmarks[MIDDLE_TIP]
        
        mid_x = (thumb.x + middle.x) / 2
        mid_y = (thumb.y + middle.y) / 2
        
        return mid_x, mid_y
    
    @property
    def is_pinching(self) -> bool:
        """Whether currently pinching (for visualization)."""
        return self._is_pinching


# =============================================================================
# SWIPE DETECTOR (for app/desktop switching)
# =============================================================================

class SwipeDetector:
    """Detects horizontal swipe gesture when index and middle fingers are together.
    
    Gesture: Hold index + middle fingertips close together, then swipe left/right
    to switch between Spaces (desktops) on macOS.
    """
    
    def __init__(self, 
                 finger_threshold: float = FINGER_TOGETHER_THRESHOLD,
                 swipe_distance: float = SWIPE_TRIGGER_DISTANCE,
                 cooldown: float = SWIPE_COOLDOWN):
        self.finger_threshold = finger_threshold
        self.swipe_distance = swipe_distance
        self.cooldown = cooldown
        
        self._is_gesture_active = False
        self._gesture_start_x = None
        self._gesture_start_time = None
        self._last_swipe_time = 0.0
    
    def _fingers_together(self, landmarks: List) -> bool:
        """Check if index and middle fingertips are close together."""
        index_tip = landmarks[INDEX_TIP]
        middle_tip = landmarks[MIDDLE_TIP]
        index_pip = landmarks[INDEX_PIP]
        middle_pip = landmarks[MIDDLE_PIP]
        index_mcp = landmarks[INDEX_MCP]
        wrist = landmarks[WRIST]
        
        # Calculate hand size for normalization
        hand_size = math.sqrt(
            (index_mcp.x - wrist.x)**2 + (index_mcp.y - wrist.y)**2
        )
        if hand_size < 0.01:
            return False
        
        # Calculate distance between index and middle at BOTH tip and PIP joints
        # Use the minimum distance for easier detection
        tip_dist = math.sqrt(
            (index_tip.x - middle_tip.x)**2 + (index_tip.y - middle_tip.y)**2
        )
        pip_dist = math.sqrt(
            (index_pip.x - middle_pip.x)**2 + (index_pip.y - middle_pip.y)**2
        )
        
        # Use minimum of tip and PIP distance for easier detection
        finger_dist = min(tip_dist, pip_dist)
        norm_dist = finger_dist / hand_size
        
        return norm_dist < self.finger_threshold
    
    def update(self, landmarks: Optional[List], current_time: float) -> Optional[str]:
        """Update state and return swipe direction if triggered.
        
        Returns:
            'left', 'right', or None
        """
        if landmarks is None:
            self._is_gesture_active = False
            self._gesture_start_x = None
            return None
        
        # Check cooldown
        if current_time - self._last_swipe_time < self.cooldown:
            return None
        
        fingers_together = self._fingers_together(landmarks)
        
        if fingers_together:
            # Get average position of index and middle fingers
            index_tip = landmarks[INDEX_TIP]
            middle_tip = landmarks[MIDDLE_TIP]
            current_x = (index_tip.x + middle_tip.x) / 2
            
            if not self._is_gesture_active:
                # Start new gesture
                self._is_gesture_active = True
                self._gesture_start_x = current_x
                self._gesture_start_time = current_time
                return None
            
            # Check for horizontal swipe
            if self._gesture_start_x is not None:
                delta_x = current_x - self._gesture_start_x
                
                if abs(delta_x) >= self.swipe_distance:
                    self._last_swipe_time = current_time
                    self._gesture_start_x = current_x  # Reset for continuous swiping
                    
                    if delta_x > 0:
                        return 'right'
                    else:
                        return 'left'
        else:
            # Fingers separated - reset gesture
            self._is_gesture_active = False
            self._gesture_start_x = None
        
        return None
    
    @property
    def is_active(self) -> bool:
        """Whether swipe gesture is currently active."""
        return self._is_gesture_active


# =============================================================================
# VOLUME GESTURE DETECTOR (Circular Motion)
# =============================================================================

class VolumeGestureDetector:
    """Detects circular motion of the index finger to control volume.
    
    Gesture: Rotate index finger in a circle ("air dial").
    - Clockwise: Increase volume
    - Counter-Clockwise: Decrease volume
    """
    
    def __init__(self, 
                 history_size: int = VOLUME_GESTURE_HISTORY,
                 min_radius: float = VOLUME_MIN_RADIUS,
                 angle_threshold: float = VOLUME_ANGLE_THRESHOLD,
                 cooldown: float = VOLUME_COOLDOWN):
        self.history_size = history_size
        self.min_radius = min_radius
        self.angle_threshold = angle_threshold
        self.cooldown = cooldown
        
        self._history = []  # List of (x, y) tuples
        self._last_trigger_time = 0.0
        self._total_angle = 0.0
        self._is_active = False
        
    def update(self, landmarks: Optional[List], current_time: float) -> Optional[str]:
        """Update state and return volume action if triggered.
        
        Returns:
            'up', 'down', or None
        """
        if landmarks is None:
            self._history.clear()
            self._total_angle = 0.0
            self._is_active = False
            return None
            
        # Track index fingertip
        index_tip = landmarks[INDEX_TIP]
        point = (index_tip.x, index_tip.y)
        
        self._history.append(point)
        if len(self._history) > self.history_size:
            self._history.pop(0)
            
        # Need enough history
        if len(self._history) < self.history_size:
            self._is_active = False
            return None
            
        # Check cooldown
        if current_time - self._last_trigger_time < self.cooldown:
            return None
            
        # Calculate centroid
        cx = sum(p[0] for p in self._history) / len(self._history)
        cy = sum(p[1] for p in self._history) / len(self._history)
        
        # Check radius consistency (is it a circle?)
        radii = [math.sqrt((p[0]-cx)**2 + (p[1]-cy)**2) for p in self._history]
        mean_radius = sum(radii) / len(radii)
        
        # Must be large enough circle
        if mean_radius < self.min_radius:
            self._total_angle = 0.0
            self._is_active = False
            return None
            
        # Standard deviation of radius
        variance = sum((r - mean_radius)**2 for r in radii) / len(radii)
        std_dev = math.sqrt(variance)
        
        # If variance is too high relative to radius, it's not a circle (it's a line/blob)
        if std_dev / mean_radius > 0.4:  # Allow 40% variance (spirals are okay)
            self._total_angle = 0.0
            self._is_active = False
            return None
            
        # Calculate accumulated angle change
        angles = [math.atan2(p[1]-cy, p[0]-cx) for p in self._history]
        
        total_delta = 0.0
        for i in range(1, len(angles)):
            delta = angles[i] - angles[i-1]
            # Handle wrap-around
            if delta > math.pi:
                delta -= 2 * math.pi
            elif delta < -math.pi:
                delta += 2 * math.pi
            total_delta += delta
            
        self._total_angle = total_delta
        self._is_active = abs(total_delta) > 1.0  # Visual feedback active
        
        # Trigger if threshold reached
        if abs(total_delta) > self.angle_threshold:
            self._last_trigger_time = current_time
            # Reset history partially to allow continuous adjustment?
            # Or just keep history and rely on sliding window?
            # Sliding window is better.
            
            # Reset accumulator to avoid rapid-fire triggers from one huge movement
            # Actually, standard dial behavior: once threshold reached, click, then need MORE.
            # But with sliding window, the older points drop off, reducing the angle sum.
            # So it naturally "resets" as points fall out.
            # However, to be responsive, maybe we should clear half history?
            # Let's just return action.
            
            if total_delta > 0:
                # Increasing angle (CW in standard math? No wait.)
                # Screen Y is down.
                # Right (1,0) -> 0. Down (0,1) -> PI/2.
                # 0 -> PI/2 is Clockwise visually.
                # So Positive Delta = Clockwise = Volume UP
                return 'up'
            else:
                return 'down'
                
        return None

    @property
    def is_active(self) -> bool:
        return self._is_active
    
    @property
    def progress(self) -> float:
        """Current rotation progress (-1.0 to 1.0)."""
        return max(-1.0, min(1.0, self._total_angle / self.angle_threshold))


# =============================================================================
# THUMB SKIP DETECTOR (Media Skip Gesture)
# =============================================================================

class ThumbSkipDetector:
    """Detects thumb extended left/right for media skip (like BMW gesture).
    
    Gesture: Make a fist with thumb extended outward (like "thumbs up" but sideways).
    - Thumb pointing right: Skip to next track
    - Thumb pointing left: Skip to previous track
    """
    
    def __init__(self, 
                 threshold: float = THUMB_SKIP_THRESHOLD,
                 cooldown: float = THUMB_SKIP_COOLDOWN):
        self.threshold = threshold
        self.cooldown = cooldown
        self._last_trigger_time = 0.0
        self._is_active = False
        self._direction = None  # 'left', 'right', or None
        
    def _is_fist_with_thumb(self, landmarks) -> bool:
        """Check if hand is making a fist with thumb extended.
        
        Conditions:
        1. Index, middle, ring, pinky fingers are curled (tips below MCP)
        2. Thumb is extended (tip far from palm center)
        """
        # Check finger curl: tip should be closer to wrist than pip
        # Using simplified check: tip.y > pip.y (for natural palm-down orientation)
        index_tip = landmarks[INDEX_TIP]
        index_mcp = landmarks[INDEX_MCP]
        middle_tip = landmarks[MIDDLE_TIP]
        middle_mcp = landmarks[9]  # Middle MCP
        
        # For a fist, the distance from tip to mcp should be small
        # (fingers curled, tips close to palm)
        index_mcp_pt = landmarks[INDEX_MCP]
        wrist = landmarks[WRIST]
        
        hand_size = math.sqrt(
            (index_mcp_pt.x - wrist.x)**2 + (index_mcp_pt.y - wrist.y)**2
        )
        if hand_size < 0.01:
            return False
            
        # Check if index and middle are curled (tips close to MCPs)
        index_curl = math.sqrt(
            (index_tip.x - index_mcp.x)**2 + (index_tip.y - index_mcp.y)**2
        ) / hand_size
        
        middle_curl = math.sqrt(
            (middle_tip.x - middle_mcp.x)**2 + (middle_tip.y - middle_mcp.y)**2
        ) / hand_size
        
        # Curled fingers should have low distance from tip to mcp (< 0.25)
        fingers_curled = index_curl < 0.35 and middle_curl < 0.35
        
        # Check thumb is extended (tip far from wrist)
        thumb_tip = landmarks[THUMB_TIP]
        thumb_ext = math.sqrt(
            (thumb_tip.x - wrist.x)**2 + (thumb_tip.y - wrist.y)**2
        ) / hand_size
        
        thumb_extended = thumb_ext > 0.5  # Thumb should be relatively extended
        
        return fingers_curled and thumb_extended
    
    def _get_thumb_direction(self, landmarks) -> Optional[str]:
        """Determine if thumb is pointing left or right relative to hand.
        
        Uses thumb tip position relative to index MCP (palm center reference).
        """
        thumb_tip = landmarks[THUMB_TIP]
        index_mcp = landmarks[INDEX_MCP]
        wrist = landmarks[WRIST]
        
        # Calculate hand size for normalization
        hand_size = math.sqrt(
            (index_mcp.x - wrist.x)**2 + (index_mcp.y - wrist.y)**2
        )
        if hand_size < 0.01:
            return None
            
        # Horizontal offset of thumb tip from index MCP
        # In camera view: positive x = right side of image
        horizontal_offset = (thumb_tip.x - index_mcp.x) / hand_size
        
        # Threshold for direction detection
        if horizontal_offset > self.threshold:
            return 'right'
        elif horizontal_offset < -self.threshold:
            return 'left'
        return None
        
    def update(self, landmarks: Optional[List], current_time: float) -> Optional[str]:
        """Update state and return skip action if triggered.
        
        Returns:
            'next', 'prev', or None
        """
        if landmarks is None:
            self._is_active = False
            self._direction = None
            return None
            
        # Check cooldown
        if current_time - self._last_trigger_time < self.cooldown:
            return None
            
        # Check if making fist with thumb extended
        if not self._is_fist_with_thumb(landmarks):
            self._is_active = False
            self._direction = None
            return None
            
        # Get thumb direction
        direction = self._get_thumb_direction(landmarks)
        if direction is None:
            self._is_active = False
            self._direction = None
            return None
            
        self._is_active = True
        self._direction = direction
        
        # Trigger action
        self._last_trigger_time = current_time
        
        if direction == 'right':
            return 'next'
        elif direction == 'left':
            return 'prev'
        return None
    
    @property
    def is_active(self) -> bool:
        return self._is_active
    
    @property
    def direction(self) -> Optional[str]:
        return self._direction

class LowPassFilter:
    """Simple exponential low-pass filter for real-time signal smoothing."""
    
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
    """One Euro Filter for adaptive real-time noise reduction."""
    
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
    
    def set_params(self, min_cutoff: float, beta: float):
        """Update filter parameters (for switching between normal/drag mode)."""
        self.min_cutoff = min_cutoff
        self.beta = beta
    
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
    """Two-dimensional One Euro Filter with position prediction for (x, y) coordinates."""
    
    def __init__(
        self, 
        min_cutoff: float = 1.0, 
        beta: float = 0.007, 
        d_cutoff: float = 1.0
    ):
        self._filter_x = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._filter_y = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._default_min_cutoff = min_cutoff
        self._default_beta = beta
        
        # Velocity tracking for position prediction
        self._prev_x: Optional[float] = None
        self._prev_y: Optional[float] = None
        self._prev_time: Optional[float] = None
        self._velocity_x: float = 0.0
        self._velocity_y: float = 0.0
    
    def reset(self):
        """Clear filter state."""
        self._filter_x.reset()
        self._filter_y.reset()
        self._prev_x = None
        self._prev_y = None
        self._prev_time = None
        self._velocity_x = 0.0
        self._velocity_y = 0.0
    
    def set_drag_mode(self, drag_mode: bool):
        """Switch between normal and drag smoothing parameters.
        
        During drag, we use less smoothing for more responsive cursor movement.
        This prevents the cursor from lagging behind during drag operations.
        
        Args:
            drag_mode: True for drag (more responsive), False for normal
        """
        if drag_mode:
            # More responsive during drag
            self._filter_x.set_params(ONE_EURO_DRAG_MIN_CUTOFF, ONE_EURO_DRAG_BETA)
            self._filter_y.set_params(ONE_EURO_DRAG_MIN_CUTOFF, ONE_EURO_DRAG_BETA)
        else:
            # Normal smoothing
            self._filter_x.set_params(self._default_min_cutoff, self._default_beta)
            self._filter_y.set_params(self._default_min_cutoff, self._default_beta)
    
    def filter(
        self, 
        x: float, 
        y: float, 
        timestamp: Optional[float] = None
    ) -> Tuple[float, float]:
        """Filter 2D coordinates with position prediction."""
        if timestamp is None:
            timestamp = time.time()
        
        # Apply One Euro Filter
        fx = self._filter_x.filter(x, timestamp)
        fy = self._filter_y.filter(y, timestamp)
        
        # Update velocity estimate (smoothed)
        if self._prev_x is not None and self._prev_time is not None:
            dt = timestamp - self._prev_time
            if dt > 0.001:
                alpha = 0.3  # Velocity smoothing
                inst_vx = (fx - self._prev_x) / dt
                inst_vy = (fy - self._prev_y) / dt
                self._velocity_x = alpha * inst_vx + (1 - alpha) * self._velocity_x
                self._velocity_y = alpha * inst_vy + (1 - alpha) * self._velocity_y
        
        self._prev_x, self._prev_y, self._prev_time = fx, fy, timestamp
        
        # Position prediction (reduces perceived latency)
        predicted_x = max(0.0, min(1.0, fx + self._velocity_x * PREDICTION_TIME))
        predicted_y = max(0.0, min(1.0, fy + self._velocity_y * PREDICTION_TIME))
        
        return (predicted_x, predicted_y)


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
        """Process a single frame and extract pointer position."""
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        self._frame_timestamp_ms += 33
        
        result = self.landmarker.detect_for_video(mp_image, self._frame_timestamp_ms)
        
        if not result.hand_landmarks:
            return None, None
        
        hand_landmarks = result.hand_landmarks[0]
        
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
    """Draw hand landmarks on frame for debugging.
    
    Enhanced with interpolated points between landmarks for denser
    visualization like Apple Vision Pro (21 landmarks + interpolation).
    """
    # All finger connections
    connections = [
        # Thumb
        (0, 1), (1, 2), (2, 3), (3, 4),
        # Index
        (0, 5), (5, 6), (6, 7), (7, 8),
        # Middle
        (0, 9), (9, 10), (10, 11), (11, 12),
        # Ring  
        (0, 13), (13, 14), (14, 15), (15, 16),
        # Pinky
        (0, 17), (17, 18), (18, 19), (19, 20),
        # Palm connections
        (5, 9), (9, 13), (13, 17),
    ]
    
    # Draw connections with interpolated midpoints
    for start_idx, end_idx in connections:
        start = landmarks[start_idx]
        end = landmarks[end_idx]
        
        start_x = int(start.x * frame_width)
        start_y = int(start.y * frame_height)
        end_x = int(end.x * frame_width)
        end_y = int(end.y * frame_height)
        
        # Draw main line
        cv2.line(frame, (start_x, start_y), (end_x, end_y), (0, 255, 0), 2)
        
        # Draw interpolated midpoint for denser tracking
        mid_x = (start_x + end_x) // 2
        mid_y = (start_y + end_y) // 2
        cv2.circle(frame, (mid_x, mid_y), 3, (0, 200, 200), -1)  # Cyan midpoints
    
    # Draw main landmarks (larger, blue)
    for i, landmark in enumerate(landmarks):
        x = int(landmark.x * frame_width)
        y = int(landmark.y * frame_height)
        
        # Fingertips are larger
        if i in [4, 8, 12, 16, 20]:
            cv2.circle(frame, (x, y), 7, (255, 100, 0), -1)  # Orange fingertips
            cv2.circle(frame, (x, y), 7, (255, 255, 255), 1)  # White outline
        else:
            cv2.circle(frame, (x, y), 5, (255, 0, 0), -1)  # Blue joints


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
# CURSOR CONTROLLER (with click and drag support)
# =============================================================================

class CursorController:
    """Controls system cursor with dead zone, click, and drag support."""
    
    def __init__(self, dead_zone_pixels: int = 3):
        self.mouse = MouseController()
        self.dead_zone = dead_zone_pixels
        self._last_x: Optional[int] = None
        self._last_y: Optional[int] = None
        self._is_button_down = False
    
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
    
    def mouse_down(self):
        """Press left mouse button (for click or drag start)."""
        if not self._is_button_down:
            self.mouse.press(Button.left)
            self._is_button_down = True
    
    def mouse_up(self):
        """Release left mouse button (for click or drag end)."""
        if self._is_button_down:
            self.mouse.release(Button.left)
            self._is_button_down = False
    
    def click(self):
        """Perform a single left click using direct CGEvent (faster than pynput).
        
        CGEvent provides lower latency on macOS by bypassing pynput overhead.
        Critical: Warp cursor first, then delay between down/up ensures apps register.
        """
        try:
            from Quartz import (
                CGEventCreateMouseEvent, CGEventPost, 
                kCGEventLeftMouseDown, kCGEventLeftMouseUp,
                kCGHIDEventTap, CGEventSetIntegerValueField,
                kCGMouseEventClickState, CGEventSetFlags,
                CGWarpMouseCursorPosition
            )
            from Quartz.CoreGraphics import CGPointMake
            import time as time_module
            
            # Get current mouse position
            pos = self.mouse.position
            point = CGPointMake(float(pos[0]), float(pos[1]))
            
            # CRITICAL: Warp cursor to ensure position is set for focused app
            CGWarpMouseCursorPosition(point)
            time_module.sleep(0.005)  # 5ms settle time
            
            # Create and post mouse down event
            mouse_down = CGEventCreateMouseEvent(None, kCGEventLeftMouseDown, point, 0)
            CGEventSetIntegerValueField(mouse_down, kCGMouseEventClickState, 1)
            CGEventSetFlags(mouse_down, 0)  # Clear any modifier flags
            CGEventPost(kCGHIDEventTap, mouse_down)
            
            # CRITICAL: Longer delay for apps to register the mouse down
            time_module.sleep(0.020)  # 20ms delay (increased from 10ms)
            
            # Create and post mouse up event
            mouse_up = CGEventCreateMouseEvent(None, kCGEventLeftMouseUp, point, 0)
            CGEventSetIntegerValueField(mouse_up, kCGMouseEventClickState, 1)
            CGEventSetFlags(mouse_up, 0)  # Clear any modifier flags
            CGEventPost(kCGHIDEventTap, mouse_up)
            
        except ImportError:
            # Fallback to pynput if Quartz not available
            self.mouse.click(Button.left, 1)
    
    def double_click(self):
        """Perform a double-click using direct CGEvent.
        
        Uses clickState=2 for second click to register as proper double-click.
        Critical: Warp cursor first, proper timing between clicks.
        """
        try:
            from Quartz import (
                CGEventCreateMouseEvent, CGEventPost, 
                kCGEventLeftMouseDown, kCGEventLeftMouseUp,
                kCGHIDEventTap, CGEventSetIntegerValueField,
                kCGMouseEventClickState, CGEventSetFlags,
                CGWarpMouseCursorPosition
            )
            from Quartz.CoreGraphics import CGPointMake
            import time as time_module
            
            pos = self.mouse.position
            point = CGPointMake(float(pos[0]), float(pos[1]))
            
            # Warp cursor to ensure position
            CGWarpMouseCursorPosition(point)
            time_module.sleep(0.005)
            
            # First click (clickState=1)
            down1 = CGEventCreateMouseEvent(None, kCGEventLeftMouseDown, point, 0)
            CGEventSetIntegerValueField(down1, kCGMouseEventClickState, 1)
            CGEventSetFlags(down1, 0)
            CGEventPost(kCGHIDEventTap, down1)
            time_module.sleep(0.015)
            
            up1 = CGEventCreateMouseEvent(None, kCGEventLeftMouseUp, point, 0)
            CGEventSetIntegerValueField(up1, kCGMouseEventClickState, 1)
            CGEventSetFlags(up1, 0)
            CGEventPost(kCGHIDEventTap, up1)
            
            # Brief pause between clicks
            time_module.sleep(0.030)
            
            # Second click (clickState=2 for double-click)
            down2 = CGEventCreateMouseEvent(None, kCGEventLeftMouseDown, point, 0)
            CGEventSetIntegerValueField(down2, kCGMouseEventClickState, 2)
            CGEventSetFlags(down2, 0)
            CGEventPost(kCGHIDEventTap, down2)
            time_module.sleep(0.015)
            
            up2 = CGEventCreateMouseEvent(None, kCGEventLeftMouseUp, point, 0)
            CGEventSetIntegerValueField(up2, kCGMouseEventClickState, 2)
            CGEventSetFlags(up2, 0)
            CGEventPost(kCGHIDEventTap, up2)
            
        except ImportError:
            # Fallback to pynput
            self.mouse.click(Button.left, 2)
    
    def scroll(self, dx: float, dy: float):
        """Scroll by delta amount using direct CGEvent for smooth scrolling.
        
        Uses CGEvent for macOS native scroll feel with momentum-like behavior.
        Natural scrolling: dragging up scrolls content up.
        
        Args:
            dx: Horizontal scroll delta (positive = scroll right)
            dy: Vertical scroll delta (positive = scroll up)
        """
        try:
            from Quartz import (
                CGEventCreateScrollWheelEvent, CGEventPost,
                kCGScrollEventUnitPixel, kCGHIDEventTap
            )
            
            # Scale sensitivity for smooth scroll feel
            # Higher values = faster scroll, lower = more precise
            scroll_sensitivity = 5.0
            
            # Apply smooth scaling with slight exponential curve for natural feel
            # Small movements = precise, large movements = faster scroll
            raw_dx = dx * scroll_sensitivity
            raw_dy = -dy * scroll_sensitivity  # Invert for natural scrolling
            
            # Apply subtle exponential curve for responsiveness
            sign_dx = 1 if raw_dx >= 0 else -1
            sign_dy = 1 if raw_dy >= 0 else -1
            scroll_dx = int(sign_dx * (abs(raw_dx) ** 1.1))
            scroll_dy = int(sign_dy * (abs(raw_dy) ** 1.1))
            
            if scroll_dx != 0 or scroll_dy != 0:
                # Use CGEvent for smoother native scroll
                scroll_event = CGEventCreateScrollWheelEvent(
                    None, 
                    kCGScrollEventUnitPixel, 
                    2,  # Number of axes
                    scroll_dy,  # Vertical
                    scroll_dx   # Horizontal
                )
                CGEventPost(kCGHIDEventTap, scroll_event)
                
        except ImportError:
            # Fallback to pynput
            scroll_sensitivity = 5.0
            scroll_dx = int(dx * scroll_sensitivity)
            scroll_dy = int(-dy * scroll_sensitivity)
            if scroll_dx != 0 or scroll_dy != 0:
                self.mouse.scroll(scroll_dx, scroll_dy)
    
    def right_click(self):
        """Perform a single right click using direct CGEvent (faster than pynput).
        
        Critical: Small delay between down/up ensures apps register the click.
        """
        try:
            from Quartz import (
                CGEventCreateMouseEvent, CGEventPost, 
                kCGEventRightMouseDown, kCGEventRightMouseUp,
                kCGHIDEventTap, CGEventSetIntegerValueField,
                kCGMouseEventClickState, CGEventSetFlags,
                CGWarpMouseCursorPosition
            )
            from Quartz.CoreGraphics import CGPointMake
            import time as time_module
            
            pos = self.mouse.position
            point = CGPointMake(float(pos[0]), float(pos[1]))
            
            # CRITICAL: Warp cursor to ensure position is set for focused app
            CGWarpMouseCursorPosition(point)
            time_module.sleep(0.005)  # 5ms settle time
            
            mouse_down = CGEventCreateMouseEvent(None, kCGEventRightMouseDown, point, 1)
            CGEventSetIntegerValueField(mouse_down, kCGMouseEventClickState, 1)
            CGEventSetFlags(mouse_down, 0)  # Clear any modifier flags
            CGEventPost(kCGHIDEventTap, mouse_down)
            
            # CRITICAL: Longer delay for apps to register the mouse down
            time_module.sleep(0.020)  # 20ms delay (increased from 10ms)
            
            mouse_up = CGEventCreateMouseEvent(None, kCGEventRightMouseUp, point, 1)
            CGEventSetIntegerValueField(mouse_up, kCGMouseEventClickState, 1)
            CGEventSetFlags(mouse_up, 0)  # Clear any modifier flags
            CGEventPost(kCGHIDEventTap, mouse_up)
            
        except ImportError:
            self.mouse.click(Button.right, 1)
    
    def switch_space_left(self):
        """Switch to left Space/Desktop using Control+Left Arrow.
        
        Uses CGEvent for reliable keyboard simulation on macOS.
        """
        try:
            import subprocess
            
            # Use AppleScript via osascript for reliable Mission Control integration
            # System Events keystroke is more reliable than CGEvent for hotkeys
            script = '''
            tell application "System Events"
                key code 123 using control down
            end tell
            '''
            subprocess.run(['osascript', '-e', script], capture_output=True)
            
        except Exception as e:
            print(f"Failed to switch space left: {e}")
    
    def switch_space_right(self):
        """Switch to right Space/Desktop using Control+Right Arrow.
        
        Uses AppleScript via osascript for reliable Mission Control integration.
        """
        try:
            import subprocess
            
            # Use AppleScript via osascript for reliable Mission Control integration
            script = '''
            tell application "System Events"
                key code 124 using control down
            end tell
            '''
            subprocess.run(['osascript', '-e', script], capture_output=True)
            
        except Exception as e:
            print(f"Failed to switch space right: {e}")
            
    def volume_up(self):
        """Increase system volume using pynput Media Keys.
        
        Triggers native macOS bezel (HUD).
        """
        try:
            from pynput.keyboard import Key, Controller
            keyboard = Controller()
            keyboard.press(Key.media_volume_up)
            keyboard.release(Key.media_volume_up)
        except Exception as e:
            print(f"Failed to increase volume: {e}")

    def volume_down(self):
        """Decrease system volume using pynput Media Keys.
        
        Triggers native macOS bezel (HUD).
        """
        try:
            from pynput.keyboard import Key, Controller
            keyboard = Controller()
            keyboard.press(Key.media_volume_down)
            keyboard.release(Key.media_volume_down)
        except Exception as e:
            print(f"Failed to decrease volume: {e}")
    
    def media_next(self):
        """Skip to next track using pynput Media Keys."""
        try:
            from pynput.keyboard import Key, Controller
            keyboard = Controller()
            keyboard.press(Key.media_next)
            keyboard.release(Key.media_next)
        except Exception as e:
            print(f"Failed to skip next: {e}")
    
    def media_prev(self):
        """Skip to previous track using pynput Media Keys."""
        try:
            from pynput.keyboard import Key, Controller
            keyboard = Controller()
            keyboard.press(Key.media_previous)
            keyboard.release(Key.media_previous)
        except Exception as e:
            print(f"Failed to skip prev: {e}")
    
    @property
    def is_button_down(self) -> bool:
        """Whether mouse button is currently pressed."""
        return self._is_button_down
    
    def reset(self):
        """Reset dead zone state (call when tracking is lost)."""
        self._last_x = None
        self._last_y = None
        # Release button if pressed
        if self._is_button_down:
            self.mouse_up()


# =============================================================================
# DEBUG VISUALIZATION
# =============================================================================

def draw_pinch_indicator(
    frame: np.ndarray, 
    landmarks: List,
    pinch_state: PinchState,
    pinch_distance: float,
    hold_progress: float,
    frame_width: int, 
    frame_height: int
):
    """Draw pinch indicator circle at the midpoint between thumb and index.
    
    Colors:
    - Green: HOVER (ready to interact)
    - Yellow: HOLD_PENDING (might become drag)
    - Red: DRAGGING (actively dragging)
    - Orange: RELEASE (transitioning)
    - Cyan: PINCH_DOWN (debouncing)
    """
    thumb = landmarks[THUMB_TIP]
    index = landmarks[INDEX_TIP]
    
    mid_x = int((thumb.x + index.x) / 2 * frame_width)
    mid_y = int((thumb.y + index.y) / 2 * frame_height)
    
    # Choose color and size based on state
    if pinch_state == PinchState.DRAGGING:
        color = (0, 0, 255)      # Red - dragging
        radius = 25
    elif pinch_state == PinchState.HOLD_PENDING:
        color = (0, 255, 255)    # Yellow - pending (might drag)
        # Radius grows with hold progress
        radius = int(12 + 13 * hold_progress)
    elif pinch_state == PinchState.PINCH_DOWN:
        color = (255, 255, 0)    # Cyan - debouncing
        radius = 10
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
    
    # For HOLD_PENDING, draw progress arc
    if pinch_state == PinchState.HOLD_PENDING and hold_progress > 0:
        angle = int(360 * hold_progress)
        cv2.ellipse(frame, (mid_x, mid_y), (radius + 5, radius + 5), 
                   -90, 0, angle, (0, 255, 255), 3)
    
    # Draw line between thumb and index
    thumb_pt = (int(thumb.x * frame_width), int(thumb.y * frame_height))
    index_pt = (int(index.x * frame_width), int(index.y * frame_height))
    line_color = color if pinch_state in (PinchState.DRAGGING, PinchState.HOLD_PENDING) else (200, 200, 200)
    cv2.line(frame, thumb_pt, index_pt, line_color, 2)


def draw_middle_pinch_indicator(
    frame: np.ndarray, 
    landmarks: List,
    is_pinching: bool,
    frame_width: int, 
    frame_height: int
):
    """Draw pinch indicator for MIDDLE finger (right-click).
    
    Colors:
    - Cyan: Ready (not pinching)
    - Magenta: Pinching (detecting right-click)
    """
    thumb = landmarks[THUMB_TIP]
    middle = landmarks[MIDDLE_TIP]
    
    mid_x = int((thumb.x + middle.x) / 2 * frame_width)
    mid_y = int((thumb.y + middle.y) / 2 * frame_height)
    
    # Choose color based on pinch state
    if is_pinching:
        color = (255, 0, 255)    # Magenta - pinching (right-click detecting)
        radius = 15
    else:
        color = (255, 255, 0)    # Cyan - ready
        radius = 8
    
    # Draw filled circle at pinch midpoint
    cv2.circle(frame, (mid_x, mid_y), radius, color, -1)
    
    # Draw outline
    cv2.circle(frame, (mid_x, mid_y), radius, (255, 255, 255), 2)
    
    # Draw line between thumb and middle finger
    thumb_pt = (int(thumb.x * frame_width), int(thumb.y * frame_height))
    middle_pt = (int(middle.x * frame_width), int(middle.y * frame_height))
    line_color = color if is_pinching else (180, 180, 180)
    cv2.line(frame, thumb_pt, middle_pt, line_color, 2)


def draw_swipe_indicator(
    frame: np.ndarray, 
    landmarks: List,
    is_active: bool,
    frame_width: int, 
    frame_height: int
):
    """Draw visual indicator for swipe gesture (index + middle finger together).
    
    Shows a purple indicator between index and middle fingertips when
    they are close enough to activate swipe gesture.
    """
    index_tip = landmarks[INDEX_TIP]
    middle_tip = landmarks[MIDDLE_TIP]
    
    # Calculate midpoint between index and middle fingertips
    mid_x = int((index_tip.x + middle_tip.x) / 2 * frame_width)
    mid_y = int((index_tip.y + middle_tip.y) / 2 * frame_height)
    
    # Calculate positions
    index_pt = (int(index_tip.x * frame_width), int(index_tip.y * frame_height))
    middle_pt = (int(middle_tip.x * frame_width), int(middle_tip.y * frame_height))
    
    if is_active:
        # Purple indicator when fingers are together (swipe active)
        color = (255, 0, 255)  # Purple/Magenta
        radius = 12
        
        # Draw filled circle at midpoint
        cv2.circle(frame, (mid_x, mid_y), radius, color, -1)
        cv2.circle(frame, (mid_x, mid_y), radius, (255, 255, 255), 2)
        
        # Draw arrows to indicate swipe direction
        arrow_len = 30
        cv2.arrowedLine(frame, (mid_x - 5, mid_y), (mid_x - arrow_len, mid_y), (255, 200, 255), 2, tipLength=0.3)
        cv2.arrowedLine(frame, (mid_x + 5, mid_y), (mid_x + arrow_len, mid_y), (255, 200, 255), 2, tipLength=0.3)
        
        # Draw line between index and middle
        cv2.line(frame, index_pt, middle_pt, color, 3)
        
        # Label
        cv2.putText(frame, "SWIPE", (mid_x - 25, mid_y - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 255), 2)
    else:
        # Light indicator when fingers are apart
        cv2.line(frame, index_pt, middle_pt, (150, 150, 150), 1)


def draw_volume_indicator(
    frame: np.ndarray, 
    landmarks: List,
    is_active: bool,
    progress: float,
    frame_width: int, 
    frame_height: int
):
    """Draw visual indicator for volume gesture (circular motion).
    
    Shows a circular dial around the index finger.
    """
    index_tip = landmarks[INDEX_TIP]
    cx, cy = int(index_tip.x * frame_width), int(index_tip.y * frame_height)
    
    if is_active:
        # Draw dynamic dial
        radius = 30
        
        # Background ring
        cv2.circle(frame, (cx, cy), radius, (100, 100, 100), 2)
        
        # Progress arc
        start_angle = -90
        end_angle = start_angle + int(progress * 360)
        
        color = (0, 255, 255) if progress > 0 else (255, 100, 0)
        
        # Draw arc
        cv2.ellipse(frame, (cx, cy), (radius, radius), 0, start_angle, end_angle, color, 4)
        
        # Label
        label = "VOL +" if progress > 0 else "VOL -"
        cv2.putText(frame, label, (cx - 25, cy - 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    else:
        # Subtle hint when not active? No to avoid clutter.
        pass


# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main():
    """Main application entry point.
    
    Opens webcam, tracks hand, moves cursor, handles click and drag.
    Press 'q' in the debug window to quit.
    """
    print("=" * 60)
    print("AirTouch - Hand Tracking Cursor Control + Click + Drag")
    print("=" * 60)
    print()
    print("Controls:")
    print("  - Move your index finger to control the cursor")
    print("  - Quick pinch + release = left click")
    print("  - Pinch and hold (>400ms) = drag")
    print("  - Release pinch to drop")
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
        freeze_time=CURSOR_FREEZE_TIME,
        hold_threshold=HOLD_THRESHOLD
    )
    
    print("Initializing right-click detector...")
    right_click_detector = RightClickDetector(
        pinch_threshold=PINCH_THRESHOLD,
        release_threshold=RELEASE_THRESHOLD,
        cooldown_time=CLICK_COOLDOWN_TIME
    )
    
    print("Initializing swipe detector...")
    swipe_detector = SwipeDetector(
        finger_threshold=FINGER_TOGETHER_THRESHOLD,
        swipe_distance=SWIPE_TRIGGER_DISTANCE,
        cooldown=SWIPE_COOLDOWN
    )
    
    print("Initializing volume gesture detector...")
    volume_detector = VolumeGestureDetector(
        history_size=VOLUME_GESTURE_HISTORY,
        min_radius=VOLUME_MIN_RADIUS,
        angle_threshold=VOLUME_ANGLE_THRESHOLD,
        cooldown=VOLUME_COOLDOWN
    )
    
    print("Initializing thumb skip detector...")
    thumb_skip_detector = ThumbSkipDetector(
        threshold=THUMB_SKIP_THRESHOLD,
        cooldown=THUMB_SKIP_COOLDOWN
    )
    
    # Initialize performance management
    print("Initializing adaptive throttler...")
    throttler = AdaptiveThrottler(
        target_fps=TARGET_PROCESSING_FPS,
        idle_fps=IDLE_PROCESSING_FPS,
        idle_transition_time=IDLE_TRANSITION_TIME,
        active_transition_frames=ACTIVE_TRANSITION_FRAMES
    )
    
    print("Initializing performance monitor...")
    perf_monitor = PerformanceMonitor(window_seconds=2.0)
    
    print()
    print(f"Performance settings:")
    print(f"  - Active mode: {TARGET_PROCESSING_FPS} FPS")
    print(f"  - Idle mode: {IDLE_PROCESSING_FPS} FPS (after {IDLE_TRANSITION_TIME}s without hand)")
    print()
    print("Starting main loop... (press 'q' to quit)")
    print()
    
    # Tracking state
    hand_detected = False
    hand_loss_counter = 0  # Grace period counter - delays "Hand lost" message
    filtered_x, filtered_y = 0.5, 0.5
    click_count = 0
    right_click_count = 0
    double_click_count = 0
    swipe_count = 0
    drag_count = 0
    was_dragging = False
    was_idle = False
    last_click_time = 0.0  # For double-click detection
    
    # Cached last landmarks for reuse when skipping frames
    last_landmarks = None
    last_pointer = None
    
    try:
        while not _shutdown_requested:
            # Start frame timing
            perf_monitor.frame_start()
            loop_start = time.time()
            
            ret, frame = cap.read()
            if not ret:
                print("Warning: Failed to capture frame")
                continue
            
            # Flip horizontally for natural "mirror" control
            frame = cv2.flip(frame, 1)
            
            current_time = time.time()
            
            # Adaptive throttling: decide whether to process this frame
            # This is the key optimization - skip frames to reduce CPU
            should_process = throttler.should_process_frame(current_time)
            
            pointer = None
            landmarks = None
            process_time = 0.0
            
            if should_process:
                # Heavy processing - only when throttler allows
                process_start = time.time()
                
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Track hand and get pointer position + landmarks
                pointer, landmarks = hand_tracker.process_frame(frame_rgb)
                
                # Cache results for reuse in skipped frames
                last_pointer = pointer
                last_landmarks = landmarks
                
                process_time = time.time() - process_start
                
                # GESTURE MUTUAL EXCLUSION
                # Only allow ONE gesture at a time based on which finger is closer
                # This prevents cross-detection when pinching one finger affects others
                
                action = PinchAction()  # Default: no action
                should_check_right_click = False
                
                if landmarks is not None:
                    # Calculate distances from thumb to each finger
                    thumb = landmarks[THUMB_TIP]
                    index = landmarks[INDEX_TIP]
                    middle = landmarks[MIDDLE_TIP]
                    
                    # Hand size for normalization
                    wrist = landmarks[WRIST]
                    index_mcp = landmarks[INDEX_MCP]
                    dx_h = index_mcp.x - wrist.x
                    dy_h = index_mcp.y - wrist.y
                    hand_size = math.sqrt(dx_h*dx_h + dy_h*dy_h)
                    if hand_size < 0.01:
                        hand_size = 0.01
                    
                    # Thumb-Index distance
                    dx_i = index.x - thumb.x
                    dy_i = index.y - thumb.y
                    thumb_index_dist = math.sqrt(dx_i*dx_i + dy_i*dy_i) / hand_size
                    
                    # Thumb-Middle distance
                    dx_m = middle.x - thumb.x
                    dy_m = middle.y - thumb.y
                    thumb_middle_dist = math.sqrt(dx_m*dx_m + dy_m*dy_m) / hand_size
                    
                    # MUTUAL EXCLUSION: Only allow gesture for the CLOSER finger
                    # Also check that the OTHER finger is far enough (guard distance)
                    if thumb_index_dist < thumb_middle_dist:
                        # Index is closer - check for left-click
                        if thumb_middle_dist > GUARD_THRESHOLD:
                            # Middle finger is far enough, allow left-click
                            action = pinch_detector.update(landmarks, current_time)
                        else:
                            # Both fingers too close - skip to avoid confusion
                            pass
                    else:
                        # Middle is closer - check for right-click
                        if thumb_index_dist > GUARD_THRESHOLD:
                            # Index finger is far enough, allow right-click
                            should_check_right_click = True
                        else:
                            # Both fingers too close - skip
                            pass
                
                # Check for right-click (thumb + middle finger)
                if should_check_right_click and right_click_detector.update(landmarks, current_time):
                    cursor.right_click()
                    right_click_count += 1
                    print(f"Right-click #{right_click_count}")
                
                # Check for swipe gesture (index + middle finger together → swipe)
                swipe_direction = swipe_detector.update(landmarks, current_time)
                if swipe_direction == 'left':
                    cursor.switch_space_left()
                    swipe_count += 1
                    print(f"Swipe Left #{swipe_count} (Switch Desktop)")
                elif swipe_direction == 'right':
                    cursor.switch_space_right()
                    swipe_count += 1
                    print(f"Swipe Right #{swipe_count} (Switch Desktop)")
                
                # Check for volume gesture (circular motion)
                # Only check if not swiping/pinching to avoid conflict
                if not swipe_detector.is_active and not pinch_detector.is_dragging:
                    volume_action = volume_detector.update(landmarks, current_time)
                    if volume_action == 'up':
                        cursor.volume_up()
                        print("Volume UP")
                    elif volume_action == 'down':
                        cursor.volume_down()
                        print("Volume DOWN")
                else:
                    # Reset volume detector if other gestures active
                    volume_detector.update(None, current_time)
                
                # Check for thumb skip gesture (fist + thumb extended left/right)
                # Only check if not doing other gestures
                if not swipe_detector.is_active and not pinch_detector.is_dragging:
                    skip_action = thumb_skip_detector.update(landmarks, current_time)
                    if skip_action == 'next':
                        cursor.media_next()
                        print("Media: NEXT TRACK ⏭")
                    elif skip_action == 'prev':
                        cursor.media_prev()
                        print("Media: PREV TRACK ⏮")
            else:
                # Reuse cached results from last processed frame
                pointer = last_pointer
                landmarks = last_landmarks
                # FIX 1: Don't update state machine on skipped frames
                # Just return no-action to preserve timing integrity
                action = PinchAction()
            
            # Update throttler's idle/active state based on detection
            hand_present = pointer is not None
            throttler.update_hand_state(hand_present, current_time)
            
            # Log idle mode transitions
            if throttler.is_idle != was_idle:
                if throttler.is_idle:
                    print(f"Entering idle mode ({IDLE_PROCESSING_FPS} FPS)")
                else:
                    print(f"Exiting idle mode ({TARGET_PROCESSING_FPS} FPS)")
                was_idle = throttler.is_idle
            
            # Handle mouse button actions
            if action.mouse_down:
                cursor.mouse_down()
            
            if action.mouse_up:
                cursor.mouse_up()
                if action.is_click:
                    # Check for double-click: second tap within DOUBLE_CLICK_WINDOW
                    time_since_last_click = current_time - last_click_time
                    if time_since_last_click <= DOUBLE_CLICK_WINDOW and last_click_time > 0:
                        # Double-click detected!
                        cursor.double_click()
                        double_click_count += 1
                        print(f"Double-click #{double_click_count}")
                        last_click_time = 0.0  # Reset to prevent triple-click
                    else:
                        # Single click - record time for potential double-click
                        cursor.click()
                        click_count += 1
                        print(f"Left-click #{click_count}")
                        last_click_time = current_time
                elif was_dragging:
                    drag_count += 1
                    print(f"Drag #{drag_count} complete")
                    last_click_time = 0.0  # Reset double-click timer after drag
            
            # Track drag state for smoothing adjustment
            is_dragging = pinch_detector.is_dragging
            if is_dragging != was_dragging:
                # Smoothing mode changed
                position_filter.set_drag_mode(is_dragging)
                if is_dragging:
                    print(f"Drag started...")
            was_dragging = is_dragging
            
            if pointer is not None:
                norm_x, norm_y = pointer
                
                # Apply One Euro Filter (params adjusted based on drag mode)
                filtered_x, filtered_y = position_filter.filter(
                    norm_x, norm_y, current_time
                )
                
                # Map to screen coordinates
                screen_x, screen_y = coord_mapper.map(filtered_x, filtered_y)
                
                # Cursor behavior depends on state:
                # - DRAGGING + vertical movement: Scroll (for scrolling pages)
                # - DRAGGING + horizontal movement: Mouse drag (for text selection)
                # - Otherwise: Move cursor unless frozen
                if is_dragging:
                    # Calculate delta from position change
                    if hasattr(cursor, '_scroll_prev_x') and cursor._scroll_prev_x is not None:
                        delta_x = filtered_x - cursor._scroll_prev_x
                        delta_y = filtered_y - cursor._scroll_prev_y
                        
                        # Scale to screen units
                        pixel_dx = delta_x * coord_mapper.screen_w
                        pixel_dy = delta_y * coord_mapper.screen_h
                        
                        # Detect primary direction
                        is_primarily_horizontal = abs(pixel_dx) > abs(pixel_dy) * 1.5
                        
                        if is_primarily_horizontal:
                            # Horizontal drag = mouse drag (for text selection, window resize)
                            # Hold button down and move cursor
                            if not cursor.is_button_down:
                                cursor.mouse_down()
                            cursor.move_to(screen_x, screen_y)
                        else:
                            # Vertical movement = scroll
                            # Release button if it was down
                            if cursor.is_button_down:
                                cursor.mouse_up()
                            cursor.scroll(pixel_dx, pixel_dy)
                    
                    cursor._scroll_prev_x = filtered_x
                    cursor._scroll_prev_y = filtered_y
                elif not pinch_detector.should_freeze_cursor:
                    cursor.move_to(screen_x, screen_y)
                    # Reset scroll tracking when not dragging
                    cursor._scroll_prev_x = None
                    cursor._scroll_prev_y = None
                
                if not hand_detected:
                    print("Hand detected - cursor control active")
                    hand_detected = True
                    hand_loss_counter = 0  # Reset grace period counter
            else:
                # Hand not detected - use grace period to prevent flickering
                hand_loss_counter += 1
                
                # Use last known landmarks during grace period
                if hand_loss_counter <= HAND_LOSS_GRACE_FRAMES and last_landmarks is not None:
                    # Continue with cached landmarks during grace period
                    landmarks = last_landmarks
                elif hand_detected and hand_loss_counter > HAND_LOSS_GRACE_FRAMES:
                    print("Hand lost - cursor control paused")
                    hand_detected = False
                    position_filter.reset()
                    cursor.reset()
                    # Reset pinch detector and release mouse if needed
                    release_action = pinch_detector.reset()
                    if release_action.mouse_up:
                        cursor.mouse_up()
                        print("Drag cancelled (hand lost)")
            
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
                    
                    # Draw pinch indicator (left-click: thumb + index)
                    draw_pinch_indicator(
                        frame, landmarks, 
                        pinch_detector.state,
                        pinch_detector.normalized_distance,
                        pinch_detector.hold_progress,
                        actual_width, actual_height
                    )
                    
                    # Draw middle finger pinch indicator (right-click: thumb + middle)
                    draw_middle_pinch_indicator(
                        frame, landmarks,
                        right_click_detector.is_pinching,
                        actual_width, actual_height
                    )
                    
                    # Draw swipe indicator (index + middle finger together)
                    draw_swipe_indicator(
                        frame, landmarks,
                        swipe_detector.is_active,
                        actual_width, actual_height
                    )
                    
                    # Draw volume indicator (circular motion)
                    draw_volume_indicator(
                        frame, landmarks,
                        volume_detector.is_active,
                        volume_detector.progress,
                        actual_width, actual_height
                    )
                
                # Draw status text
                status = "Hand: DETECTED" if hand_detected else "Hand: SEARCHING..."
                cv2.putText(frame, status, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, 
                           (0, 255, 0) if hand_detected else (0, 0, 255), 2)
                
                # Draw performance stats (from monitor)
                stats = perf_monitor.get_stats()
                mode_text = "IDLE" if throttler.is_idle else "ACTIVE"
                mode_color = (0, 165, 255) if throttler.is_idle else (0, 255, 0)
                cv2.putText(frame, f"Mode: {mode_text} ({stats['processing_fps']:.1f} FPS)", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, mode_color, 2)
                cv2.putText(frame, f"Latency: {stats['avg_latency_ms']:.0f}ms", 
                           (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
                
                # Draw pinch state info
                state_name = pinch_detector.state.name
                if pinch_detector.state == PinchState.DRAGGING:
                    state_color = (0, 0, 255)  # Red for dragging
                elif pinch_detector.state == PinchState.HOLD_PENDING:
                    state_color = (0, 255, 255)  # Yellow
                else:
                    state_color = (255, 255, 255)
                cv2.putText(frame, f"State: {state_name}", (10, 120),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, state_color, 1)
                
                # Draw stats
                cv2.putText(frame, f"Clicks: {click_count} | Drags: {drag_count}", 
                           (10, 150),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
                
                # Show hold progress bar during HOLD_PENDING
                if pinch_detector.state == PinchState.HOLD_PENDING:
                    progress = pinch_detector.hold_progress
                    bar_width = int(200 * progress)
                    cv2.rectangle(frame, (10, 160), (210, 175), (50, 50, 50), -1)
                    cv2.rectangle(frame, (10, 160), (10 + bar_width, 175), (0, 255, 255), -1)
                    cv2.putText(frame, "Hold for drag...", (10, 195),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                
                cv2.imshow("AirTouch Debug", frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("Quit requested")
                    break
            
            # End frame timing and update performance stats
            loop_end = time.time()
            loop_duration = loop_end - loop_start
            perf_monitor.frame_end(was_processed=should_process, process_time=process_time)
            
            # Sleep-based frame pacing (key thermal optimization)
            # Instead of busy-waiting, yield CPU time to other processes
            sleep_time = throttler.get_sleep_time(loop_duration)
            if sleep_time > 0:
                time.sleep(sleep_time)
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        # Ensure mouse button is released
        cursor.reset()
        
        print("Cleaning up...")
        cap.release()
        cv2.destroyAllWindows()
        hand_tracker.close()
        print(f"Session stats: {click_count} clicks, {drag_count} drags")
        print("Done.")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="AirTouch - Hand Tracking Mouse Control",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py              # Run with debug window
  python main.py --headless   # Run without GUI (for Menu Bar app)
        """
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without debug window (for use with Menu Bar app)"
    )
    return parser.parse_args()


if __name__ == "__main__":
    # Set up signal handlers for graceful shutdown
    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)
    
    # Parse command line arguments
    args = parse_args()
    
    # Override debug window setting if headless
    if args.headless:
        SHOW_DEBUG_WINDOW = False
        print("[AirTouch] Running in headless mode")
    
    main()
