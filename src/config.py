import os

# =============================================================================
# CONFIGURATION
# =============================================================================

# Camera settings
CAMERA_INDEX = 0  # Default webcam
CAMERA_WIDTH = 640  # Good balance of speed vs detection quality
CAMERA_HEIGHT = 480

# MediaPipe Hand Landmarker settings (tuned for fast movement tracking)
# Note: Model path needs to be handled dynamically in main app usually,
# but keeping default relative path here for now.
MODEL_FILENAME = "hand_landmarker.task"
NUM_HANDS = 1  # Single hand for performance
MIN_DETECTION_CONFIDENCE = 0.5  # Lowered from 0.6 for stable fast movement
MIN_PRESENCE_CONFIDENCE = 0.5  # Lowered for stable presence during motion
MIN_TRACKING_CONFIDENCE = 0.4  # Lowered to prevent tracking loss on fast movement

# Frame reduction: ignore this percentage of camera borders
BORDER_FRACTION = 0.15  # Reduced to 15% for larger active area

# Dead zone: minimum cursor movement to apply (pixels)
# Reduced from 3 to 2 for finer control (Apple-style)
DEAD_ZONE_PIXELS = 2

# One Euro Filter parameters (optimized for Vision Pro-like responsiveness)
ONE_EURO_MIN_CUTOFF = 0.20  # Lower for smoothness when slow
ONE_EURO_BETA = 1.2  # Increased for faster response to fast movement
ONE_EURO_D_CUTOFF = 1.0

# One Euro Filter parameters for DRAGGING (maximum responsiveness)
ONE_EURO_DRAG_MIN_CUTOFF = 1.5  # Less smoothing during drag
ONE_EURO_DRAG_BETA = 2.0  # Very fast response during drag

# Index finger landmark indices for cursor control
# Using weighted blend for stability during fast motion
INDEX_LANDMARKS = [5, 6, 7, 8]  # MCP, PIP, DIP, TIP
INDEX_WEIGHTS = [0.15, 0.25, 0.25, 0.35]  # More weight on fingertip for precision

# Position prediction for latency reduction (Vision Pro-like)
PREDICTION_TIME = 0.050  # 50ms look-ahead (increased for Vision Pro feel)

# Hand loss grace period
HAND_LOSS_GRACE_FRAMES = 8  # Increased for stable fast movement

# -----------------------------------------------------------------------------
# KALMAN FILTER CONFIGURATION (INTENT ENGINE)
# -----------------------------------------------------------------------------

# Process Noise (Q): Uncertainty in the model (jerk, hand shakiness)
# Higher = trust measurement more (faster, more jitter)
# Lower = trust model more (smoother, more lag)
KF_PROCESS_NOISE = 1e-5

# Measurement Noise (R): Uncertainty in MediaPipe's detection
# Higher = smoother, more lag
# Lower = faster, more jitter
KF_MEASUREMENT_NOISE = 1e-4

# Prediction Factor: How far into the future to predict (in seconds)
# This compensates for system latency
KF_PREDICTION_TIME = 0.040  # 40ms lookahead

# -----------------------------------------------------------------------------
# PINCH DETECTION CONFIGURATION
# -----------------------------------------------------------------------------

# Landmark indices
THUMB_TIP = 4
INDEX_TIP = 8
INDEX_PIP = 6
MIDDLE_TIP = 12
MIDDLE_PIP = 10
INDEX_MCP = 5
WRIST = 0

# Swipe gesture constants
FINGER_TOGETHER_THRESHOLD = 0.20
SWIPE_TRIGGER_DISTANCE = 0.12
SWIPE_COOLDOWN = 0.5

# Volume control constants
VOLUME_GESTURE_HISTORY = 15
VOLUME_MIN_RADIUS = 0.05
VOLUME_ANGLE_THRESHOLD = 1.0
VOLUME_COOLDOWN = 0.12

# Thumb skip gesture constants
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_SKIP_THRESHOLD = 0.08
THUMB_SKIP_COOLDOWN = 0.5

# Pinch thresholds (normalized by hand size)
PINCH_THRESHOLD = 0.14
RELEASE_THRESHOLD = 0.28
GUARD_THRESHOLD = 0.30

# -----------------------------------------------------------------------------
# TIMING PARAMETERS
# -----------------------------------------------------------------------------

PINCH_DEBOUNCE_TIME = 0.015  # 15ms - instant response
CURSOR_FREEZE_TIME = 0.08  # 80ms
TAP_MIN_DURATION = 0.01  # 10ms
TAP_MAX_DURATION = 0.20  # 200ms
HOLD_THRESHOLD = 0.35  # 350ms
CLICK_COOLDOWN_TIME = 0.08  # 80ms
DOUBLE_CLICK_WINDOW = 0.50  # 500ms

# -----------------------------------------------------------------------------
# PERFORMANCE TUNING
# -----------------------------------------------------------------------------

TARGET_PROCESSING_FPS = 60  # Vision Pro-like smoothness
IDLE_PROCESSING_FPS = 5  # Power saving
IDLE_TRANSITION_TIME = 1.0  # Seconds to wait before idle
ACTIVE_TRANSITION_FRAMES = 2  # Frames to wake up
