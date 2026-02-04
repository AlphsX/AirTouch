import time
import math
from enum import Enum, auto
from typing import Optional, List, Tuple, NamedTuple, Any
from src.config import (
    PINCH_THRESHOLD,
    RELEASE_THRESHOLD,
    PINCH_DEBOUNCE_TIME,
    CURSOR_FREEZE_TIME,
    HOLD_THRESHOLD,
    CLICK_COOLDOWN_TIME,
    TAP_MIN_DURATION,
    TAP_MAX_DURATION,
    GUARD_THRESHOLD,
    THUMB_TIP,
    INDEX_TIP,
    INDEX_PIP,
    MIDDLE_TIP,
    MIDDLE_PIP,
    INDEX_MCP,
    WRIST,
    FINGER_TOGETHER_THRESHOLD,
    SWIPE_TRIGGER_DISTANCE,
    SWIPE_COOLDOWN,
    VOLUME_GESTURE_HISTORY,
    VOLUME_MIN_RADIUS,
    VOLUME_ANGLE_THRESHOLD,
    VOLUME_COOLDOWN,
    THUMB_SKIP_THRESHOLD,
    THUMB_SKIP_COOLDOWN,
)

# =============================================================================
# PINCH STATE MACHINE
# =============================================================================


class PinchState(Enum):
    """Finite state machine states for pinch/drag detection."""

    IDLE = auto()
    HOVER = auto()
    PINCH_DOWN = auto()
    HOLD_PENDING = auto()  # Between click and drag decision
    DRAGGING = auto()  # Actively dragging
    RELEASE = auto()


class PinchAction(NamedTuple):
    """Actions to perform based on state machine update."""

    mouse_down: bool = False
    mouse_up: bool = False
    is_click: bool = False


class PinchDetector:
    """Detects pinch gestures and drag using a finite state machine."""

    def __init__(
        self,
        pinch_threshold: float = PINCH_THRESHOLD,
        release_threshold: float = RELEASE_THRESHOLD,
        debounce_time: float = PINCH_DEBOUNCE_TIME,
        freeze_time: float = CURSOR_FREEZE_TIME,
        hold_threshold: float = HOLD_THRESHOLD,
    ):
        self.pinch_threshold = pinch_threshold
        self.release_threshold = release_threshold
        self.debounce_time = debounce_time
        self.freeze_time = freeze_time
        self.hold_threshold = hold_threshold

        # State machine
        self._state = PinchState.IDLE

        # Timing
        self._pinch_start_time: Optional[float] = None
        self._hold_start_time: Optional[float] = None
        self._release_time: Optional[float] = None

        # Cooldown
        self._cooldown_until: Optional[float] = None

        # Edge detection
        self._was_pinching: bool = False

        # Drag state
        self._is_dragging = False

        # Debug info
        self._last_distance: float = 1.0
        self._last_hand_size: float = 1.0

    @property
    def state(self) -> PinchState:
        return self._state

    @property
    def is_dragging(self) -> bool:
        return self._state == PinchState.DRAGGING

    @property
    def should_freeze_cursor(self) -> bool:
        """Whether cursor movement should be frozen."""
        if self._state == PinchState.PINCH_DOWN:
            return True

        if self._release_time is not None and not self._is_dragging:
            if (time.time() - self._release_time) < self.freeze_time:
                return True

        return False

    @property
    def normalized_distance(self) -> float:
        return self._last_distance

    @property
    def hold_progress(self) -> float:
        if self._hold_start_time is None:
            return 0.0
        if self._state not in (PinchState.HOLD_PENDING, PinchState.DRAGGING):
            return 0.0
        elapsed = time.time() - self._hold_start_time
        return min(1.0, elapsed / self.hold_threshold)

    def reset(self):
        """Reset state machine to IDLE."""
        was_dragging = self._state == PinchState.DRAGGING

        self._state = PinchState.IDLE
        self._pinch_start_time = None
        self._hold_start_time = None
        self._is_dragging = False
        self._was_pinching = False

        return PinchAction(mouse_up=was_dragging)

    def _calculate_hand_size(self, landmarks: List) -> float:
        wrist = landmarks[WRIST]
        index_mcp = landmarks[INDEX_MCP]

        dx = index_mcp.x - wrist.x
        dy = index_mcp.y - wrist.y
        dz = (index_mcp.z - wrist.z) if hasattr(wrist, "z") else 0

        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def _calculate_pinch_distance(self, landmarks: List) -> Tuple[float, float, float]:
        thumb = landmarks[THUMB_TIP]
        index = landmarks[INDEX_TIP]

        dx = index.x - thumb.x
        dy = index.y - thumb.y
        dz = (index.z - thumb.z) if hasattr(thumb, "z") else 0
        raw_distance = math.sqrt(dx * dx + dy * dy + dz * dz)

        hand_size = self._calculate_hand_size(landmarks)
        if hand_size < 0.01:
            hand_size = 0.01

        normalized = raw_distance / hand_size

        self._last_distance = normalized
        self._last_hand_size = hand_size

        return normalized, raw_distance, hand_size

    def update(self, landmarks: Optional[List], current_time: float) -> PinchAction:
        """Update state machine and return actions to perform."""
        action = PinchAction()

        if landmarks is None:
            if self._state != PinchState.IDLE:
                action = self.reset()
            return action

        norm_dist, _, _ = self._calculate_pinch_distance(landmarks)
        is_pinching = norm_dist < self.pinch_threshold
        is_released = norm_dist > self.release_threshold

        pinch_started = is_pinching and not self._was_pinching
        self._was_pinching = is_pinching

        in_cooldown = (
            self._cooldown_until is not None and current_time < self._cooldown_until
        )

        if self._state == PinchState.IDLE:
            self._state = PinchState.HOVER

        elif self._state == PinchState.HOVER:
            if pinch_started and not in_cooldown:
                self._state = PinchState.PINCH_DOWN
                self._pinch_start_time = current_time

        elif self._state == PinchState.PINCH_DOWN:
            pinch_duration = current_time - self._pinch_start_time

            if not is_pinching or is_released:
                if TAP_MIN_DURATION <= pinch_duration <= TAP_MAX_DURATION:
                    action = PinchAction(mouse_down=True, mouse_up=True, is_click=True)
                    self._release_time = current_time
                    self._state = PinchState.RELEASE
                else:
                    self._state = PinchState.HOVER
                    self._pinch_start_time = None
            elif pinch_duration >= self.debounce_time:
                action = PinchAction(mouse_down=True)
                self._hold_start_time = current_time
                self._state = PinchState.HOLD_PENDING

        elif self._state == PinchState.HOLD_PENDING:
            if is_released:
                action = PinchAction(mouse_up=True, is_click=True)
                self._release_time = current_time
                self._is_dragging = False
                self._state = PinchState.RELEASE
            elif (current_time - self._hold_start_time) >= self.hold_threshold:
                self._is_dragging = True
                self._state = PinchState.DRAGGING

        elif self._state == PinchState.DRAGGING:
            if is_released:
                action = PinchAction(mouse_up=True, is_click=False)
                self._release_time = current_time
                self._state = PinchState.RELEASE

        elif self._state == PinchState.RELEASE:
            self._cooldown_until = current_time + CLICK_COOLDOWN_TIME
            self._state = PinchState.HOVER
            self._pinch_start_time = None
            self._hold_start_time = None
            self._is_dragging = False

        return action


# =============================================================================
# RIGHT CLICK DETECTOR
# =============================================================================


class RightClickDetector:
    """Simple detector for thumb + middle finger pinch → right-click."""

    def __init__(
        self,
        pinch_threshold: float = PINCH_THRESHOLD,
        release_threshold: float = RELEASE_THRESHOLD,
        cooldown_time: float = CLICK_COOLDOWN_TIME,
    ):
        self.pinch_threshold = pinch_threshold
        self.release_threshold = release_threshold
        self.cooldown_time = cooldown_time

        self._is_pinching = False
        self._was_pinching = False
        self._pinch_start_time: Optional[float] = None
        self._cooldown_until: Optional[float] = None
        self._state = "IDLE"
        self._last_distance: float = 1.0

    def reset(self):
        self._is_pinching = False
        self._was_pinching = False
        self._pinch_start_time = None

    def _calculate_hand_size(self, landmarks: List) -> float:
        wrist = landmarks[WRIST]
        index_mcp = landmarks[INDEX_MCP]
        dx = index_mcp.x - wrist.x
        dy = index_mcp.y - wrist.y
        return math.sqrt(dx * dx + dy * dy)

    def _calculate_middle_pinch_distance(self, landmarks: List) -> float:
        thumb = landmarks[THUMB_TIP]
        middle = landmarks[MIDDLE_TIP]

        dx = middle.x - thumb.x
        dy = middle.y - thumb.y
        raw_distance = math.sqrt(dx * dx + dy * dy)

        hand_size = self._calculate_hand_size(landmarks)
        if hand_size < 0.01:
            hand_size = 0.01

        return raw_distance / hand_size

    def update(self, landmarks: Optional[List], current_time: float) -> bool:
        """Update state and return True if right-click should be triggered."""
        if landmarks is None:
            self.reset()
            return False

        if self._cooldown_until is not None and current_time < self._cooldown_until:
            return False

        norm_dist = self._calculate_middle_pinch_distance(landmarks)
        self._last_distance = norm_dist

        is_pinching = norm_dist < self.pinch_threshold
        is_released = norm_dist > self.release_threshold

        pinch_started = is_pinching and not self._was_pinching

        should_click = False

        if self._state == "IDLE":
            if pinch_started:
                self._pinch_start_time = current_time
                self._state = "PINCH_DOWN"

        elif self._state == "PINCH_DOWN":
            time_in_pinch = (
                current_time - self._pinch_start_time if self._pinch_start_time else 0
            )

            if is_released:
                pinch_duration = time_in_pinch
                if TAP_MIN_DURATION <= pinch_duration <= TAP_MAX_DURATION:
                    should_click = True
                    self._cooldown_until = current_time + self.cooldown_time
                self._pinch_start_time = None
                self._state = "IDLE"
            elif time_in_pinch >= PINCH_DEBOUNCE_TIME:
                self._state = "CONFIRMED"

        elif self._state == "CONFIRMED":
            if is_released:
                pinch_duration = (
                    (current_time - self._pinch_start_time)
                    if self._pinch_start_time
                    else 0
                )
                if TAP_MIN_DURATION <= pinch_duration <= TAP_MAX_DURATION:
                    should_click = True
                    self._cooldown_until = current_time + self.cooldown_time
                self._pinch_start_time = None
                self._state = "IDLE"

        self._was_pinching = is_pinching
        self._is_pinching = is_pinching
        return should_click

    @property
    def is_pinching(self) -> bool:
        return self._is_pinching


# =============================================================================
# SWIPE DETECTOR
# =============================================================================


class SwipeDetector:
    """Detects horizontal swipe gesture when index and middle fingers are together."""

    def __init__(
        self,
        finger_threshold: float = FINGER_TOGETHER_THRESHOLD,
        swipe_distance: float = SWIPE_TRIGGER_DISTANCE,
        cooldown: float = SWIPE_COOLDOWN,
    ):
        self.finger_threshold = finger_threshold
        self.swipe_distance = swipe_distance
        self.cooldown = cooldown

        self._is_gesture_active = False
        self._gesture_start_x = None
        self._gesture_start_time = None
        self._last_swipe_time = 0.0

    def _fingers_together(self, landmarks: List) -> bool:
        index_tip = landmarks[INDEX_TIP]
        middle_tip = landmarks[MIDDLE_TIP]
        index_pip = landmarks[INDEX_PIP]
        middle_pip = landmarks[MIDDLE_PIP]
        index_mcp = landmarks[INDEX_MCP]
        wrist = landmarks[WRIST]

        hand_size = math.sqrt(
            (index_mcp.x - wrist.x) ** 2 + (index_mcp.y - wrist.y) ** 2
        )
        if hand_size < 0.01:
            return False

        tip_dist = math.sqrt(
            (index_tip.x - middle_tip.x) ** 2 + (index_tip.y - middle_tip.y) ** 2
        )
        pip_dist = math.sqrt(
            (index_pip.x - middle_pip.x) ** 2 + (index_pip.y - middle_pip.y) ** 2
        )

        finger_dist = min(tip_dist, pip_dist)
        norm_dist = finger_dist / hand_size

        return norm_dist < self.finger_threshold

    def update(self, landmarks: Optional[List], current_time: float) -> Optional[str]:
        if landmarks is None:
            self._is_gesture_active = False
            self._gesture_start_x = None
            return None

        if current_time - self._last_swipe_time < self.cooldown:
            return None

        fingers_together = self._fingers_together(landmarks)

        if fingers_together:
            index_tip = landmarks[INDEX_TIP]
            middle_tip = landmarks[MIDDLE_TIP]
            current_x = (index_tip.x + middle_tip.x) / 2

            if not self._is_gesture_active:
                self._is_gesture_active = True
                self._gesture_start_x = current_x
                self._gesture_start_time = current_time
                return None

            if self._gesture_start_x is not None:
                delta_x = current_x - self._gesture_start_x

                if abs(delta_x) >= self.swipe_distance:
                    self._last_swipe_time = current_time
                    self._gesture_start_x = current_x

                    if delta_x > 0:
                        return "right"
                    else:
                        return "left"
        else:
            self._is_gesture_active = False
            self._gesture_start_x = None

        return None

    @property
    def is_active(self) -> bool:
        return self._is_gesture_active


# =============================================================================
# VOLUME GESTURE DETECTOR
# =============================================================================


class VolumeGestureDetector:
    """Detects circular motion of the index finger to control volume."""

    def __init__(
        self,
        history_size: int = VOLUME_GESTURE_HISTORY,
        min_radius: float = VOLUME_MIN_RADIUS,
        angle_threshold: float = VOLUME_ANGLE_THRESHOLD,
        cooldown: float = VOLUME_COOLDOWN,
    ):
        self.history_size = history_size
        self.min_radius = min_radius
        self.angle_threshold = angle_threshold
        self.cooldown = cooldown

        self._history = []
        self._last_trigger_time = 0.0
        self._total_angle = 0.0
        self._is_active = False

    def update(self, landmarks: Optional[List], current_time: float) -> Optional[str]:
        if landmarks is None:
            self._history.clear()
            self._total_angle = 0.0
            self._is_active = False
            return None

        index_tip = landmarks[INDEX_TIP]
        point = (index_tip.x, index_tip.y)

        self._history.append(point)
        if len(self._history) > self.history_size:
            self._history.pop(0)

        if len(self._history) < self.history_size:
            self._is_active = False
            return None

        if current_time - self._last_trigger_time < self.cooldown:
            return None

        cx = sum(p[0] for p in self._history) / len(self._history)
        cy = sum(p[1] for p in self._history) / len(self._history)

        radii = [math.sqrt((p[0] - cx) ** 2 + (p[1] - cy) ** 2) for p in self._history]
        mean_radius = sum(radii) / len(radii)

        if mean_radius < self.min_radius:
            self._total_angle = 0.0
            self._is_active = False
            return None

        variance = sum((r - mean_radius) ** 2 for r in radii) / len(radii)
        std_dev = math.sqrt(variance)

        if std_dev / mean_radius > 0.4:
            self._total_angle = 0.0
            self._is_active = False
            return None

        angles = [math.atan2(p[1] - cy, p[0] - cx) for p in self._history]
        total_delta = 0.0
        for i in range(1, len(angles)):
            delta = angles[i] - angles[i - 1]
            if delta > math.pi:
                delta -= 2 * math.pi
            elif delta < -math.pi:
                delta += 2 * math.pi
            total_delta += delta

        self._total_angle = total_delta
        self._is_active = abs(total_delta) > 1.0

        if abs(total_delta) > self.angle_threshold:
            self._last_trigger_time = current_time
            return "up" if total_delta > 0 else "down"

        return None

    @property
    def is_active(self) -> bool:
        return self._is_active

    @property
    def progress(self) -> float:
        return max(-1.0, min(1.0, self._total_angle / self.angle_threshold))


# =============================================================================
# THUMB SKIP DETECTOR
# =============================================================================


class ThumbSkipDetector:
    """Detects thumb extended left/right for media skip."""

    def __init__(
        self,
        threshold: float = THUMB_SKIP_THRESHOLD,
        cooldown: float = THUMB_SKIP_COOLDOWN,
    ):
        self.threshold = threshold
        self.cooldown = cooldown
        self._last_trigger_time = 0.0
        self._is_active = False
        self._direction = None

    def _is_fist_with_thumb(self, landmarks) -> bool:
        index_tip = landmarks[INDEX_TIP]
        index_mcp = landmarks[INDEX_MCP]
        middle_tip = landmarks[MIDDLE_TIP]
        middle_mcp = landmarks[9]  # Middle MCP
        wrist = landmarks[WRIST]

        hand_size = math.sqrt(
            (index_mcp.x - wrist.x) ** 2 + (index_mcp.y - wrist.y) ** 2
        )
        if hand_size < 0.01:
            return False

        index_curl = (
            math.sqrt(
                (index_tip.x - index_mcp.x) ** 2 + (index_tip.y - index_mcp.y) ** 2
            )
            / hand_size
        )
        middle_curl = (
            math.sqrt(
                (middle_tip.x - middle_mcp.x) ** 2 + (middle_tip.y - middle_mcp.y) ** 2
            )
            / hand_size
        )

        fingers_curled = index_curl < 0.35 and middle_curl < 0.35

        thumb_tip = landmarks[THUMB_TIP]
        thumb_ext = (
            math.sqrt((thumb_tip.x - wrist.x) ** 2 + (thumb_tip.y - wrist.y) ** 2)
            / hand_size
        )
        thumb_extended = thumb_ext > 0.5

        return fingers_curled and thumb_extended

    def _get_thumb_direction(self, landmarks) -> Optional[str]:
        thumb_tip = landmarks[THUMB_TIP]
        index_mcp = landmarks[INDEX_MCP]
        wrist = landmarks[WRIST]

        hand_size = math.sqrt(
            (index_mcp.x - wrist.x) ** 2 + (index_mcp.y - wrist.y) ** 2
        )
        if hand_size < 0.01:
            return None

        horizontal_offset = (thumb_tip.x - index_mcp.x) / hand_size

        if horizontal_offset > self.threshold:
            return "right"
        elif horizontal_offset < -self.threshold:
            return "left"
        return None

    def update(self, landmarks: Optional[List], current_time: float) -> Optional[str]:
        if landmarks is None:
            self._is_active = False
            self._direction = None
            return None

        if current_time - self._last_trigger_time < self.cooldown:
            return None

        if not self._is_fist_with_thumb(landmarks):
            self._is_active = False
            self._direction = None
            return None

        direction = self._get_thumb_direction(landmarks)
        if direction is None:
            self._is_active = False
            self._direction = None
            return None

        self._is_active = True
        self._direction = direction
        self._last_trigger_time = current_time

        return "next" if direction == "right" else "prev"

    @property
    def is_active(self) -> bool:
        return self._is_active

    @property
    def direction(self) -> Optional[str]:
        return self._direction
