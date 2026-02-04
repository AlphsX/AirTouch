import cv2
import numpy as np
from typing import List
from src.config import THUMB_TIP, INDEX_TIP, MIDDLE_TIP
from src.logic.gestures import PinchState


def draw_landmarks_on_frame(
    frame: np.ndarray, landmarks: List, frame_width: int, frame_height: int
):
    """Draw hand landmarks on frame for debugging."""
    # All finger connections
    connections = [
        # Thumb
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        # Index
        (0, 5),
        (5, 6),
        (6, 7),
        (7, 8),
        # Middle
        (0, 9),
        (9, 10),
        (10, 11),
        (11, 12),
        # Ring
        (0, 13),
        (13, 14),
        (14, 15),
        (15, 16),
        # Pinky
        (0, 17),
        (17, 18),
        (18, 19),
        (19, 20),
        # Palm connections
        (5, 9),
        (9, 13),
        (13, 17),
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


def draw_pinch_indicator(
    frame: np.ndarray,
    landmarks: List,
    pinch_state: PinchState,
    pinch_distance: float,
    hold_progress: float,
    frame_width: int,
    frame_height: int,
):
    """Draw pinch indicator circle at the midpoint between thumb and index."""
    thumb = landmarks[THUMB_TIP]
    index = landmarks[INDEX_TIP]

    mid_x = int((thumb.x + index.x) / 2 * frame_width)
    mid_y = int((thumb.y + index.y) / 2 * frame_height)

    # Choose color and size based on state
    if pinch_state == PinchState.DRAGGING:
        color = (0, 0, 255)  # Red - dragging
        radius = 25
    elif pinch_state == PinchState.HOLD_PENDING:
        color = (0, 255, 255)  # Yellow - pending (might drag)
        radius = int(12 + 13 * hold_progress)
    elif pinch_state == PinchState.PINCH_DOWN:
        color = (255, 255, 0)  # Cyan - debouncing
        radius = 10
    elif pinch_state == PinchState.RELEASE:
        color = (0, 165, 255)  # Orange - releasing
        radius = 12
    else:  # HOVER or IDLE
        color = (0, 255, 0)  # Green - ready
        radius = 10

    cv2.circle(frame, (mid_x, mid_y), radius, color, -1)
    cv2.circle(frame, (mid_x, mid_y), radius, (255, 255, 255), 2)

    if pinch_state == PinchState.HOLD_PENDING and hold_progress > 0:
        angle = int(360 * hold_progress)
        cv2.ellipse(
            frame,
            (mid_x, mid_y),
            (radius + 5, radius + 5),
            -90,
            0,
            angle,
            (0, 255, 255),
            3,
        )

    thumb_pt = (int(thumb.x * frame_width), int(thumb.y * frame_height))
    index_pt = (int(index.x * frame_width), int(index.y * frame_height))
    line_color = (
        color
        if pinch_state in (PinchState.DRAGGING, PinchState.HOLD_PENDING)
        else (200, 200, 200)
    )
    cv2.line(frame, thumb_pt, index_pt, line_color, 2)


def draw_middle_pinch_indicator(
    frame: np.ndarray,
    landmarks: List,
    is_pinching: bool,
    frame_width: int,
    frame_height: int,
):
    """Draw pinch indicator for MIDDLE finger (right-click)."""
    thumb = landmarks[THUMB_TIP]
    middle = landmarks[MIDDLE_TIP]

    mid_x = int((thumb.x + middle.x) / 2 * frame_width)
    mid_y = int((thumb.y + middle.y) / 2 * frame_height)

    if is_pinching:
        color = (255, 0, 255)  # Magenta - pinching
        radius = 15
    else:
        color = (255, 255, 0)  # Cyan - ready
        radius = 8

    cv2.circle(frame, (mid_x, mid_y), radius, color, -1)
    cv2.circle(frame, (mid_x, mid_y), radius, (255, 255, 255), 2)

    thumb_pt = (int(thumb.x * frame_width), int(thumb.y * frame_height))
    middle_pt = (int(middle.x * frame_width), int(middle.y * frame_height))
    line_color = color if is_pinching else (180, 180, 180)
    cv2.line(frame, thumb_pt, middle_pt, line_color, 2)


def draw_swipe_indicator(
    frame: np.ndarray,
    landmarks: List,
    is_active: bool,
    frame_width: int,
    frame_height: int,
):
    """Draw visual indicator for swipe gesture."""
    index_tip = landmarks[INDEX_TIP]
    middle_tip = landmarks[MIDDLE_TIP]

    mid_x = int((index_tip.x + middle_tip.x) / 2 * frame_width)
    mid_y = int((index_tip.y + middle_tip.y) / 2 * frame_height)

    index_pt = (int(index_tip.x * frame_width), int(index_tip.y * frame_height))
    middle_pt = (int(middle_tip.x * frame_width), int(middle_tip.y * frame_height))

    if is_active:
        color = (255, 0, 255)  # Purple
        radius = 12

        cv2.circle(frame, (mid_x, mid_y), radius, color, -1)
        cv2.circle(frame, (mid_x, mid_y), radius, (255, 255, 255), 2)

        arrow_len = 30
        cv2.arrowedLine(
            frame,
            (mid_x - 5, mid_y),
            (mid_x - arrow_len, mid_y),
            (255, 200, 255),
            2,
            tipLength=0.3,
        )
        cv2.arrowedLine(
            frame,
            (mid_x + 5, mid_y),
            (mid_x + arrow_len, mid_y),
            (255, 200, 255),
            2,
            tipLength=0.3,
        )
        cv2.line(frame, index_pt, middle_pt, color, 3)

        cv2.putText(
            frame,
            "SWIPE",
            (mid_x - 25, mid_y - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 200, 255),
            2,
        )
    else:
        cv2.line(frame, index_pt, middle_pt, (150, 150, 150), 1)


def draw_volume_indicator(
    frame: np.ndarray,
    landmarks: List,
    is_active: bool,
    progress: float,
    frame_width: int,
    frame_height: int,
):
    """Draw visual indicator for volume gesture."""
    index_tip = landmarks[INDEX_TIP]
    cx, cy = int(index_tip.x * frame_width), int(index_tip.y * frame_height)

    if is_active:
        radius = 30
        cv2.circle(frame, (cx, cy), radius, (100, 100, 100), 2)

        start_angle = -90
        end_angle = start_angle + int(progress * 360)

        color = (0, 255, 255) if progress > 0 else (255, 100, 0)

        cv2.ellipse(
            frame, (cx, cy), (radius, radius), 0, start_angle, end_angle, color, 4
        )

        label = "VOL +" if progress > 0 else "VOL -"
        cv2.putText(
            frame, label, (cx - 25, cy - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
        )
