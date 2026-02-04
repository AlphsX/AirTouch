import os
import sys
import time
import math
import signal
import argparse
import cv2
import numpy as np

# Import modular components
from src.config import (
    CAMERA_INDEX,
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    BORDER_FRACTION,
    ONE_EURO_MIN_CUTOFF,
    ONE_EURO_BETA,
    ONE_EURO_D_CUTOFF,
    DEAD_ZONE_PIXELS,
    PINCH_THRESHOLD,
    RELEASE_THRESHOLD,
    PINCH_DEBOUNCE_TIME,
    CURSOR_FREEZE_TIME,
    HOLD_THRESHOLD,
    CLICK_COOLDOWN_TIME,
    DOUBLE_CLICK_WINDOW,
    HAND_LOSS_GRACE_FRAMES,
    TARGET_PROCESSING_FPS,
    IDLE_PROCESSING_FPS,
    IDLE_TRANSITION_TIME,
    ACTIVE_TRANSITION_FRAMES,
    THUMB_TIP,
    INDEX_TIP,
    MIDDLE_TIP,
    INDEX_MCP,
    WRIST,
    GUARD_THRESHOLD,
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

from src.utils.utils import (
    CoordinateMapper,
    get_screen_size,
    AdaptiveThrottler,
    PerformanceMonitor,
)
from src.utils.filters import KalmanFilter2D
from src.vision.hand_tracker import HandTracker
from src.vision.visualization import (
    draw_landmarks_on_frame,
    draw_pinch_indicator,
    draw_middle_pinch_indicator,
    draw_swipe_indicator,
    draw_volume_indicator,
)
from src.logic.gestures import (
    PinchDetector,
    PinchAction,
    PinchState,
    RightClickDetector,
    SwipeDetector,
    VolumeGestureDetector,
    ThumbSkipDetector,
)
from src.input.mouse import CursorController

# Global flag for graceful shutdown
_shutdown_requested = False


def signal_handler(signum, frame):
    """Handle shutdown signals gracefully."""
    global _shutdown_requested
    _shutdown_requested = True
    print(f"\nReceived signal {signum}, shutting down...")


def main():
    """Main application entry point."""
    print("=" * 60)
    print("AirTouch - Hand Tracking Cursor Control (Modular Refactor)")
    print("=" * 60)
    print("Controls:")
    print("  - Index finger: Cursor")
    print("  - Pinch: Left Click / Drag (Hold)")
    print("  - Pinch Middle: Right Click")
    print("  - Press 'q' to quit")

    # Initialize Screen & Camera
    screen_width, screen_height = get_screen_size()
    print(f"Screen: {screen_width}x{screen_height}")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    if not cap.isOpened():
        print("ERROR: Could not open camera")
        return

    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Initialize Modules
    try:
        hand_tracker = HandTracker()  # Auto-locates model
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    coord_mapper = CoordinateMapper(
        actual_width, actual_height, screen_width, screen_height, BORDER_FRACTION
    )
    # Using Kalman Filter for Intent Prediction
    position_filter = KalmanFilter2D()
    print("Intent Engine: Kalman Filter Active")
    cursor = CursorController(DEAD_ZONE_PIXELS)

    # Initialize Detectors
    pinch_detector = PinchDetector(
        PINCH_THRESHOLD,
        RELEASE_THRESHOLD,
        PINCH_DEBOUNCE_TIME,
        CURSOR_FREEZE_TIME,
        HOLD_THRESHOLD,
    )
    right_click_detector = RightClickDetector(
        PINCH_THRESHOLD, RELEASE_THRESHOLD, CLICK_COOLDOWN_TIME
    )
    swipe_detector = SwipeDetector(
        FINGER_TOGETHER_THRESHOLD, SWIPE_TRIGGER_DISTANCE, SWIPE_COOLDOWN
    )
    volume_detector = VolumeGestureDetector(
        VOLUME_GESTURE_HISTORY,
        VOLUME_MIN_RADIUS,
        VOLUME_ANGLE_THRESHOLD,
        VOLUME_COOLDOWN,
    )
    thumb_skip_detector = ThumbSkipDetector(THUMB_SKIP_THRESHOLD, THUMB_SKIP_COOLDOWN)

    # Performance
    throttler = AdaptiveThrottler(
        TARGET_PROCESSING_FPS,
        IDLE_PROCESSING_FPS,
        IDLE_TRANSITION_TIME,
        ACTIVE_TRANSITION_FRAMES,
    )
    perf_monitor = PerformanceMonitor()

    # State
    hand_detected = False
    hand_loss_counter = 0
    filtered_x, filtered_y = 0.5, 0.5
    was_dragging = False
    was_idle = False
    last_click_time = 0.0

    last_landmarks = None
    last_pointer = None

    print("Starting main loop...")

    try:
        while not _shutdown_requested:
            perf_monitor.frame_start()
            loop_start = time.time()

            ret, frame = cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)
            current_time = time.time()

            should_process = throttler.should_process_frame(current_time)
            pointer = None
            landmarks = None
            process_time = 0.0

            if should_process:
                process_start = time.time()
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pointer, landmarks = hand_tracker.process_frame(frame_rgb)

                last_pointer = pointer
                last_landmarks = landmarks
                process_time = time.time() - process_start

                # Gesture Logic
                action = PinchAction()
                should_check_right_click = False

                if landmarks:
                    # Mutual Exclusion Logic
                    thumb = landmarks[THUMB_TIP]
                    index = landmarks[INDEX_TIP]
                    middle = landmarks[MIDDLE_TIP]
                    wrist = landmarks[WRIST]
                    index_mcp = landmarks[INDEX_MCP]

                    hand_size = (
                        math.sqrt(
                            (index_mcp.x - wrist.x) ** 2 + (index_mcp.y - wrist.y) ** 2
                        )
                        or 0.01
                    )

                    thumb_index_dist = (
                        math.sqrt((index.x - thumb.x) ** 2 + (index.y - thumb.y) ** 2)
                        / hand_size
                    )
                    thumb_middle_dist = (
                        math.sqrt((middle.x - thumb.x) ** 2 + (middle.y - thumb.y) ** 2)
                        / hand_size
                    )

                    if thumb_index_dist < thumb_middle_dist:
                        if thumb_middle_dist > GUARD_THRESHOLD:
                            action = pinch_detector.update(landmarks, current_time)
                    else:
                        if thumb_index_dist > GUARD_THRESHOLD:
                            should_check_right_click = True

                if should_check_right_click and right_click_detector.update(
                    landmarks, current_time
                ):
                    cursor.right_click()
                    print("Right Click")

                swipe_dir = swipe_detector.update(landmarks, current_time)
                if swipe_dir == "left":
                    cursor.switch_space_left()
                    print("Swipe Left")
                elif swipe_dir == "right":
                    cursor.switch_space_right()
                    print("Swipe Right")

                if not swipe_detector.is_active and not pinch_detector.is_dragging:
                    vol_action = volume_detector.update(landmarks, current_time)
                    if vol_action == "up":
                        cursor.volume_up()
                    elif vol_action == "down":
                        cursor.volume_down()
                else:
                    volume_detector.update(None, current_time)

                if not swipe_detector.is_active and not pinch_detector.is_dragging:
                    skip_action = thumb_skip_detector.update(landmarks, current_time)
                    if skip_action == "next":
                        cursor.media_next()
                    elif skip_action == "prev":
                        cursor.media_prev()

            else:
                pointer = last_pointer
                landmarks = last_landmarks
                action = PinchAction()

            throttler.update_hand_state(pointer is not None, current_time)

            # Action Handling
            if action.mouse_down:
                cursor.mouse_down()
            if action.mouse_up:
                cursor.mouse_up()
                if action.is_click:
                    if (
                        current_time - last_click_time
                    ) <= DOUBLE_CLICK_WINDOW and last_click_time > 0:
                        cursor.double_click()
                        print("Double Click")
                        last_click_time = 0.0
                    else:
                        cursor.click()
                        print("Click")
                        last_click_time = current_time

            # Drag Smoothing
            is_dragging = pinch_detector.is_dragging
            if is_dragging != was_dragging:
                position_filter.set_drag_mode(is_dragging)
            was_dragging = is_dragging

            # Cursor Movement
            if pointer:
                filtered_x, filtered_y = position_filter.filter(
                    pointer[0], pointer[1], current_time
                )
                screen_x, screen_y = coord_mapper.map(filtered_x, filtered_y)

                if is_dragging:
                    # Calculate delta for scroll vs drag
                    if cursor._scroll_prev_x is not None:
                        delta_x = filtered_x - cursor._scroll_prev_x
                        delta_y = filtered_y - cursor._scroll_prev_y

                        pixel_dx = delta_x * coord_mapper.screen_w
                        pixel_dy = delta_y * coord_mapper.screen_h

                        if abs(pixel_dx) > abs(pixel_dy) * 1.5:
                            if not cursor.is_button_down:
                                cursor.mouse_down()
                            cursor.move_to(screen_x, screen_y)
                        else:
                            if cursor.is_button_down:
                                cursor.mouse_up()
                            cursor.scroll(pixel_dx, pixel_dy)

                    cursor._scroll_prev_x = filtered_x
                    cursor._scroll_prev_y = filtered_y

                elif not pinch_detector.should_freeze_cursor:
                    cursor.move_to(screen_x, screen_y)
                    cursor._scroll_prev_x = None
                    cursor._scroll_prev_y = None

                if not hand_detected:
                    hand_detected = True
                    hand_loss_counter = 0
                    print("STATUS:HAND_DETECTED", flush=True)  # Signal to Swift App
            else:
                hand_loss_counter += 1
                if hand_loss_counter <= HAND_LOSS_GRACE_FRAMES and last_landmarks:
                    landmarks = last_landmarks
                elif hand_detected and hand_loss_counter > HAND_LOSS_GRACE_FRAMES:
                    hand_detected = False
                    position_filter.reset()
                    cursor.reset()
                    pinch_detector.reset()
                    print("STATUS:HAND_LOST", flush=True)  # Signal to Swift App

            # Debug Draw
            if True:  # Always show debug for now
                x1, y1, x2, y2 = coord_mapper.get_active_region_pixels()
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                if landmarks:
                    draw_landmarks_on_frame(
                        frame, landmarks, actual_width, actual_height
                    )
                    px = int(filtered_x * actual_width)
                    py = int(filtered_y * actual_height)
                    cv2.circle(frame, (px, py), 10, (0, 0, 255), -1)

                    draw_pinch_indicator(
                        frame,
                        landmarks,
                        pinch_detector.state,
                        pinch_detector.normalized_distance,
                        pinch_detector.hold_progress,
                        actual_width,
                        actual_height,
                    )
                    draw_middle_pinch_indicator(
                        frame,
                        landmarks,
                        right_click_detector.is_pinching,
                        actual_width,
                        actual_height,
                    )
                    draw_swipe_indicator(
                        frame,
                        landmarks,
                        swipe_detector.is_active,
                        actual_width,
                        actual_height,
                    )
                    draw_volume_indicator(
                        frame,
                        landmarks,
                        volume_detector.is_active,
                        volume_detector.progress,
                        actual_width,
                        actual_height,
                    )

                stats = perf_monitor.get_stats()
                cv2.putText(
                    frame,
                    f"FPS: {stats['fps']:.1f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("AirTouch Refactored", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            perf_monitor.frame_end(should_process, process_time)
            sleep_time = throttler.get_sleep_time(time.time() - loop_start)
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        pass
    finally:
        cursor.reset()
        cap.release()
        cv2.destroyAllWindows()
        hand_tracker.close()
        print("Clean exit.")


def parse_args():
    parser = argparse.ArgumentParser(description="AirTouch Moudlar")
    parser.add_argument("--headless", action="store_true", help="No GUI")
    return parser.parse_args()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)
    main()
