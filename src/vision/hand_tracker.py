import os
import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from typing import Tuple, Optional, List
from src.config import (
    MODEL_FILENAME,
    NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_PRESENCE_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    INDEX_LANDMARKS,
    INDEX_WEIGHTS,
)


class HandTracker:
    """MediaPipe Hand Landmarker wrapper with pointer extraction."""

    def __init__(self, model_path: Optional[str] = None):
        if model_path is None:
            # Look for model in current directory by default
            model_path = os.path.join(os.getcwd(), MODEL_FILENAME)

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
        self, frame_rgb: np.ndarray
    ) -> Tuple[Optional[Tuple[float, float]], Optional[List]]:
        """Process a single frame and extract pointer position."""
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        # Use simple incrementing timestamp for live stream
        # In a real app we might use actual camera timestamps, but this is robust enough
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
