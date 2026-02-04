import time
import math
from typing import Optional, Tuple
from src.config import (
    ONE_EURO_MIN_CUTOFF,
    ONE_EURO_BETA,
    ONE_EURO_D_CUTOFF,
    ONE_EURO_DRAG_MIN_CUTOFF,
    ONE_EURO_DRAG_BETA,
    PREDICTION_TIME,
)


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
        self, min_cutoff: float = 1.0, beta: float = 0.007, d_cutoff: float = 1.0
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
        self, min_cutoff: float = 1.0, beta: float = 0.007, d_cutoff: float = 1.0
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
        """Switch between normal and drag smoothing parameters."""
        if drag_mode:
            # More responsive during drag
            self._filter_x.set_params(ONE_EURO_DRAG_MIN_CUTOFF, ONE_EURO_DRAG_BETA)
            self._filter_y.set_params(ONE_EURO_DRAG_MIN_CUTOFF, ONE_EURO_DRAG_BETA)
        else:
            # Normal smoothing
            self._filter_x.set_params(self._default_min_cutoff, self._default_beta)
            self._filter_y.set_params(self._default_min_cutoff, self._default_beta)

    def filter(
        self, x: float, y: float, timestamp: Optional[float] = None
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


import numpy as np
from src.config import KF_PROCESS_NOISE, KF_MEASUREMENT_NOISE, KF_PREDICTION_TIME


class KalmanFilter2D:
    """
    Kalman Filter for 2D position tracking with velocity estimation.
    State Vector: [x, y, vx, vy]
    """

    def __init__(
        self,
        process_noise: float = KF_PROCESS_NOISE,
        measurement_noise: float = KF_MEASUREMENT_NOISE,
    ):

        # State Transition Matrix (F): Defines how state evolves (Physics)
        # x = x + vx * dt
        # y = y + vy * dt
        # vx = vx
        # vy = vy
        # (dt is updated per frame)
        self.F = np.eye(4, dtype=np.float32)

        # Measurement Matrix (H): Mapping state to sensors
        # We only measure position (x, y)
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)

        # Process Noise Covariance (Q): Uncertainty in the physical model
        # We assume jerk/acceleration adds noise to position and velocity
        self.Q = np.eye(4, dtype=np.float32) * process_noise

        # Measurement Noise Covariance (R): Uncertainty in the sensor (MediaPipe)
        self.R = np.eye(2, dtype=np.float32) * measurement_noise

        # Estimation Error Covariance (P): Initial uncertainty
        self.P = np.eye(4, dtype=np.float32) * 1.0

        # State Vector (x): [pos_x, pos_y, vel_x, vel_y]
        self.x = np.zeros((4, 1), dtype=np.float32)

        self.last_time = None

    def reset(self):
        """Reset filter state."""
        self.x = np.zeros((4, 1), dtype=np.float32)
        self.P = np.eye(4, dtype=np.float32) * 1.0
        self.last_time = None

    def filter(self, x: float, y: float, timestamp: float) -> Tuple[float, float]:
        """Update filter with new measurement and return predicted position."""

        # 1. Initialize logic
        if self.last_time is None:
            self.x = np.array([[x], [y], [0], [0]], dtype=np.float32)
            self.last_time = timestamp
            return (x, y)

        dt = timestamp - self.last_time
        self.last_time = timestamp

        if dt <= 0:
            return (float(self.x[0]), float(self.x[1]))

        # 2. Prediction Step (Time Update)
        # Update State Transition Matrix with actual dt
        self.F[0, 2] = dt
        self.F[1, 3] = dt

        # Predict State: x' = F * x
        self.x = np.dot(self.F, self.x)

        # Predict Error Covariance: P' = F * P * F.T + Q
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q

        # 3. Correction Step (Measurement Update)
        # Measurement Vector (z)
        z = np.array([[x], [y]], dtype=np.float32)

        # Measurement Residual: y = z - H * x'
        y_residual = z - np.dot(self.H, self.x)

        # Residual Covariance: S = H * P' * H.T + R
        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R

        # Kalman Gain: K = P' * H.T * inv(S)
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))

        # Update State: x = x' + K * y
        self.x = self.x + np.dot(K, y_residual)

        # Update Error Covariance: P = (I - K * H) * P'
        I = np.eye(4, dtype=np.float32)
        self.P = np.dot((I - np.dot(K, self.H)), self.P)

        # 4. Intent Prediction (Lookahead)
        # Project state into the future to hide latency
        lookahead = KF_PREDICTION_TIME
        pred_x = self.x[0] + self.x[2] * lookahead
        pred_y = self.x[1] + self.x[3] * lookahead

        # Clamp to screen bounds
        final_x = max(0.0, min(1.0, float(pred_x)))
        final_y = max(0.0, min(1.0, float(pred_y)))

        return (final_x, final_y)

    def set_drag_mode(self, is_dragging: bool):
        # We can dynamically tune R here if needed
        # e.g. lower R (trust measurement) when dragging for precision
        pass


import numpy as np
from src.config import KF_PROCESS_NOISE, KF_MEASUREMENT_NOISE, KF_PREDICTION_TIME


class KalmanFilter2D:
    """
    Kalman Filter for 2D position tracking with velocity estimation.
    State Vector: [x, y, vx, vy]
    """

    def __init__(
        self,
        process_noise: float = KF_PROCESS_NOISE,
        measurement_noise: float = KF_MEASUREMENT_NOISE,
    ):

        # State Transition Matrix (F): Defines how state evolves (Physics)
        # x = x + vx * dt
        # y = y + vy * dt
        # vx = vx
        # vy = vy
        # (dt is updated per frame)
        self.F = np.eye(4, dtype=np.float32)

        # Measurement Matrix (H): Mapping state to sensors
        # We only measure position (x, y)
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)

        # Process Noise Covariance (Q): Uncertainty in the physical model
        # We assume jerk/acceleration adds noise to position and velocity
        self.Q = np.eye(4, dtype=np.float32) * process_noise

        # Measurement Noise Covariance (R): Uncertainty in the sensor (MediaPipe)
        self.R = np.eye(2, dtype=np.float32) * measurement_noise

        # Estimation Error Covariance (P): Initial uncertainty
        self.P = np.eye(4, dtype=np.float32) * 1.0

        # State Vector (x): [pos_x, pos_y, vel_x, vel_y]
        self.x = np.zeros((4, 1), dtype=np.float32)

        self.last_time = None

    def reset(self):
        """Reset filter state."""
        self.x = np.zeros((4, 1), dtype=np.float32)
        self.P = np.eye(4, dtype=np.float32) * 1.0
        self.last_time = None

    def filter(self, x: float, y: float, timestamp: float) -> Tuple[float, float]:
        """Update filter with new measurement and return predicted position."""

        # 1. Initialize logic
        if self.last_time is None:
            self.x = np.array([[x], [y], [0], [0]], dtype=np.float32)
            self.last_time = timestamp
            return (x, y)

        dt = timestamp - self.last_time
        self.last_time = timestamp

        if dt <= 0:
            return (float(self.x[0]), float(self.x[1]))

        # 2. Prediction Step (Time Update)
        # Update State Transition Matrix with actual dt
        self.F[0, 2] = dt
        self.F[1, 3] = dt

        # Predict State: x' = F * x
        self.x = np.dot(self.F, self.x)

        # Predict Error Covariance: P' = F * P * F.T + Q
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q

        # 3. Correction Step (Measurement Update)
        # Measurement Vector (z)
        z = np.array([[x], [y]], dtype=np.float32)

        # Measurement Residual: y = z - H * x'
        y_residual = z - np.dot(self.H, self.x)

        # Residual Covariance: S = H * P' * H.T + R
        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R

        # Kalman Gain: K = P' * H.T * inv(S)
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))

        # Update State: x = x' + K * y
        self.x = self.x + np.dot(K, y_residual)

        # Update Error Covariance: P = (I - K * H) * P'
        I = np.eye(4, dtype=np.float32)
        self.P = np.dot((I - np.dot(K, self.H)), self.P)

        # 4. Intent Prediction (Lookahead)
        # Project state into the future to hide latency
        lookahead = KF_PREDICTION_TIME
        pred_x = self.x[0] + self.x[2] * lookahead
        pred_y = self.x[1] + self.x[3] * lookahead

        # Clamp to screen bounds
        final_x = max(0.0, min(1.0, float(pred_x)))
        final_y = max(0.0, min(1.0, float(pred_y)))

        return (final_x, final_y)

    def set_drag_mode(self, is_dragging: bool):
        # We can dynamically tune R here if needed
        # e.g. lower R (trust measurement) when dragging for precision
        pass
