import math
import time as time_module
from typing import Optional
from pynput.mouse import Controller as MouseController, Button
from pynput.keyboard import Key, Controller as KeyboardController


class CursorController:
    """Controls system cursor with dead zone, click, and drag support."""

    def __init__(self, dead_zone_pixels: int = 3):
        self.mouse = MouseController()
        self.dead_zone = dead_zone_pixels
        self._last_x: Optional[int] = None
        self._last_y: Optional[int] = None
        self._is_button_down = False
        self._scroll_prev_x: Optional[float] = None
        self._scroll_prev_y: Optional[float] = None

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
        """Perform a single left click using direct CGEvent (faster than pynput)."""
        try:
            from Quartz import (
                CGEventCreateMouseEvent,
                CGEventPost,
                kCGEventLeftMouseDown,
                kCGEventLeftMouseUp,
                kCGHIDEventTap,
                CGEventSetIntegerValueField,
                kCGMouseEventClickState,
                CGEventSetFlags,
                CGWarpMouseCursorPosition,
            )
            from Quartz.CoreGraphics import CGPointMake

            pos = self.mouse.position
            point = CGPointMake(float(pos[0]), float(pos[1]))

            CGWarpMouseCursorPosition(point)
            time_module.sleep(0.005)

            # Down
            mouse_down = CGEventCreateMouseEvent(None, kCGEventLeftMouseDown, point, 0)
            CGEventSetIntegerValueField(mouse_down, kCGMouseEventClickState, 1)
            CGEventSetFlags(mouse_down, 0)
            CGEventPost(kCGHIDEventTap, mouse_down)

            time_module.sleep(0.020)

            # Up
            mouse_up = CGEventCreateMouseEvent(None, kCGEventLeftMouseUp, point, 0)
            CGEventSetIntegerValueField(mouse_up, kCGMouseEventClickState, 1)
            CGEventSetFlags(mouse_up, 0)
            CGEventPost(kCGHIDEventTap, mouse_up)

        except ImportError:
            self.mouse.click(Button.left, 1)

    def double_click(self):
        """Perform a double-click using direct CGEvent."""
        try:
            from Quartz import (
                CGEventCreateMouseEvent,
                CGEventPost,
                kCGEventLeftMouseDown,
                kCGEventLeftMouseUp,
                kCGHIDEventTap,
                CGEventSetIntegerValueField,
                kCGMouseEventClickState,
                CGEventSetFlags,
                CGWarpMouseCursorPosition,
            )
            from Quartz.CoreGraphics import CGPointMake

            pos = self.mouse.position
            point = CGPointMake(float(pos[0]), float(pos[1]))

            CGWarpMouseCursorPosition(point)
            time_module.sleep(0.005)

            # First click
            down1 = CGEventCreateMouseEvent(None, kCGEventLeftMouseDown, point, 0)
            CGEventSetIntegerValueField(down1, kCGMouseEventClickState, 1)
            CGEventSetFlags(down1, 0)
            CGEventPost(kCGHIDEventTap, down1)
            time_module.sleep(0.015)

            up1 = CGEventCreateMouseEvent(None, kCGEventLeftMouseUp, point, 0)
            CGEventSetIntegerValueField(up1, kCGMouseEventClickState, 1)
            CGEventSetFlags(up1, 0)
            CGEventPost(kCGHIDEventTap, up1)

            time_module.sleep(0.030)

            # Second click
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
            self.mouse.click(Button.left, 2)

    def scroll(self, dx: float, dy: float):
        """Scroll by delta amount using direct CGEvent for smooth scrolling."""
        try:
            from Quartz import (
                CGEventCreateScrollWheelEvent,
                CGEventPost,
                kCGScrollEventUnitPixel,
                kCGHIDEventTap,
            )

            scroll_sensitivity = 5.0
            raw_dx = dx * scroll_sensitivity
            raw_dy = -dy * scroll_sensitivity

            sign_dx = 1 if raw_dx >= 0 else -1
            sign_dy = 1 if raw_dy >= 0 else -1
            scroll_dx = int(sign_dx * (abs(raw_dx) ** 1.1))
            scroll_dy = int(sign_dy * (abs(raw_dy) ** 1.1))

            if scroll_dx != 0 or scroll_dy != 0:
                scroll_event = CGEventCreateScrollWheelEvent(
                    None,
                    kCGScrollEventUnitPixel,
                    2,  # Number of axes
                    scroll_dy,  # Vertical
                    scroll_dx,  # Horizontal
                )
                CGEventPost(kCGHIDEventTap, scroll_event)

        except ImportError:
            scroll_sensitivity = 5.0
            scroll_dx = int(dx * scroll_sensitivity)
            scroll_dy = int(-dy * scroll_sensitivity)
            if scroll_dx != 0 or scroll_dy != 0:
                self.mouse.scroll(scroll_dx, scroll_dy)

    def right_click(self):
        """Perform a single right click using direct CGEvent."""
        try:
            from Quartz import (
                CGEventCreateMouseEvent,
                CGEventPost,
                kCGEventRightMouseDown,
                kCGEventRightMouseUp,
                kCGHIDEventTap,
                CGEventSetIntegerValueField,
                kCGMouseEventClickState,
                CGEventSetFlags,
                CGWarpMouseCursorPosition,
            )
            from Quartz.CoreGraphics import CGPointMake

            pos = self.mouse.position
            point = CGPointMake(float(pos[0]), float(pos[1]))

            CGWarpMouseCursorPosition(point)
            time_module.sleep(0.005)

            mouse_down = CGEventCreateMouseEvent(None, kCGEventRightMouseDown, point, 1)
            CGEventSetIntegerValueField(mouse_down, kCGMouseEventClickState, 1)
            CGEventSetFlags(mouse_down, 0)
            CGEventPost(kCGHIDEventTap, mouse_down)

            time_module.sleep(0.020)

            mouse_up = CGEventCreateMouseEvent(None, kCGEventRightMouseUp, point, 1)
            CGEventSetIntegerValueField(mouse_up, kCGMouseEventClickState, 1)
            CGEventSetFlags(mouse_up, 0)
            CGEventPost(kCGHIDEventTap, mouse_up)

        except ImportError:
            self.mouse.click(Button.right, 1)

    def switch_space_left(self):
        """Switch to left Space/Desktop using Control+Left Arrow."""
        try:
            import subprocess

            script = """
            tell application "System Events"
                key code 123 using control down
            end tell
            """
            subprocess.run(["osascript", "-e", script], capture_output=True)
        except Exception as e:
            print(f"Failed to switch space left: {e}")

    def switch_space_right(self):
        """Switch to right Space/Desktop using Control+Right Arrow."""
        try:
            import subprocess

            script = """
            tell application "System Events"
                key code 124 using control down
            end tell
            """
            subprocess.run(["osascript", "-e", script], capture_output=True)
        except Exception as e:
            print(f"Failed to switch space right: {e}")

    def volume_up(self):
        """Increase system volume using pynput Media Keys."""
        try:
            keyboard = KeyboardController()
            keyboard.press(Key.media_volume_up)
            keyboard.release(Key.media_volume_up)
        except Exception as e:
            print(f"Failed to increase volume: {e}")

    def volume_down(self):
        """Decrease system volume using pynput Media Keys."""
        try:
            keyboard = KeyboardController()
            keyboard.press(Key.media_volume_down)
            keyboard.release(Key.media_volume_down)
        except Exception as e:
            print(f"Failed to decrease volume: {e}")

    def media_next(self):
        """Skip to next track using pynput Media Keys."""
        try:
            keyboard = KeyboardController()
            keyboard.press(Key.media_next)
            keyboard.release(Key.media_next)
        except Exception as e:
            print(f"Failed to skip next: {e}")

    def media_prev(self):
        """Skip to previous track using pynput Media Keys."""
        try:
            keyboard = KeyboardController()
            keyboard.press(Key.media_previous)
            keyboard.release(Key.media_previous)
        except Exception as e:
            print(f"Failed to skip prev: {e}")

    @property
    def is_button_down(self) -> bool:
        return self._is_button_down

    def reset(self):
        """Reset dead zone state and release buttons."""
        self._last_x = None
        self._last_y = None
        self._scroll_prev_x = None
        self._scroll_prev_y = None
        if self._is_button_down:
            self.mouse_up()
