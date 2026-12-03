"""
fps_counter.py
--------------
A tiny helper class that measures how many Frames Per Second (FPS)
the detection loop is achieving, and smooths the number so it
doesn't jump around wildly on screen.
"""

import time


class FPSCounter:
    """
    How it works:
    1. Every time a frame finishes processing, we note the current time.
    2. We compare it to the time of the previous frame -> that gap tells
       us how long one frame took.
    3. FPS = 1 / (time taken for one frame).
    4. We smooth the value with an exponential moving average (EMA) so the
       on-screen number doesn't flicker between e.g. 24 and 31 every frame.
    """

    def __init__(self, smoothing=0.9):
        self._prev_time = None
        self._fps = 0.0
        self.smoothing = smoothing  # closer to 1.0 = smoother, but slower to react to change

    def update(self):
        """Call this once per processed frame. Returns the current smoothed FPS."""
        current_time = time.time()

        if self._prev_time is None:
            # First frame -- we have nothing to compare against yet.
            self._prev_time = current_time
            return 0.0

        delta = current_time - self._prev_time
        self._prev_time = current_time

        if delta <= 0:
            return self._fps

        instant_fps = 1.0 / delta

        # Exponential moving average: mostly keep the old value, nudge it
        # slightly toward the newest reading. This is what keeps the
        # displayed number stable instead of jittery.
        self._fps = (self.smoothing * self._fps) + ((1 - self.smoothing) * instant_fps)
        return self._fps
