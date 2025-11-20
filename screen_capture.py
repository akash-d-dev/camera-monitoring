import mss
import numpy as np
import cv2
from typing import Optional, Dict


class ScreenCapture:
    def __init__(self, region: Optional[Dict[str, int]] = None):
        self.sct = mss.mss()
        self.region = region or {"top": 0, "left": 0, "width": 1920, "height": 1080}
        self._validate_region()
    
    def _validate_region(self):
        monitors = self.sct.monitors
        if len(monitors) > 1:
            primary = monitors[1]
            if self.region["width"] > primary["width"]:
                self.region["width"] = primary["width"]
            if self.region["height"] > primary["height"]:
                self.region["height"] = primary["height"]
    
    def capture(self) -> np.ndarray:
        screenshot = self.sct.grab(self.region)
        frame = np.array(screenshot)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        return frame
    
    def capture_gray(self) -> np.ndarray:
        frame = self.capture()
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    def get_screen_dimensions(self) -> Dict[str, int]:
        monitors = self.sct.monitors
        if len(monitors) > 1:
            primary = monitors[1]
            return {
                "width": primary["width"],
                "height": primary["height"]
            }
        return {"width": 1920, "height": 1080}
    
    def get_all_monitors(self) -> list:
        return self.sct.monitors
    
    def capture_all_screens(self) -> np.ndarray:
        all_screens = self.sct.monitors[0]
        screenshot = self.sct.grab(all_screens)
        frame = np.array(screenshot)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        return frame
    
    def update_region(self, region: Dict[str, int]):
        self.region = region
        self._validate_region()
    
    def close(self):
        self.sct.close()

