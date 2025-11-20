import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from abc import ABC, abstractmethod


class DetectionZone:
    def __init__(self, name: str, x: int, y: int, width: int, height: int, enabled: bool = True, rotation: float = 0.0):
        self.name = name
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.enabled = enabled
        self.rotation = rotation
    
    def get_center(self) -> Tuple[int, int]:
        return (self.x + self.width // 2, self.y + self.height // 2)
    
    def get_corners(self) -> np.ndarray:
        center_x, center_y = self.get_center()
        
        half_w = self.width / 2
        half_h = self.height / 2
        
        corners = np.array([
            [-half_w, -half_h],
            [half_w, -half_h],
            [half_w, half_h],
            [-half_w, half_h]
        ])
        
        if self.rotation != 0:
            angle_rad = np.radians(self.rotation)
            cos_a = np.cos(angle_rad)
            sin_a = np.sin(angle_rad)
            rotation_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
            corners = corners @ rotation_matrix.T
        
        corners[:, 0] += center_x
        corners[:, 1] += center_y
        
        return corners.astype(np.int32)
    
    def get_mask(self, frame_shape: Tuple[int, int]) -> np.ndarray:
        mask = np.zeros(frame_shape, dtype=np.uint8)
        corners = self.get_corners()
        cv2.fillPoly(mask, [corners], 255)
        return mask
    
    def get_roi(self, frame: np.ndarray) -> np.ndarray:
        if self.rotation == 0:
            return frame[self.y:self.y + self.height, self.x:self.x + self.width]
        
        mask = self.get_mask(frame.shape[:2])
        masked = cv2.bitwise_and(frame, frame, mask=mask)
        
        corners = self.get_corners()
        x_min, y_min = corners.min(axis=0)
        x_max, y_max = corners.max(axis=0)
        
        return masked[y_min:y_max, x_min:x_max]
    
    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "enabled": self.enabled,
            "rotation": self.rotation
        }
    
    @staticmethod
    def from_dict(data: Dict) -> 'DetectionZone':
        return DetectionZone(
            name=data.get("name", "zone"),
            x=data["x"],
            y=data["y"],
            width=data["width"],
            height=data["height"],
            enabled=data.get("enabled", True),
            rotation=data.get("rotation", 0.0)
        )


class MotionDetectorBase(ABC):
    @abstractmethod
    def detect(self, frame: np.ndarray, zones: List[DetectionZone]) -> Tuple[bool, List[str]]:
        pass
    
    @abstractmethod
    def reset(self):
        pass


class BasicMotionDetector(MotionDetectorBase):
    def __init__(self, sensitivity: int = 25, min_area: int = 500):
        self.sensitivity = sensitivity
        self.min_area = min_area
        self.previous_frame = None
        self.kernel = np.ones((5, 5), np.uint8)
    
    def detect(self, frame: np.ndarray, zones: List[DetectionZone]) -> Tuple[bool, List[str]]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        
        if self.previous_frame is None:
            self.previous_frame = gray
            return False, []
        
        frame_delta = cv2.absdiff(self.previous_frame, gray)
        threshold = cv2.threshold(frame_delta, self.sensitivity, 255, cv2.THRESH_BINARY)[1]
        threshold = cv2.dilate(threshold, self.kernel, iterations=2)
        
        detected_zones = []
        motion_detected = False
        
        active_zones = [zone for zone in zones if zone.enabled]
        
        if not active_zones:
            contours, _ = cv2.findContours(threshold.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                if cv2.contourArea(contour) > self.min_area:
                    motion_detected = True
                    break
        else:
            for zone in active_zones:
                if zone.rotation == 0:
                    zone_threshold = zone.get_roi(threshold)
                    contours, _ = cv2.findContours(zone_threshold.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    
                    for contour in contours:
                        if cv2.contourArea(contour) > self.min_area:
                            motion_detected = True
                            detected_zones.append(zone.name)
                            break
                else:
                    zone_mask = zone.get_mask(threshold.shape)
                    zone_threshold = cv2.bitwise_and(threshold, zone_mask)
                    contours, _ = cv2.findContours(zone_threshold.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    
                    for contour in contours:
                        if cv2.contourArea(contour) > self.min_area:
                            motion_detected = True
                            detected_zones.append(zone.name)
                            break
        
        self.previous_frame = gray
        return motion_detected, detected_zones
    
    def reset(self):
        self.previous_frame = None
    
    def update_sensitivity(self, sensitivity: int):
        self.sensitivity = max(1, min(100, sensitivity))
    
    def update_min_area(self, min_area: int):
        self.min_area = max(100, min_area)


class AIObjectDetector(MotionDetectorBase):
    def __init__(self, confidence_threshold: float = 0.5):
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.class_names = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]
    
    def detect(self, frame: np.ndarray, zones: List[DetectionZone]) -> Tuple[bool, List[str]]:
        raise NotImplementedError("AI Object Detection not yet implemented. Use BasicMotionDetector for now.")
    
    def reset(self):
        pass


class MotionDetectorFactory:
    @staticmethod
    def create(detector_type: str, **kwargs) -> MotionDetectorBase:
        if detector_type == "basic":
            return BasicMotionDetector(
                sensitivity=kwargs.get("sensitivity", 25),
                min_area=kwargs.get("min_area", 500)
            )
        elif detector_type == "ai":
            return AIObjectDetector(
                confidence_threshold=kwargs.get("confidence_threshold", 0.5)
            )
        else:
            raise ValueError(f"Unknown detector type: {detector_type}")

