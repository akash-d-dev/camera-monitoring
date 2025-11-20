import cv2
import json
import numpy as np
from typing import List, Tuple, Optional
from screen_capture import ScreenCapture
from motion_detector import DetectionZone


class ZoneSelector:
    def __init__(self, config_file: str = "config.json"):
        self.config_file = config_file
        self.config = self._load_config()
        self.screen_capture = None
        self.zones: List[DetectionZone] = []
        self.current_zone_start: Optional[Tuple[int, int]] = None
        self.current_mouse_pos: Optional[Tuple[int, int]] = None
        self.drawing = False
        self.base_frame = None
        self.selected_zone_idx: Optional[int] = None
        self.rotating_mode = False
        self.colors = [
            (0, 255, 0), (255, 0, 0), (0, 0, 255),
            (255, 255, 0), (255, 0, 255), (0, 255, 255)
        ]
    
    def _load_config(self) -> dict:
        try:
            with open(self.config_file, 'r') as f:
                config = json.load(f)
                
                if "detection_zones" in config:
                    self.zones = [DetectionZone.from_dict(z) for z in config["detection_zones"]]
                
                return config
        except FileNotFoundError:
            return {
                "screen_region": {"top": 0, "left": 0, "width": 1920, "height": 1080},
                "detection_zones": []
            }
    
    def _save_config(self):
        self.config["detection_zones"] = [zone.to_dict() for zone in self.zones]
        
        with open(self.config_file, 'w') as f:
            json.dump(self.config, f, indent=2)
        
        print(f"Configuration saved to {self.config_file}")
    
    def _mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.current_zone_start = (x, y)
            self.current_mouse_pos = (x, y)
        
        elif event == cv2.EVENT_MOUSEMOVE:
            self.current_mouse_pos = (x, y)
        
        elif event == cv2.EVENT_LBUTTONUP:
            if self.drawing and self.current_zone_start:
                x1, y1 = self.current_zone_start
                x2, y2 = x, y
                
                left = min(x1, x2)
                top = min(y1, y2)
                width = abs(x2 - x1)
                height = abs(y2 - y1)
                
                if width > 20 and height > 20:
                    zone_name = f"zone_{len(self.zones) + 1}"
                    zone = DetectionZone(zone_name, left, top, width, height)
                    self.zones.append(zone)
                    self.selected_zone_idx = len(self.zones) - 1
                    print(f"Added {zone_name}: ({left}, {top}) {width}x{height} - Use arrow keys to rotate")
                
                self.drawing = False
                self.current_zone_start = None
    
    def _draw_zones(self, frame: np.ndarray) -> np.ndarray:
        display_frame = frame.copy()
        
        for idx, zone in enumerate(self.zones):
            color = self.colors[idx % len(self.colors)]
            thickness = 3 if idx == self.selected_zone_idx else 2
            
            corners = zone.get_corners()
            cv2.polylines(display_frame, [corners], True, color, thickness)
            
            center = zone.get_center()
            cv2.circle(display_frame, center, 5, color, -1)
            
            label = f"{zone.name}"
            if zone.rotation != 0:
                label += f" ({int(zone.rotation)}°)"
            label += f" {'ON' if zone.enabled else 'OFF'}"
            
            label_pos = tuple(corners[0])
            cv2.putText(
                display_frame,
                label,
                (label_pos[0], label_pos[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )
        
        if self.drawing and self.current_zone_start and self.current_mouse_pos:
            cv2.rectangle(
                display_frame,
                self.current_zone_start,
                self.current_mouse_pos,
                (255, 255, 255),
                2
            )
        
        return display_frame
    
    def _select_screen_region(self) -> Optional[dict]:
        print("\n=== Step 1: Select Camera Window ===")
        
        temp_capture = ScreenCapture()
        monitors = temp_capture.get_all_monitors()
        
        print(f"Detected {len(monitors) - 1} monitor(s):")
        for idx, monitor in enumerate(monitors[1:], 1):
            print(f"  Monitor {idx}: {monitor['width']}x{monitor['height']} at ({monitor['left']}, {monitor['top']})")
        
        print("\nInstructions:")
        print("  - You'll see ALL your screens combined")
        print("  - Click and drag to select the camera window region")
        print("  - Press 's' to confirm selection")
        print("  - Press 'q' to use full screen")
        print()
        
        base_screenshot = temp_capture.capture_all_screens()
        screen_offset = monitors[0]
        temp_capture.close()
        
        region_start = None
        region_end = None
        drawing = False
        current_pos = None
        
        def mouse_callback(event, x, y, flags, param):
            nonlocal region_start, region_end, drawing, current_pos
            
            if event == cv2.EVENT_LBUTTONDOWN:
                drawing = True
                region_start = (x, y)
                current_pos = (x, y)
            elif event == cv2.EVENT_MOUSEMOVE:
                current_pos = (x, y)
            elif event == cv2.EVENT_LBUTTONUP:
                if drawing:
                    region_end = (x, y)
                    drawing = False
        
        cv2.namedWindow('Select Camera Window', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Select Camera Window', 1280, 720)
        cv2.setMouseCallback('Select Camera Window', mouse_callback)
        
        scale_factor = min(1280 / base_screenshot.shape[1], 720 / base_screenshot.shape[0])
        
        while True:
            display = base_screenshot.copy()
            
            if region_start and region_end:
                x1, y1 = region_start
                x2, y2 = region_end
                cv2.rectangle(display, region_start, region_end, (0, 255, 0), 3)
                
                width = abs(x2 - x1)
                height = abs(y2 - y1)
                cv2.putText(display, f"{width}x{height}", (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            if drawing and region_start and current_pos:
                cv2.rectangle(display, region_start, current_pos, (255, 255, 0), 2)
            
            cv2.putText(display, "ALL SCREENS - Draw rectangle around camera window | S=Confirm | Q=Full Screen",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            display_resized = cv2.resize(display, None, fx=scale_factor, fy=scale_factor)
            cv2.imshow('Select Camera Window', display_resized)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('s') and region_start and region_end:
                x1, y1 = region_start
                x2, y2 = region_end
                
                left = int(min(x1, x2) / scale_factor)
                top = int(min(y1, y2) / scale_factor)
                width = int(abs(x2 - x1) / scale_factor)
                height = int(abs(y2 - y1) / scale_factor)
                
                left += screen_offset['left']
                top += screen_offset['top']
                
                if width > 100 and height > 100:
                    cv2.destroyAllWindows()
                    print(f"Selected region: {width}x{height} at ({left}, {top})")
                    return {"top": top, "left": left, "width": width, "height": height}
                else:
                    print("Region too small, please select a larger area")
            elif key == ord('q'):
                cv2.destroyAllWindows()
                print("Using full screen")
                return None
        
        cv2.destroyAllWindows()
        return None
    
    def run(self):
        screen_region = self._select_screen_region()
        
        if screen_region:
            self.config["screen_region"] = screen_region
            self.screen_capture = ScreenCapture(screen_region)
        else:
            self.screen_capture = ScreenCapture(self.config.get("screen_region"))
        
        print("\n=== Step 2: Define Detection Zones ===")
        print("Instructions:")
        print("  - Click and drag to draw detection zones")
        print("  - Press 1-9 to select zone (by number)")
        print("  - Press LEFT/RIGHT arrow to rotate selected zone by 5°")
        print("  - Press UP/DOWN arrow to rotate by 15°")
        print("  - Press 'z' to undo last zone")
        print("  - Press 'c' to clear all zones")
        print("  - Press 's' to save and exit")
        print("  - Press 'q' to quit without saving")
        print("  - Press SPACE to refresh the screen capture")
        print()
        
        self.base_frame = self.screen_capture.capture()
        
        cv2.namedWindow('Zone Setup')
        cv2.setMouseCallback('Zone Setup', self._mouse_callback)
        
        while True:
            display_frame = self._draw_zones(self.base_frame)
            
            info_text = f"Zones: {len(self.zones)} | S=Save | C=Clear | Z=Undo"
            if self.selected_zone_idx is not None and self.selected_zone_idx < len(self.zones):
                zone = self.zones[self.selected_zone_idx]
                info_text += f" | Selected: {zone.name} ({int(zone.rotation)}°) - Use arrows to rotate"
            
            cv2.putText(
                display_frame,
                info_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                2
            )
            
            cv2.imshow('Zone Setup', display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('s'):
                self._save_config()
                print(f"Saved {len(self.zones)} zone(s)")
                break
            elif key == ord('q'):
                print("Quit without saving")
                break
            elif key == ord('c'):
                self.zones.clear()
                self.selected_zone_idx = None
                print("All zones cleared")
            elif key == ord('z'):
                if self.zones:
                    removed = self.zones.pop()
                    if self.selected_zone_idx is not None and self.selected_zone_idx >= len(self.zones):
                        self.selected_zone_idx = None
                    print(f"Removed {removed.name}")
            elif key == ord(' '):
                self.base_frame = self.screen_capture.capture()
                print("Screen capture refreshed")
            elif key >= ord('1') and key <= ord('9'):
                zone_idx = key - ord('1')
                if zone_idx < len(self.zones):
                    self.selected_zone_idx = zone_idx
                    print(f"Selected {self.zones[zone_idx].name}")
            elif key == 81 or key == 2:
                if self.selected_zone_idx is not None and self.selected_zone_idx < len(self.zones):
                    self.zones[self.selected_zone_idx].rotation -= 5
                    self.zones[self.selected_zone_idx].rotation %= 360
                    print(f"Rotated to {self.zones[self.selected_zone_idx].rotation}°")
            elif key == 83 or key == 3:
                if self.selected_zone_idx is not None and self.selected_zone_idx < len(self.zones):
                    self.zones[self.selected_zone_idx].rotation += 5
                    self.zones[self.selected_zone_idx].rotation %= 360
                    print(f"Rotated to {self.zones[self.selected_zone_idx].rotation}°")
            elif key == 82 or key == 0:
                if self.selected_zone_idx is not None and self.selected_zone_idx < len(self.zones):
                    self.zones[self.selected_zone_idx].rotation += 15
                    self.zones[self.selected_zone_idx].rotation %= 360
                    print(f"Rotated to {self.zones[self.selected_zone_idx].rotation}°")
            elif key == 84 or key == 1:
                if self.selected_zone_idx is not None and self.selected_zone_idx < len(self.zones):
                    self.zones[self.selected_zone_idx].rotation -= 15
                    self.zones[self.selected_zone_idx].rotation %= 360
                    print(f"Rotated to {self.zones[self.selected_zone_idx].rotation}°")
        
        cv2.destroyAllWindows()
        self.screen_capture.close()


if __name__ == "__main__":
    selector = ZoneSelector()
    selector.run()

