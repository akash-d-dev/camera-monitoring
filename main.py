import cv2
import json
import time
import sys
from typing import List
from screen_capture import ScreenCapture
from motion_detector import DetectionZone, MotionDetectorFactory
from alert_manager import AlertManager


class CameraMonitor:
    def __init__(self, config_file: str = "config.json"):
        self.config_file = config_file
        self.config = self._load_config()
        self.running = False
        
        self.screen_capture = ScreenCapture(self.config.get("screen_region"))
        
        self.detector = MotionDetectorFactory.create(
            detector_type=self.config.get("detector_type", "basic"),
            sensitivity=self.config.get("sensitivity", 25),
            min_area=self.config.get("min_area", 500)
        )
        
        self.alert_manager = AlertManager(
            sound_file=self.config.get("alert_sound", "alert.wav"),
            cooldown=self.config.get("alert_cooldown", 5)
        )
        
        self.zones: List[DetectionZone] = []
        self._load_zones()
        
        self.fps = self.config.get("fps", 10)
        self.frame_skip = self.config.get("frame_skip", 2)
        self.frame_counter = 0
        
        self.show_preview = True
        self.motion_detected_flag = False
        self.motion_display_time = 0
    
    def _load_config(self) -> dict:
        try:
            with open(self.config_file, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"Error: Config file '{self.config_file}' not found!")
            print("Please run 'python zone_selector.py' first to set up detection zones.")
            sys.exit(1)
    
    def _load_zones(self):
        zone_data = self.config.get("detection_zones", [])
        self.zones = [DetectionZone.from_dict(z) for z in zone_data]
        
        if not self.zones:
            print("Warning: No detection zones configured. Monitoring entire screen.")
        else:
            active_zones = [z.name for z in self.zones if z.enabled]
            print(f"Loaded {len(active_zones)} active zone(s): {', '.join(active_zones)}")
    
    def _draw_overlay(self, frame, motion_detected=False):
        current_time = time.time()
        
        for zone in self.zones:
            if zone.enabled:
                color = (0, 255, 0)
                thickness = 2
                
                if motion_detected and current_time - self.motion_display_time < 1.0:
                    color = (0, 0, 255)
                    thickness = 3
                
                corners = zone.get_corners()
                cv2.polylines(frame, [corners], True, color, thickness)
                
                label = zone.name
                if zone.rotation != 0:
                    label += f" ({int(zone.rotation)}°)"
                
                label_pos = tuple(corners[0])
                cv2.putText(
                    frame,
                    label,
                    (label_pos[0], label_pos[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )
        
        status_text = "MONITORING" if self.running else "PAUSED"
        status_color = (0, 255, 0) if self.running else (0, 0, 255)
        
        if motion_detected and current_time - self.motion_display_time < 1.0:
            status_text = "*** MOTION DETECTED ***"
            status_color = (0, 0, 255)
        
        cv2.putText(
            frame,
            status_text,
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            status_color,
            2
        )
        
        sound_status = "PLAYING" if self.alert_manager.is_playing() else "READY"
        cv2.putText(
            frame,
            f"Alert: {sound_status}",
            (10, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )
        
        return frame
    
    def start(self):
        print("\n=== Camera Monitor Started ===")
        print(f"Detector Type: {self.config.get('detector_type', 'basic')}")
        print(f"Sensitivity: {self.config.get('sensitivity', 25)}")
        print(f"Min Motion Area: {self.config.get('min_area', 500)}")
        print(f"FPS: {self.fps}")
        print(f"Alert Cooldown: {self.config.get('alert_cooldown', 5)}s")
        print("\nControls:")
        print("  - Press 'p' to toggle preview window (ON by default)")
        print("  - Press 'r' to reset detector")
        print("  - Press 'q' to quit")
        print("\nPreview window will show monitored region with detection zones.")
        print("Monitoring...\n")
        
        self.running = True
        frame_delay = 1.0 / self.fps
        
        if self.show_preview:
            cv2.namedWindow('Camera Monitor', cv2.WINDOW_NORMAL)
            cv2.resizeWindow('Camera Monitor', 800, 600)
        
        try:
            while self.running:
                start_time = time.time()
                
                self.frame_counter += 1
                
                if self.frame_counter % self.frame_skip != 0:
                    time.sleep(frame_delay)
                    continue
                
                frame = self.screen_capture.capture()
                
                motion_detected, detected_zones = self.detector.detect(frame, self.zones)
                
                if motion_detected:
                    self.motion_detected_flag = True
                    self.motion_display_time = time.time()
                    self.alert_manager.play_alert(detected_zones)
                
                if self.show_preview:
                    display_frame = self._draw_overlay(frame.copy(), self.motion_detected_flag)
                    
                    if time.time() - self.motion_display_time > 1.0:
                        self.motion_detected_flag = False
                    
                    cv2.imshow('Camera Monitor', display_frame)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('p'):
                        self.show_preview = False
                        cv2.destroyAllWindows()
                    elif key == ord('r'):
                        self.detector.reset()
                        print("Detector reset")
                else:
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('p'):
                        self.show_preview = True
                        cv2.namedWindow('Camera Monitor', cv2.WINDOW_NORMAL)
                        cv2.resizeWindow('Camera Monitor', 800, 600)
                
                elapsed = time.time() - start_time
                sleep_time = max(0, frame_delay - elapsed)
                time.sleep(sleep_time)
        
        except KeyboardInterrupt:
            print("\nShutting down...")
        
        finally:
            self.stop()
    
    def stop(self):
        self.running = False
        self.screen_capture.close()
        self.alert_manager.stop()
        cv2.destroyAllWindows()
        print("Camera monitor stopped")


if __name__ == "__main__":
    monitor = CameraMonitor()
    monitor.start()

