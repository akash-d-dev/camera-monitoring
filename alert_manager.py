import pygame
import time
import os
from typing import Optional


class AlertManager:
    def __init__(self, sound_file: str = "alert.wav", cooldown: int = 5):
        pygame.mixer.init()
        self.sound_file = sound_file
        self.cooldown = cooldown
        self.last_alert_time = 0
        self.sound = None
        self.use_music = False
        self._load_sound()
    
    def _load_sound(self):
        if os.path.exists(self.sound_file):
            try:
                if self.sound_file.lower().endswith('.mp3'):
                    pygame.mixer.music.load(self.sound_file)
                    self.use_music = True
                    print(f"Loaded MP3 alert: {self.sound_file}")
                else:
                    self.sound = pygame.mixer.Sound(self.sound_file)
                    self.use_music = False
                    print(f"Loaded sound alert: {self.sound_file}")
            except pygame.error as e:
                print(f"Warning: Could not load sound file '{self.sound_file}': {e}")
                self._create_default_sound()
        else:
            print(f"Warning: Sound file '{self.sound_file}' not found. Using default beep.")
            self._create_default_sound()
    
    def _create_default_sound(self):
        try:
            sample_rate = 22050
            duration = 0.3
            frequency = 800
            
            import numpy as np
            samples = int(sample_rate * duration)
            wave = np.sin(2 * np.pi * frequency * np.linspace(0, duration, samples))
            wave = (wave * 32767).astype(np.int16)
            
            stereo_wave = np.column_stack((wave, wave))
            
            self.sound = pygame.sndarray.make_sound(stereo_wave)
        except Exception as e:
            print(f"Error creating default sound: {e}")
            self.sound = None
    
    def can_alert(self) -> bool:
        if self.use_music and pygame.mixer.music.get_busy():
            return False
        
        if not self.use_music:
            current_time = time.time()
            return (current_time - self.last_alert_time) >= self.cooldown
        
        return True
    
    def play_alert(self, detected_zones: Optional[list] = None):
        if not self.can_alert():
            return
        
        if self.use_music:
            pygame.mixer.music.play()
            if detected_zones:
                print(f"[ALERT] Motion detected in zones: {', '.join(detected_zones)}")
            else:
                print("[ALERT] Motion detected!")
        elif self.sound:
            self.sound.play()
            self.last_alert_time = time.time()
            
            if detected_zones:
                print(f"[ALERT] Motion detected in zones: {', '.join(detected_zones)}")
            else:
                print("[ALERT] Motion detected!")
    
    def update_cooldown(self, cooldown: int):
        self.cooldown = max(1, cooldown)
    
    def update_sound_file(self, sound_file: str):
        self.sound_file = sound_file
        self._load_sound()
    
    def is_playing(self) -> bool:
        if self.use_music:
            return pygame.mixer.music.get_busy()
        return False
    
    def stop(self):
        if self.use_music:
            pygame.mixer.music.stop()
        pygame.mixer.quit()

