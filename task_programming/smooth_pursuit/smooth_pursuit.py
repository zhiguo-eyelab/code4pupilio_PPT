#!/usr/bin/env python
# Simplified Smooth Pursuit Task – Lissajous Pattern (SLOW for beginners)
# A red dot follows a slow, smooth Lissajous curve.

import os
import pygame
from pygame.locals import *
import numpy as np
from pupilio import Pupilio, DefaultConfig

# ---------- CONFIGURATION ----------
show_gaze = True           # Show green gaze cursor?
duration = 30000           # Total pursuit time (30 seconds – slow and relaxing)

# Lissajous parameters – SLOW frequencies for comfortable pursuit
amp_x = 600                # Horizontal amplitude (pixels from center)
amp_y = 400                # Vertical amplitude
freq_x = 0.1               # 0.1 Hz = one cycle every 10 seconds
freq_y = 0.0667            # 0.0667 Hz = one cycle every 15 seconds (ratio 3:2)
phase_x = 0
phase_y = 0

# Screen dimensions
scn_width, scn_height = 1920, 1080

# ---------- INIT PYGAME & TRACKER ----------
pygame.init()
win = pygame.display.set_mode((scn_width, scn_height), FULLSCREEN | HWSURFACE)
pygame.mouse.set_visible(False)

config = DefaultConfig()
config.look_ahead = 4
config.active_eye = 0
pupil_io = Pupilio(config)

pupil_io.create_session(session_name="lissajous_slow")
pupil_io.calibration_draw(validate=True, hands_free=False, screen=win)
pupil_io.start_sampling()
pygame.time.wait(100)

# ---------- HELPER FUNCTIONS ----------
def draw_gaze_cursor():
    left, right, bino = pupil_io.get_current_gaze()
    status, gx, gy = bino
    if status:
        pygame.draw.circle(win, (0, 255, 0), (int(gx), int(gy)), 50, 5)

# ---------- TASK SEQUENCE ----------
start_x = amp_x * np.sin(phase_x) + scn_width // 2
start_y = scn_height // 2 + amp_y * np.sin(phase_y)

# Flash starting dot 5 times
for _ in range(5):
    win.fill((128, 128, 128))
    pygame.draw.circle(win, (255, 0, 0), (int(start_x), int(start_y)), 25)
    pygame.display.flip()
    pygame.time.delay(200)
    win.fill((128, 128, 128))
    pygame.display.flip()
    pygame.time.delay(200)

# Start movement
pupil_io.set_trigger(101)
movement_start = pygame.time.get_ticks()

# Use a clock to limit frame rate (smooth, consistent speed)
clock = pygame.time.Clock()

while True:
    # Keep GUI responsive – prevents freezing
    pygame.event.pump()

    time_elapsed = (pygame.time.get_ticks() - movement_start) / 1000.0

    # Lissajous position with slow frequencies
    tar_x = amp_x * np.sin(2 * np.pi * freq_x * time_elapsed + phase_x) + scn_width // 2
    tar_y = scn_height // 2 + amp_y * np.sin(2 * np.pi * freq_y * time_elapsed + phase_y)

    # Draw
    win.fill((128, 128, 128))
    pygame.draw.circle(win, (255, 0, 0), (int(tar_x), int(tar_y)), 25)
    if show_gaze:
        draw_gaze_cursor()
    pygame.display.flip()

    # Timeout check
    if pygame.time.get_ticks() - movement_start >= duration:
        break

    # Limit to 60 FPS – ensures the dot moves smoothly and not too fast
    clock.tick(60)

# End
win.fill((128, 128, 128))
pygame.display.flip()
pupil_io.set_trigger(201)
pygame.time.wait(500)

# ---------- SAVE DATA ----------
pygame.time.wait(100)
pupil_io.stop_sampling()
data_dir = "./data"
os.makedirs(data_dir, exist_ok=True)
data_file = os.path.join(data_dir, "lissajous_slow.csv")
pupil_io.save_data(data_file)

pupil_io.release()
pygame.quit()
print(f"Data saved to {data_file}")