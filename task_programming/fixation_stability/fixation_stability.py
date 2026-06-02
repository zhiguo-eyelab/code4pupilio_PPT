#!/usr/bin/env python
# Simplified Fixation Stability Task (for beginners)
# Shows central cross, periodically flashes a red distractor dot.

import os
import pygame
from pygame.locals import *
import random
import numpy as np
from pupilio import Pupilio, DefaultConfig

# ---------- CONFIGURATION ----------
show_gaze = True          # Show green gaze cursor?
max_duration = 30 * 1000  # 30 seconds total testing time
base_fixation_duration = 6 * 1000  # 6 seconds initial fixation

# ---------- INIT PYGAME & TRACKER ----------
pygame.init()
scn_width, scn_height = (1920, 1080)
win = pygame.display.set_mode((scn_width, scn_height), FULLSCREEN | HWSURFACE)
pygame.mouse.set_visible(False)

# Tracker setup
config = DefaultConfig()
config.look_ahead = 4
config.active_eye = 0   # binocular
pupil_io = Pupilio(config)

pupil_io.create_session(session_name="fixation_stability_demo")
pupil_io.calibration_draw(validate=True, hands_free=False, screen=win)
pupil_io.start_sampling()
pygame.time.wait(100)

# ---------- HELPER FUNCTIONS ----------
def draw_cross():
    """Draw a green fixation cross at screen center."""
    cx, cy = scn_width // 2, scn_height // 2
    pygame.draw.line(win, (0, 255, 0), (cx - 20, cy), (cx + 20, cy), 7)
    pygame.draw.line(win, (0, 255, 0), (cx, cy - 20), (cx, cy + 20), 7)

def draw_gaze_cursor():
    """Get current gaze and draw a green circle."""
    left, right, bino = pupil_io.get_current_gaze()
    status, gx, gy = bino
    if status:   # valid gaze
        pygame.draw.circle(win, (0, 255, 0), (int(gx), int(gy)), 50, 5)

# ---------- TASK SEQUENCE ----------

# 1. Initial fixation (6 seconds)
win.fill((128, 128, 128))
draw_cross()
pygame.display.flip()
pupil_io.set_trigger(100)          # fixation onset
t_start = pygame.time.get_ticks()
while pygame.time.get_ticks() - t_start < base_fixation_duration:
    pygame.event.pump()            # keep window responsive
    if show_gaze:
        win.fill((128, 128, 128))
        draw_cross()
        draw_gaze_cursor()
        pygame.display.flip()
    else:
        pygame.time.wait(10)

# 2. Testing phase: distractor appears at random locations, with random durations
testing_onset = pygame.time.get_ticks()
while pygame.time.get_ticks() - testing_onset < max_duration:
    # Random distractor parameters
    show_time = random.randint(500, 2500)        # ms distractor visible
    wait_time = 3000 - show_time                 # ms only fixation (no distractor)
    # Random polar angle and position (2 degrees of visual angle ≈ 112 pixels at 57 cm, 56 px/deg)
    deg = random.uniform(0, 360) * np.pi / 180
    r = 56 * 2   # 2 degrees in pixels (assuming 56 px/deg)
    dis_x = scn_width // 2 + int(np.sin(deg) * r)
    dis_y = scn_height // 2 + int(np.cos(deg) * r)

    # Show distractor
    t0 = pygame.time.get_ticks()
    while pygame.time.get_ticks() - t0 < show_time:
        pygame.event.pump()
        win.fill((128, 128, 128))
        draw_cross()
        pygame.draw.circle(win, (255, 0, 0), (dis_x, dis_y), 25)
        if show_gaze:
            draw_gaze_cursor()
        pygame.display.flip()

    # Show only fixation (no distractor)
    t0 = pygame.time.get_ticks()
    while pygame.time.get_ticks() - t0 < wait_time:
        pygame.event.pump()
        win.fill((128, 128, 128))
        draw_cross()
        if show_gaze:
            draw_gaze_cursor()
        pygame.display.flip()

# 3. End of block
win.fill((128, 128, 128))
pygame.display.flip()
pupil_io.set_trigger(101)          # fixation offset

# ---------- SAVE DATA & CLEAN UP ----------
pygame.time.wait(100)
pupil_io.stop_sampling()
data_dir = "./data"
os.makedirs(data_dir, exist_ok=True)
data_file = os.path.join(data_dir, "fixation_stability.csv")
pupil_io.save_data(data_file)

pupil_io.release()
pygame.quit()
print(f"Data saved to {data_file}")