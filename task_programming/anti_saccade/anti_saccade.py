#!/usr/bin/env python
# Simplified Anti‑Saccade Task (gap vs. overlap) – with on‑screen feedback
# Fixation cross -> target appears left/right. Participant must look to the opposite side.
# Gap: fixation disappears 200ms before target; Overlap: fixation stays.

import os
import pygame
from pygame.locals import *
import random
import numpy as np
from pupilio import Pupilio, DefaultConfig

# ---------- CONFIGURATION ----------
show_gaze = True              # Show green gaze cursor?
test_trials = 20              # Number of test trials
max_saccade_time = 800        # Max time to make saccade (ms)
fixation_duration = 2000      # Initial fixation duration (ms)
gap_duration = 200            # Gap period (fixation off before target)
iti_duration = 1200           # Inter‑trial interval (ms)
feedback_duration = 800       # How long to show feedback (ms)

# Target positions (x, y)
left_pos  = (1920 // 4, 1080 // 2)
right_pos = (1920 * 3 // 4, 1080 // 2)

# Condition list: (condition, target_side, correct_side, trigger_base)
# Gap: base triggers 10/20; Overlap: 30/40
conditions = [
    ('gap',    'left',  'right', 10),
    ('gap',    'right', 'left',  20),
    ('overlap', 'left', 'right', 30),
    ('overlap', 'right','left',  40)
]

# Create trial list, randomize
trial_list = conditions * (test_trials // len(conditions) + 1)
trial_list = trial_list[:test_trials]
random.shuffle(trial_list)

# Screen dimensions
scn_w, scn_h = 1920, 1080

# ---------- INIT PYGAME & TRACKER ----------
pygame.init()
win = pygame.display.set_mode((scn_w, scn_h), FULLSCREEN | HWSURFACE)
pygame.mouse.set_visible(False)

config = DefaultConfig()
config.look_ahead = 4
config.active_eye = 0   # binocular
pupil_io = Pupilio(config)

pupil_io.create_session(session_name="antisaccade_demo")
pupil_io.calibration_draw(validate=True, hands_free=False, screen=win)
pupil_io.start_sampling()
pygame.time.wait(100)

# ---------- HELPER FUNCTIONS ----------
def draw_cross(color=(0,255,0), size=20, thick=7):
    cx, cy = scn_w//2, scn_h//2
    pygame.draw.line(win, color, (cx-size, cy), (cx+size, cy), thick)
    pygame.draw.line(win, color, (cx, cy-size), (cx, cy+size), thick)

def draw_target(x, y, color=(255,0,0), radius=25):
    pygame.draw.circle(win, color, (int(x), int(y)), radius)

def draw_gaze_cursor():
    left, right, bino = pupil_io.get_current_gaze()
    status, gx, gy = bino
    if status:
        pygame.draw.circle(win, (0,255,0), (int(gx), int(gy)), 50, 5)

def show_feedback(correct):
    """Show green 'Correct' or red 'Wrong' on screen."""
    win.fill((128,128,128))
    font = pygame.font.Font(None, 72)
    if correct:
        text = font.render("Correct", True, (0,255,0))
    else:
        text = font.render("Wrong", True, (255,0,0))
    win.blit(text, (scn_w//2 - text.get_width()//2, scn_h//2 - text.get_height()//2))
    pygame.display.flip()
    pygame.time.wait(feedback_duration)

def wait_for_saccade(correct_pos, max_time_ms, cond):
    """Wait for gaze to land within 3° of correct (opposite) target. Returns bool."""
    tar_x, tar_y = correct_pos
    start = pygame.time.get_ticks()
    success = False
    while not success:
        pygame.event.pump()
        left, right, bino = pupil_io.get_current_gaze()
        status, gx, gy = bino
        if status:
            dist_deg = np.hypot(tar_x - gx, tar_y - gy) / 56.0  # approx px/deg
            if dist_deg < 3.0:
                success = True
                break
        # Redraw current screen (target still visible)
        win.fill((128,128,128))
        if cond == 'overlap':
            draw_cross()
        draw_target(*target_positions[target_side])  # show actual target (red)
        if show_gaze:
            draw_gaze_cursor()
        pygame.display.flip()
        if pygame.time.get_ticks() - start > max_time_ms:
            break
        pygame.time.wait(10)
    return success

# ---------- INSTRUCTIONS ----------
def show_instructions():
    win.fill((128,128,128))
    font = pygame.font.Font(None, 48)
    line1 = font.render("Look at the OPPOSITE side of the red dot", True, (255,255,255))
    line2 = font.render("Press ENTER to start", True, (255,255,255))
    win.blit(line1, (scn_w//2 - line1.get_width()//2, scn_h//2 - 50))
    win.blit(line2, (scn_w//2 - line2.get_width()//2, scn_h//2 + 50))
    pygame.display.flip()
    waiting = True
    while waiting:
        for ev in pygame.event.get():
            if ev.type == KEYDOWN and ev.key == K_RETURN:
                waiting = False
        pygame.time.wait(10)

show_instructions()

# ---------- RUN TEST TRIALS ----------
print(f"Starting {test_trials} anti‑saccade trials...")
correct_count = 0
trial_data = []

for idx, (cond, target_side, correct_side, base) in enumerate(trial_list, 1):
    print(f"Trial {idx}/{test_trials}: {cond} - target {target_side} (look {correct_side})")
    
    # Get coordinates
    target_pos = left_pos if target_side == 'left' else right_pos
    correct_pos = left_pos if correct_side == 'left' else right_pos
    
    # ---- Fixation ----
    win.fill((128,128,128))
    draw_cross()
    if show_gaze: draw_gaze_cursor()
    pygame.display.flip()
    pupil_io.set_trigger(base + 1)   # fixation onset
    pygame.time.wait(fixation_duration)
    
    # ---- Gap (if any) ----
    if cond == 'gap':
        win.fill((128,128,128))
        if show_gaze: draw_gaze_cursor()
        pygame.display.flip()
        pupil_io.set_trigger(base + 2)   # gap onset
        pygame.time.wait(gap_duration)
    
    # ---- Target onset ----
    win.fill((128,128,128))
    if cond == 'overlap':
        draw_cross()
    draw_target(*target_pos)   # red dot at target location
    if show_gaze: draw_gaze_cursor()
    pygame.display.flip()
    pupil_io.set_trigger(base + 3)   # target onset
    
    # ---- Wait for anti‑saccade ----
    correct = wait_for_saccade(correct_pos, max_saccade_time, cond)
    
    # ---- Feedback ----
    show_feedback(correct)
    if correct:
        correct_count += 1
    
    # ---- ITI ----
    win.fill((128,128,128))
    pygame.display.flip()
    pupil_io.set_trigger(base + 4)   # ITI onset
    pygame.time.wait(iti_duration)
    
    trial_data.append((cond, target_side, correct))

# ---------- FINAL ACCURACY ----------
win.fill((128,128,128))
font = pygame.font.Font(None, 56)
acc_text = font.render(f"Accuracy: {correct_count}/{test_trials} ({100*correct_count/test_trials:.0f}%)", True, (255,255,255))
win.blit(acc_text, (scn_w//2 - acc_text.get_width()//2, scn_h//2 - acc_text.get_height()//2))
pygame.display.flip()
pygame.time.wait(3000)

# ---------- SAVE DATA ----------
pupil_io.stop_sampling()
data_dir = "./data"
os.makedirs(data_dir, exist_ok=True)
data_file = os.path.join(data_dir, "antisaccade.csv")
pupil_io.save_data(data_file)
pupil_io.release()
pygame.quit()
print(f"Data saved to {data_file}")