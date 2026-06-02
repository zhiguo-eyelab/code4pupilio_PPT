#!/usr/bin/env python
# Simplified Pro‑Saccade Task (gap vs. overlap) – with on‑screen feedback
# Fixation cross -> target appears left/right. Gap: fixation disappears 200ms before target.
# Overlap: fixation stays on screen. After each trial, shows feedback (Correct / Too slow).

import os
import pygame
from pygame.locals import *
import random
import numpy as np
from pupilio import Pupilio, DefaultConfig

# ---------- CONFIGURATION ----------
show_gaze = True           # Show green gaze cursor?
test_trials = 20           # Number of test trials
max_saccade_time = 800     # Max time allowed to make a saccade (ms)
fixation_duration = 2000   # Initial fixation duration (ms)
gap_duration = 200         # Gap period (fixation off before target)
iti_duration = 1200        # Inter‑trial interval (ms)
feedback_duration = 800    # How long to show feedback (ms)

# Target positions (x pixels, y centered)
target_positions = {
    'left':  (1920 // 4, 1080 // 2),
    'right': (1920 * 3 // 4, 1080 // 2)
}

# Condition list: (condition_name, target_side, trigger_base)
# gap: base trigger 10 for left, 20 for right
# overlap: base trigger 30 for left, 40 for right
conditions = [
    ('gap', 'left', 10), ('gap', 'right', 20),
    ('overlap', 'left', 30), ('overlap', 'right', 40)
]

# Create trial list and randomize
trial_list = conditions * (test_trials // len(conditions) + 1)
trial_list = trial_list[:test_trials]
random.shuffle(trial_list)

# Screen dimensions
scn_width, scn_height = 1920, 1080

# ---------- INIT PYGAME & TRACKER ----------
pygame.init()
win = pygame.display.set_mode((scn_width, scn_height), FULLSCREEN | HWSURFACE)
pygame.mouse.set_visible(False)

config = DefaultConfig()
config.look_ahead = 4
config.active_eye = 0   # binocular
pupil_io = Pupilio(config)

pupil_io.create_session(session_name="prosaccade_demo")
pupil_io.calibration_draw(validate=True, hands_free=False, screen=win)
pupil_io.start_sampling()
pygame.time.wait(100)

# ---------- HELPER FUNCTIONS ----------
def draw_cross(color=(0, 255, 0), size=20, thickness=7):
    cx, cy = scn_width // 2, scn_height // 2
    pygame.draw.line(win, color, (cx - size, cy), (cx + size, cy), thickness)
    pygame.draw.line(win, color, (cx, cy - size), (cx, cy + size), thickness)

def draw_target(x, y, color=(255, 0, 0), radius=25):
    pygame.draw.circle(win, color, (int(x), int(y)), radius)

def draw_gaze_cursor():
    left, right, bino = pupil_io.get_current_gaze()
    status, gx, gy = bino
    if status:
        pygame.draw.circle(win, (0, 255, 0), (int(gx), int(gy)), 50, 5)

def show_feedback(is_correct):
    """Show green 'Correct' or red 'Too slow' on screen."""
    win.fill((128, 128, 128))
    font = pygame.font.Font(None, 72)
    if is_correct:
        text = font.render("Correct", True, (0, 255, 0))
    else:
        text = font.render("Too slow", True, (255, 0, 0))
    win.blit(text, (scn_width//2 - text.get_width()//2, scn_height//2 - text.get_height()//2))
    pygame.display.flip()
    pygame.time.wait(feedback_duration)

def wait_for_saccade(target_pos, max_time_ms, cond):
    """Wait for participant to look at target (within 3°). Returns bool (correct)."""
    tar_x, tar_y = target_pos
    start_time = pygame.time.get_ticks()
    responded = False
    correct = False
    
    while not responded:
        pygame.event.pump()
        left, right, bino = pupil_io.get_current_gaze()
        status, gx, gy = bino
        if status:
            # Distance in degrees (approx 56 px/deg)
            dist_deg = np.hypot(tar_x - gx, tar_y - gy) / 56.0
            if dist_deg < 3.0:
                correct = True
                break
        
        # Draw the current screen (target remains visible)
        win.fill((128, 128, 128))
        if cond == 'overlap':
            draw_cross()
        draw_target(tar_x, tar_y)
        if show_gaze:
            draw_gaze_cursor()
        pygame.display.flip()
        
        if pygame.time.get_ticks() - start_time > max_time_ms:
            break
        
        pygame.time.wait(10)
    
    return correct

def run_trial(cond, target_side, trigger_base):
    """Execute one trial: fixation → (gap) → target → wait for saccade → feedback."""
    target_pos = target_positions[target_side]
    
    # ---- Fixation period ----
    win.fill((128, 128, 128))
    draw_cross()
    if show_gaze:
        draw_gaze_cursor()
    pygame.display.flip()
    pupil_io.set_trigger(trigger_base + 1)   # fixation onset
    pygame.time.wait(fixation_duration)
    
    # ---- Gap condition: remove fixation before target ----
    if cond == 'gap':
        win.fill((128, 128, 128))   # blank screen
        if show_gaze:
            draw_gaze_cursor()
        pygame.display.flip()
        pupil_io.set_trigger(trigger_base + 2)   # gap onset
        pygame.time.wait(gap_duration)
    
    # ---- Target onset ----
    win.fill((128, 128, 128))
    if cond == 'overlap':
        draw_cross()
    draw_target(*target_pos)
    if show_gaze:
        draw_gaze_cursor()
    pygame.display.flip()
    pupil_io.set_trigger(trigger_base + 3)   # target onset
    
    # ---- Wait for saccade ----
    correct = wait_for_saccade(target_pos, max_saccade_time, cond)
    
    # ---- Show feedback on screen ----
    show_feedback(correct)
    
    # ---- ITI ----
    win.fill((128, 128, 128))
    pygame.display.flip()
    pupil_io.set_trigger(trigger_base + 4)   # ITI onset
    pygame.time.wait(iti_duration)
    
    return correct

# ---------- INSTRUCTIONS ----------
def show_instructions():
    win.fill((128, 128, 128))
    font = pygame.font.Font(None, 48)
    text1 = font.render("Look at the red dot as soon as it appears", True, (255,255,255))
    text2 = font.render("Press ENTER to start", True, (255,255,255))
    win.blit(text1, (scn_width//2 - text1.get_width()//2, scn_height//2 - 50))
    win.blit(text2, (scn_width//2 - text2.get_width()//2, scn_height//2 + 50))
    pygame.display.flip()
    waiting = True
    while waiting:
        for ev in pygame.event.get():
            if ev.type == KEYDOWN and ev.key == K_RETURN:
                waiting = False
        pygame.time.wait(10)

show_instructions()

# ---------- TESTING (no practice) ----------
print(f"Starting {test_trials} test trials...")
correct_count = 0
for i, (cond, side, base) in enumerate(trial_list, 1):
    print(f"Trial {i}/{test_trials}: {cond} {side}")
    correct = run_trial(cond, side, base)
    if correct:
        correct_count += 1

# Show final accuracy
win.fill((128, 128, 128))
font = pygame.font.Font(None, 56)
acc_text = font.render(f"Accuracy: {correct_count}/{test_trials} ({100*correct_count/test_trials:.0f}%)", True, (255,255,255))
win.blit(acc_text, (scn_width//2 - acc_text.get_width()//2, scn_height//2 - acc_text.get_height()//2))
pygame.display.flip()
pygame.time.wait(3000)

# ---------- SAVE DATA ----------
pupil_io.stop_sampling()
data_dir = "./data"
os.makedirs(data_dir, exist_ok=True)
data_file = os.path.join(data_dir, "prosaccade.csv")
pupil_io.save_data(data_file)
pupil_io.release()
pygame.quit()
print(f"Data saved to {data_file}")